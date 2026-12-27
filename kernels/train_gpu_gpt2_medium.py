"""
Sovereign Dual-T4 GPU Fallback: 5-Fold Compact `GPT-2 Medium (355M)` Target-First LM
Slug: tanluu/s6e11-gpu-sov-gpt2-medium-v1
Competition: Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)

Adapts Wave 5 `train_target_first_gpt2.py` (66-token compact 1,372-vocab SDPA Dual-T4)
to `GPT2LMHeadModel.from_pretrained("gpt2-medium")` (nl=24, nh=16, d=1024) with
gradient checkpointing (`torch.utils.checkpoint.checkpoint`) + `fp16` AMP across
`cuda:0` ([0,1]+2A) & `cuda:1` ([3,4]+2B) within `< 8.5h` (`510 min`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CANONICAL_SPLIT_SEED = 42
SOVEREIGN_SEED = 20261126
N_OUTER_FOLDS = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)


def save_torch_atomic(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def parse_binary_target(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip()
    return s.isin(["1", "1.0", "True", "true"]).to_numpy(dtype=np.int8)


def discover_csv_paths(smoke: bool = False) -> tuple[Path, Path, Path | None]:
    train_csv: Path | None = None
    test_csv: Path | None = None
    orig_csv: Path | None = None
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for root, _, files in os.walk(kaggle_in):
            for fn in files:
                full = Path(root) / fn
                low = fn.lower()
                if low == "train.csv" and ("s6e11" in root.lower() or train_csv is None):
                    train_csv = full
                elif low == "test.csv" and ("s6e11" in root.lower() or test_csv is None):
                    test_csv = full
                elif "credit_card_fraud" in low and low.endswith(".csv"):
                    orig_csv = full
    local_data = Path("data")
    if train_csv is None and (local_data / "train.csv").is_file():
        train_csv = local_data / "train.csv"
    if test_csv is None and (local_data / "test.csv").is_file():
        test_csv = local_data / "test.csv"
    if orig_csv is None:
        for cand in [local_data / "credit_card_fraud_2026.csv", local_data / "original" / "credit_card_fraud_2026.csv"]:
            if cand.is_file():
                orig_csv = cand
                break
    if train_csv is None or test_csv is None:
        raise FileNotFoundError("Could not find train.csv and test.csv!")
    if orig_csv is None and not smoke:
        raise FileNotFoundError("Could not find credit_card_fraud_2026.csv!")
    return train_csv, test_csv, orig_csv


def build_compact_cache(cache_path: Path, train_csv: Path, test_csv: Path, orig_csv: Path | None, gpt2_src: str, smoke: bool = False) -> dict[str, Any]:
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2" if smoke else gpt2_src)
    nrows_tr = 240 if smoke else None
    nrows_te = 120 if smoke else None
    nrows_og = 120 if smoke else None
    rd = lambda p, n: pd.read_csv(p, dtype=str, keep_default_na=False, nrows=n)
    tr = rd(train_csv, nrows_tr)
    te = rd(test_csv, nrows_te)
    og = rd(orig_csv, nrows_og) if (orig_csv is not None and orig_csv.is_file()) else tr.iloc[:100].copy()
    cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    assert len(cols) == 24
    y_tr = parse_binary_target(tr["is_fraud"])
    y_og = parse_binary_target(og["is_fraud"])
    test_ids = te["id"].astype(np.int64).to_numpy()
    if not smoke:
        assert len(tr) == 699_960 and len(te) == 299_984 and int(y_tr.sum()) == 11_689

    allv = pd.concat([tr[cols], te[cols], og[cols]], ignore_index=True)
    used: set[int] = set()
    per: list[tuple[np.ndarray, list[list[int]]]] = []
    max_val_bpe = 1
    for c in cols:
        codes, uniq = pd.factorize(allv[c], sort=False)
        ids = [tok.encode(" " + (str(v).strip() or "None")) for v in uniq]
        max_val_bpe = max(max_val_bpe, max(len(x) for x in ids))
        used.update(i for x in ids for i in x)
        per.append((codes, ids))

    lmax = max(6, max_val_bpe + 1)
    vocab = np.array(sorted(used), dtype=np.int32)
    remap = {int(g): i for i, g in enumerate(vocab)}
    col0 = len(vocab) + 4
    toks = np.full((len(allv), len(cols), lmax), -1, dtype=np.int16)
    for j, (codes, ids) in enumerate(per):
        t = np.full((len(ids), lmax), -1, dtype=np.int16)
        t[:, 0] = col0 + j
        for i, x in enumerate(ids):
            t[i, 1 : 1 + len(x)] = [remap[int(g)] for g in x]
        toks[:, j, :] = t[codes]

    y_all = np.concatenate([y_tr, np.full(len(te), -1, dtype=np.int8), y_og])
    colids = np.full((len(cols), 8), -1, dtype=np.int64)
    for j, c in enumerate(cols):
        x = tok.encode(" " + c)[:8]
        colids[j, : len(x)] = x
    lab = np.array([tok.encode(" False")[0], tok.encode(" True")[0]], dtype=np.int64)
    comma = np.array(tok.encode(","), dtype=np.int64)
    np.savez(cache_path, toks=toks, y=y_all, vocab=vocab, colids=colids, ntr=len(tr), nte=len(te), nog=len(og), lmax=lmax, lab=lab, comma=comma, test_ids=test_ids)
    del tr, te, og, allv, per
    gc.collect()
    return load_compact_cache(cache_path)


def load_compact_cache(cache_path: Path) -> dict[str, Any]:
    z = np.load(cache_path)
    g: dict[str, Any] = {k: z[k] for k in ("toks", "vocab", "colids", "lab", "comma", "test_ids")}
    g["y"] = z["y"].astype(np.int64)
    for k in ("ntr", "nte", "nog", "lmax"):
        g[k] = int(z[k])
    g["V"] = int(len(g["vocab"]))
    g["END"], g["PAD"], g["LAB"], g["COL0"] = g["V"], g["V"] + 1, g["V"] + 2, g["V"] + 4
    g["NC"] = int(g["toks"].shape[1])
    g["BOS"] = g["COL0"] + g["NC"]
    g["NTOK"] = g["BOS"] + 1
    g["LABID"] = [g["LAB"], g["LAB"] + 1]
    raw_t = int((g["toks"] >= 0).sum((1, 2)).max()) + 1
    g["T"] = int(((raw_t + 7) // 8) * 8)
    return g


class RowsGPU:
    def __init__(self, g: dict[str, Any], device: torch.device):
        self.dev = device
        self.g = g
        self.T = int(g["T"])
        self.lmax = int(g["lmax"])
        self.t = torch.from_numpy(g["toks"]).to(device)
        self.lens = (g["toks"] >= 0).sum((1, 2)) + 1
        self.labid = torch.tensor(g["LABID"], dtype=torch.long, device=device)

    def perm(self, n: int, gen: torch.Generator) -> torch.Tensor:
        return torch.rand(n, self.g["NC"], device=self.dev, generator=gen).argsort(1)

    def aligned_t(self, raw_len: int) -> int:
        return min(self.T, max(8, ((int(raw_len) + 7) // 8) * 8))

    def batches(self, rows: np.ndarray, bs: int, rs: np.random.RandomState, group: int = 64) -> tuple[torch.Tensor, list[int]]:
        n_usable = (len(rows) // bs) * bs
        o = rs.permutation(rows)[:n_usable]
        for c in range(0, len(o), bs * group):
            s = o[c : c + bs * group]
            o[c : c + bs * group] = s[np.argsort(self.lens[s], kind="stable")]
        b = o.reshape(-1, bs)[rs.permutation(len(o) // bs)]
        t_list = [self.aligned_t(m) for m in self.lens[b].max(1).tolist()]
        return torch.as_tensor(b, dtype=torch.long, device=self.dev), t_list

    def assemble(self, idx: torch.Tensor, lab: torch.Tensor, perm: torch.Tensor, T_cur: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.g
        T = int(T_cur or self.T)
        bsz = idx.numel()
        seg = self.t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, self.lmax)).reshape(bsz, -1)
        valid = seg >= 0
        pos = torch.where(valid, valid.cumsum(1), torch.full_like(seg, T + 1))
        buf = torch.full((bsz, T + 2), g["PAD"], dtype=torch.long, device=self.dev)
        buf.scatter_(1, pos.clamp_max(T + 1), seg.clamp_min(0))
        buf = buf[:, : T + 1]
        buf[:, 0] = self.labid[lab]
        cur, nxt = buf[:, :-1], buf[:, 1:]
        tgt = torch.where(nxt < g["V"], nxt, torch.full_like(nxt, g["END"]))
        tgt = torch.where(cur == g["PAD"], torch.full_like(tgt, -100), tgt)
        tgt[:, 0] = -100
        return cur.contiguous(), tgt.contiguous()


class GPT2CompactBlock(nn.Module):
    def __init__(self, d: int, nh: int, p: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)
        self.nh = nh
        self.p = p
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(self.ln_1(x)).split(dim, dim=2)
        hd = dim // self.nh
        q = q.view(bsz, seq_len, self.nh, hd).transpose(1, 2)
        k = k.view(bsz, seq_len, self.nh, hd).transpose(1, 2)
        v = v.view(bsz, seq_len, self.nh, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0, is_causal=True)
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(bsz, seq_len, dim)))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln_2(x)), approximate="tanh")))


class CompactGPT2MediumLM(nn.Module):
    def __init__(self, ntok: int, nout: int, max_t: int, nl: int = 24, nh: int = 16, d: int = 1024, p: float = 0.1, grad_ckpt: bool = True):
        super().__init__()
        self.wte = nn.Embedding(ntok, d)
        self.wpe = nn.Embedding(max_t, d)
        self.h = nn.ModuleList(GPT2CompactBlock(d, nh, p) for _ in range(nl))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.drop = nn.Dropout(p)
        self.nout = nout
        self.grad_ckpt = grad_ckpt

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.wte(x) + self.wpe.weight[: x.shape[1]])
        use_ckpt = self.training and self.grad_ckpt
        for blk in self.h:
            if use_ckpt:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return self.ln_f(h)

    def forward(self, x: torch.Tensor, tgt: torch.Tensor | None = None) -> torch.Tensor:
        h = self.hidden(x)
        if tgt is not None:
            valid = tgt.reshape(-1) >= 0
            hv = h.reshape(-1, h.shape[-1])[valid].float()
            tv = tgt.reshape(-1)[valid]
            if x.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    return F.cross_entropy(F.linear(hv, self.wte.weight[: self.nout].float()), tv)
            return F.cross_entropy(F.linear(hv, self.wte.weight[: self.nout].float()), tv)
        hf = h.float()
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                return F.linear(hf, self.wte.weight[: self.nout].float())
        return F.linear(hf, self.wte.weight[: self.nout].float())


def build_empty_compact_lm(g: dict[str, Any], device: torch.device, smoke: bool = False) -> CompactGPT2MediumLM:
    if smoke:
        return CompactGPT2MediumLM(g["NTOK"], g["V"] + 1, g["T"], nl=2, nh=4, d=64, p=0.1).to(device)
    return CompactGPT2MediumLM(g["NTOK"], g["V"] + 1, g["T"], nl=24, nh=16, d=1024, p=0.1).to(device)


def init_from_pretrained_gpt2_medium(g: dict[str, Any], gpt2_src: str, device: torch.device, smoke: bool = False) -> CompactGPT2MediumLM:
    if smoke:
        return build_empty_compact_lm(g, device, smoke=True)
    from transformers import GPT2LMHeadModel
    sd = GPT2LMHeadModel.from_pretrained(gpt2_src).state_dict()
    m = CompactGPT2MediumLM(g["NTOK"], g["V"] + 1, g["T"], nl=24, nh=16, d=1024, p=0.1)
    prefix = "transformer."
    with torch.no_grad():
        for i, blk in enumerate(m.h):
            q = f"{prefix}h.{i}."
            for name, key in (("ln_1", "ln_1"), ("ln_2", "ln_2")):
                getattr(blk, name).weight.copy_(sd[q + key + ".weight"])
                getattr(blk, name).bias.copy_(sd[q + key + ".bias"])
            for name, key in (("qkv", "attn.c_attn"), ("proj", "attn.c_proj"), ("fc", "mlp.c_fc"), ("out", "mlp.c_proj")):
                getattr(blk, name).weight.copy_(sd[q + key + ".weight"].T)
                getattr(blk, name).bias.copy_(sd[q + key + ".bias"])
        m.ln_f.weight.copy_(sd[prefix + "ln_f.weight"])
        m.ln_f.bias.copy_(sd[prefix + "ln_f.bias"])
        w = sd["transformer.wte.weight"]
        m.wpe.weight.copy_(sd["transformer.wpe.weight"][: g["T"]])
        m.wte.weight[: g["V"]] = w[torch.from_numpy(g["vocab"]).long()]
        m.wte.weight[g["END"]] = w[int(g["comma"][0])]
        m.wte.weight[g["BOS"]] = w[50256]
        m.wte.weight[g["PAD"]] = w.mean(0)
        m.wte.weight[g["LAB"] : g["LAB"] + 2] = w[torch.from_numpy(g["lab"]).long()]
        for j, r in enumerate(g["colids"]):
            valid_c = r[r >= 0]
            m.wte.weight[g["COL0"] + j] = w[torch.from_numpy(valid_c).long()].mean(0)
    del sd
    gc.collect()
    return m.to(device)


def train_loop(m: nn.Module, R: RowsGPU, y_dev: torch.Tensor, rows: np.ndarray, epochs: int, bs: int, lr: float, name: str, seed: int, device: torch.device, max_wall_sec: float | None = None) -> float:
    use_amp = device.type == "cuda"
    per = max(1, len(rows) // bs)
    total = per * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(device=device)
    m.train()
    t0, seen, run_loss, stopped_early = time.time(), 0, 0.0, False
    for ep in range(epochs):
        gen.manual_seed(int(seed * 1000 + ep))
        rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
        bt, tb = R.batches(rows, bs, rs)
        for s in range(len(tb)):
            step = ep * per + s
            cur_lr = lr * min(1.0, (step + 1) / 150.0) * max(0.0, 1.0 - step / max(1, total))
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            idx = bt[s]
            inp, tgt = R.assemble(idx, y_dev[idx], R.perm(idx.numel(), gen), tb[s])
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = m(inp, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss = m(inp, tgt)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)
            run_loss += float(loss.detach().item())
            seen += idx.numel()
            if (s + 1) % 1500 == 0:
                log(f"  [{name}] ep {ep+1}/{epochs} step {s+1}/{len(tb)} loss={run_loss/1500:.4f} ({seen/max(1e-6,time.time()-t0):.0f} rows/s)")
                run_loss = 0.0
            if max_wall_sec is not None and (time.time() - t0) >= max_wall_sec:
                stopped_early = True
                break
        if stopped_early:
            break
        log(f"  [{name}] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return seen / max(1e-6, time.time() - t0)


@torch.no_grad()
def score_orders(m: CompactGPT2MediumLM, R: RowsGPU, rows: np.ndarray, k_orders: int, seed: int, device: torch.device, bs: int = 384) -> tuple[np.ndarray, float]:
    m.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t0 = time.time()
    srt = np.argsort(R.lens[rows], kind="stable")
    ls = R.lens[rows][srt]
    rows_t = torch.as_tensor(rows[srt], dtype=torch.long, device=device)
    out = torch.zeros((len(rows), k_orders, 2), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    use_amp = device.type == "cuda"
    for k in range(k_orders):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            n = idx.numel()
            perm = R.perm(n, gen)
            t_cur = R.aligned_t(int(ls[s + n - 1]))
            inp, tgt = R.assemble(idx, torch.zeros(n, dtype=torch.long, device=device), perm, t_cur)
            both = torch.cat([inp, inp], dim=0)
            both[n:, 0] = R.labid[1]
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = m(both)
            else:
                lg = m(both)
            nll = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.repeat(2, 1).reshape(-1), ignore_index=-100, reduction="none").view(2 * n, -1).sum(1)
            out[s : s + n, k, 0] = -nll[:n]
            out[s : s + n, k, 1] = -nll[n:]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    rps = (len(rows) * k_orders) / max(1e-6, time.time() - t0)
    res = np.empty((len(rows), k_orders, 2), dtype=np.float32)
    res[srt] = out.cpu().numpy()
    del out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res, rps


def compute_log_odds_variants(ll: np.ndarray, prior: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prior_lo = float(np.log(prior / (1.0 - prior)))
    k = ll.shape[1]
    t_lse = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1) - math.log(k)
    f_lse = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1) - math.log(k)
    z_lse = (t_lse - f_lse) + prior_lo
    z_poe = np.mean(ll[:, :, 1].astype(np.float64) - ll[:, :, 0].astype(np.float64), axis=1) + prior_lo
    return 0.5 * z_poe + 0.5 * z_lse, z_poe, z_lse


def choose_order_budget(t_global_start: float, max_wall_sec: float, rem_folds_on_gpu: float, est_train_sec: float, score_rps: float, n_val: int, n_test: int, smoke: bool) -> tuple[int, int]:
    if smoke:
        return 2, 2
    rem_sec = max_wall_sec - (time.time() - t_global_start)
    budget = (rem_sec / max(0.5, rem_folds_on_gpu)) - est_train_sec
    for ko, kt in [(12, 10), (10, 8), (8, 6), (6, 5)]:
        if (n_val * ko + n_test * kt) / max(150.0, score_rps) <= budget * 0.90:
            return ko, kt
    return 6, 4


def _stage2_gpu_worker(gpu_idx: int, n_gpus: int, cache_path_str: str, replica_ckpt_str: str, work_dir_str: str, t_global_start: float, max_wall_sec: float, epochs: int, train_bs: int, score_bs: int, lr: float, seed: int, smoke: bool) -> None:
    device = torch.device(f"cuda:{gpu_idx}") if (torch.cuda.is_available() and n_gpus > 0) else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(gpu_idx)
    work_dir = Path(work_dir_str)
    g = load_compact_cache(Path(cache_path_str))
    R = RowsGPU(g, device)
    y = g["y"]
    y_dev = torch.as_tensor(np.maximum(y, 0), dtype=torch.long, device=device)
    ntr, nte = g["ntr"], g["nte"]
    test_rows = np.arange(ntr, ntr + nte)
    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y[:ntr]))

    m_probe = build_empty_compact_lm(g, device, smoke=smoke)
    m_probe.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
    _, measured_rps = score_orders(m_probe, R, np.arange(min(ntr, 1024)), 1, seed + 7, device, bs=score_bs)
    del m_probe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    full_folds = ([0, 1] if gpu_idx == 0 else [3, 4]) if n_gpus >= 2 else [0, 1, 2, 3, 4]
    for idx_pos, f in enumerate(full_folds):
        rem_equiv = (len(full_folds) - idx_pos) + (0.5 if n_gpus >= 2 else 0.0)
        tr_idx, va_idx = folds[f]
        m = build_empty_compact_lm(g, device, smoke=smoke)
        m.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
        t_tr0 = time.time()
        train_loop(m, R, y_dev, tr_idx, epochs, train_bs, lr, f"w{gpu_idx}_f{f}", seed + f, device)
        est_train = time.time() - t_tr0
        ko, kt = choose_order_budget(t_global_start, max_wall_sec, rem_equiv - 0.5, est_train if rem_equiv > 1.0 else 0.0, measured_rps, len(va_idx), len(test_rows), smoke)
        ll_va, rps_v = score_orders(m, R, va_idx, ko, seed + 100 + f, device, bs=score_bs)
        measured_rps = 0.5 * measured_rps + 0.5 * rps_v
        ll_te, _ = score_orders(m, R, test_rows, kt, seed + 200 + f, device, bs=score_bs)
        save_npy_atomic(work_dir / f"ll_oof_{f}.npy", ll_va)
        save_npy_atomic(work_dir / f"ll_test_{f}.npy", ll_te)
        zh, zp, zl = compute_log_odds_variants(ll_va, float(y[tr_idx].mean()))
        log(f"[Worker {gpu_idx}] Fold {f} DONE: hyb={roc_auc_score(y[va_idx], zh):.6f}, lse={roc_auc_score(y[va_idx], zl):.6f}")
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if n_gpus >= 2:
        tr2, va2 = folds[2]
        f2_ckpt = work_dir / "fold_2_ready.pt"
        f2_meta = work_dir / "fold_2_budget.json"
        if gpu_idx == 0:
            m2 = build_empty_compact_lm(g, device, smoke=smoke)
            m2.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
            train_loop(m2, R, y_dev, tr2, epochs, train_bs, lr, "w0_f2", seed + 2, device)
            save_torch_atomic(m2.state_dict(), f2_ckpt)
            ko2, kt2 = choose_order_budget(t_global_start, max_wall_sec, 0.5, 0.0, measured_rps, len(va2), len(test_rows), smoke)
            save_json_atomic(f2_meta, {"k_oof": ko2, "k_test": kt2})
            ka_o, ka_t = (ko2 + 1) // 2, (kt2 + 1) // 2
            ll_va_a, _ = score_orders(m2, R, va2, ka_o, seed + 102, device, bs=score_bs)
            ll_te_a, _ = score_orders(m2, R, test_rows, ka_t, seed + 202, device, bs=score_bs)
            save_npy_atomic(work_dir / "ll_oof_2_part0.npy", ll_va_a)
            save_npy_atomic(work_dir / "ll_test_2_part0.npy", ll_te_a)
            del m2
        else:
            while not (f2_ckpt.is_file() and f2_meta.is_file()):
                time.sleep(1.0)
            bi = json.loads(f2_meta.read_text(encoding="utf-8"))
            ko2, kt2 = int(bi["k_oof"]), int(bi["k_test"])
            kb_o, kb_t = ko2 - ((ko2 + 1) // 2), kt2 - ((kt2 + 1) // 2)
            m2 = build_empty_compact_lm(g, device, smoke=smoke)
            m2.load_state_dict(torch.load(f2_ckpt, map_location=device, weights_only=True))
            ll_va_b, _ = score_orders(m2, R, va2, kb_o, seed + 1102, device, bs=score_bs)
            ll_te_b, _ = score_orders(m2, R, test_rows, kb_t, seed + 1202, device, bs=score_bs)
            save_npy_atomic(work_dir / "ll_oof_2_part1.npy", ll_va_b)
            save_npy_atomic(work_dir / "ll_test_2_part1.npy", ll_te_b)
            del m2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working")
    ap.add_argument("--max-wall-minutes", type=float, default=510.0)
    ap.add_argument("--seed", type=int, default=SOVEREIGN_SEED)
    args = ap.parse_args()

    t_start = time.time()
    max_wall_sec = args.max_wall_minutes * 60.0
    out_dir = Path(args.out_dir)
    work_dir = out_dir / "_lm_work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_csv, test_csv, orig_csv = discover_csv_paths(smoke=args.smoke)
    cache_path = work_dir / "compact_cache.npz"
    g = build_compact_cache(cache_path, train_csv, test_csv, orig_csv, "gpt2-medium", smoke=args.smoke)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    init_ckpt = work_dir / "gpt2m_init.pt"
    replica_ckpt = work_dir / "replica_gpt2m.pt"

    m_init = init_from_pretrained_gpt2_medium(g, "gpt2-medium", torch.device("cpu"), smoke=args.smoke)
    save_torch_atomic(m_init.state_dict(), init_ckpt)
    del m_init
    gc.collect()

    rep_epochs = 2 if args.smoke else 45
    rep_bs = 16 if args.smoke else 32
    m_rep = build_empty_compact_lm(g, dev0, smoke=args.smoke)
    m_rep.load_state_dict(torch.load(init_ckpt, map_location=dev0, weights_only=True))
    R0 = RowsGPU(g, dev0)
    y_dev0 = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=dev0)
    og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
    train_loop(m_rep, R0, y_dev0, og_rows, rep_epochs, rep_bs, 4.5e-5, "replica_gpt2m", args.seed, dev0, max_wall_sec=2400.0)
    save_torch_atomic(m_rep.state_dict(), replica_ckpt)
    del m_rep, R0, y_dev0
    gc.collect()
    if dev0.type == "cuda":
        torch.cuda.empty_cache()

    ft_epochs = 1 if args.smoke else 2
    train_bs = 16 if args.smoke else 32
    score_bs = 32 if args.smoke else 384
    ft_lr = 4.5e-5

    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_stage2_gpu_worker, args=(gi, 2, str(cache_path), str(replica_ckpt), str(work_dir), t_start, max_wall_sec, ft_epochs, train_bs, score_bs, ft_lr, args.seed, args.smoke)) for gi in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with {p.exitcode}")
        save_npy_atomic(work_dir / "ll_oof_2.npy", np.concatenate([np.load(work_dir / "ll_oof_2_part0.npy"), np.load(work_dir / "ll_oof_2_part1.npy")], axis=1))
        save_npy_atomic(work_dir / "ll_test_2.npy", np.concatenate([np.load(work_dir / "ll_test_2_part0.npy"), np.load(work_dir / "ll_test_2_part1.npy")], axis=1))
    else:
        _stage2_gpu_worker(0, n_gpus, str(cache_path), str(replica_ckpt), str(work_dir), t_start, max_wall_sec, ft_epochs, train_bs, score_bs, ft_lr, args.seed, args.smoke)

    ntr, nte = g["ntr"], g["nte"]
    y_tr = g["y"][:ntr]
    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y_tr))
    oof_hyb, oof_poe, oof_lse = np.zeros(ntr), np.zeros(ntr), np.zeros(ntr)
    test_hyb, test_poe, test_lse = np.zeros(nte), np.zeros(nte), np.zeros(nte)
    for f, (tr_idx, va_idx) in enumerate(folds):
        pr = float(y_tr[tr_idx].mean())
        zh_v, zp_v, zl_v = compute_log_odds_variants(np.load(work_dir / f"ll_oof_{f}.npy"), pr)
        zh_t, zp_t, zl_t = compute_log_odds_variants(np.load(work_dir / f"ll_test_{f}.npy"), pr)
        oof_hyb[va_idx], oof_poe[va_idx], oof_lse[va_idx] = zh_v, zp_v, zl_v
        test_hyb += zh_t / 5.0
        test_poe += zp_t / 5.0
        test_lse += zl_t / 5.0

    for nm, o, t in [("sov_gpt2_medium_hyb", oof_hyb, test_hyb), ("sov_gpt2_medium_poe", oof_poe, test_poe), ("sov_gpt2_medium_lse", oof_lse, test_lse)]:
        save_npy_atomic(out_dir / f"{nm}_oof.npy", o.astype(np.float32))
        save_npy_atomic(out_dir / f"{nm}_test.npy", t.astype(np.float32))
    for tf in work_dir.glob("*"):
        tf.unlink(missing_ok=True)
    save_json_atomic(out_dir / "metrics.json", {"auc_hyb": float(roc_auc_score(y_tr, oof_hyb)), "auc_lse": float(roc_auc_score(y_tr, oof_lse)), "auc_poe": float(roc_auc_score(y_tr, oof_poe))})


if __name__ == "__main__":
    main()
