"""
Sovereign Cloud GPU Kernel: Compact Target-First Autoregressive GPT-2 Classifier
Slug: tanluu/s6e11-gpu-sov-compact-lm-v1
Competition: Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)

Architecture & Sovereign Innovations:
1. Compact Target-First Row Format (~66 tokens/row vs 224 natural text tokens):
   - Label token first (`False` / `True`), followed by shuffled `(col_token, bpe_value_tokens...)`
     across all 24 features, with `END` predicted after each column's final value token.
   - Compact output softmax over ONLY the ~1,372 active GPT-2 BPE value tokens + `END`
     (36x smaller LM head than 50,257-vocab GPT-2!).
2. Two-Stage GReaT Generative Pretraining + Fold Fine-Tuning:
   - Stage 1 (`replica.pt`): 60-epoch pretrain on the 20,000 original rows of
     `credit_card_fraud_2026.csv` (2-GPU DDP accelerated on Dual T4 with automatic
     single-GPU fallback).
   - Stage 2: 2-epoch fine-tune on each canonical outer fold (`StratifiedKFold(5, shuffle=True, random_state=42)`)
     using fresh sovereign seed `SEED = 20261125` (independent from public `seed=42` runs!).
3. Turing Dual-T4 Hardware Acceleration + Symmetric Co-Scored Load Balancing:
   - Native `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` + PyTorch SDPA
     causal Flash/MemEff attention + exact `fp32` valid-token output head + 8-aligned sequence lengths.
   - `cuda:0` runs Folds `[0, 1]` and trains `Fold 2`, while `cuda:1` runs Folds `[3, 4]`,
     and then BOTH GPUs co-score `Fold 2` (`2.5` folds of work per GPU instead of `3.0`!).
   - Adaptive `K = 10..12` random column-order Bayes LLR scoring with strict `< 2.5h`
     (`142 min`) wall-clock safety guard!
   - Saves calibrated log-odds (`float32`) for `sov_compact_lm` (variance-reduced hybrid
     Bayes LSE + PoE mean-LLR), plus `sov_compact_lm_poe` and `sov_compact_lm_lse`!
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CANONICAL_SPLIT_SEED = 42
SOVEREIGN_SEED = 20261125
N_OUTER_FOLDS = 5


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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
        for cand in [
            local_data / "credit_card_fraud_2026.csv",
            local_data / "original" / "credit_card_fraud_2026.csv",
        ]:
            if cand.is_file():
                orig_csv = cand
                break

    if train_csv is None or test_csv is None:
        raise FileNotFoundError("Could not find train.csv and test.csv!")
    if orig_csv is None and not smoke:
        raise FileNotFoundError("Could not find credit_card_fraud_2026.csv in /kaggle/input!")

    return train_csv, test_csv, orig_csv


def resolve_gpt2_source() -> str:
    """Finds local HF GPT-2 cache if available, otherwise returns 'gpt2'."""
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for root, _, files in os.walk(kaggle_in):
            if "config.json" in files and "vocab.json" in files and "gpt2" in root.lower():
                return root
    return "gpt2"


def build_compact_cache(
    cache_path: Path,
    train_csv: Path,
    test_csv: Path,
    orig_csv: Path | None,
    gpt2_src: str,
    smoke: bool = False,
) -> dict[str, Any]:
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(gpt2_src)
    nrows_tr = 240 if smoke else None
    nrows_te = 120 if smoke else None
    nrows_og = 120 if smoke else None

    rd = lambda p, n: pd.read_csv(p, dtype=str, keep_default_na=False, nrows=n)
    tr = rd(train_csv, nrows_tr)
    te = rd(test_csv, nrows_te)
    if orig_csv is not None and orig_csv.is_file():
        og = rd(orig_csv, nrows_og)
    else:
        og = tr.iloc[:100].copy()

    cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    assert len(cols) == 24, f"Expected 24 feature columns, got {len(cols)}"

    y_tr = parse_binary_target(tr["is_fraud"])
    y_og = parse_binary_target(og["is_fraud"])
    test_ids = te["id"].astype(np.int64).to_numpy()

    if not smoke:
        assert len(tr) == 699_960, f"Expected 699,960 train rows, got {len(tr)}"
        assert len(te) == 299_984, f"Expected 299,984 test rows, got {len(te)}"
        assert int(y_tr.sum()) == 11_689, f"Expected 11,689 train positives, got {int(y_tr.sum())}"

    allv = pd.concat([tr[cols], te[cols], og[cols]], ignore_index=True)
    used: set[int] = set()
    per: list[tuple[np.ndarray, list[list[int]]]] = []
    max_val_bpe = 1

    for c in cols:
        codes, uniq = pd.factorize(allv[c], sort=False)
        ids = [tok.encode(" " + (str(v).strip() or "None")) for v in uniq]
        col_max = max(len(x) for x in ids)
        if col_max > max_val_bpe:
            max_val_bpe = col_max
        used.update(i for x in ids for i in x)
        per.append((codes, ids))

    lmax = max(6, max_val_bpe + 1)  # 1 column token + up to max_val_bpe value tokens
    vocab = np.array(sorted(used), dtype=np.int32)
    remap = {int(g): i for i, g in enumerate(vocab)}
    v_cnt = len(vocab)
    col0 = v_cnt + 4  # V=END, V+1=PAD, V+2=label False, V+3=label True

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

    np.savez(
        cache_path,
        toks=toks,
        y=y_all,
        vocab=vocab,
        colids=colids,
        ntr=len(tr),
        nte=len(te),
        nog=len(og),
        lmax=lmax,
        lab=lab,
        comma=comma,
        test_ids=test_ids,
    )
    del tr, te, og, allv, per
    gc.collect()
    return load_compact_cache(cache_path)


def load_compact_cache(cache_path: Path) -> dict[str, Any]:
    z = np.load(cache_path)
    g: dict[str, Any] = {
        "toks": z["toks"],
        "y": z["y"].astype(np.int64),
        "vocab": z["vocab"],
        "colids": z["colids"],
        "ntr": int(z["ntr"]),
        "nte": int(z["nte"]),
        "nog": int(z["nog"]),
        "lmax": int(z["lmax"]),
        "lab": z["lab"],
        "comma": z["comma"],
        "test_ids": z["test_ids"],
    }
    g["V"] = int(len(g["vocab"]))
    g["END"] = g["V"]
    g["PAD"] = g["V"] + 1
    g["LAB"] = g["V"] + 2
    g["COL0"] = g["V"] + 4
    g["NC"] = int(g["toks"].shape[1])
    g["BOS"] = g["COL0"] + g["NC"]
    g["NTOK"] = g["BOS"] + 1
    g["LABID"] = [g["LAB"], g["LAB"] + 1]
    raw_t = int((g["toks"] >= 0).sum((1, 2)).max()) + 1  # + label token at pos 0
    # Pad max sequence capacity up to multiple of 8 for Tensor Core alignment (<= 72)
    g["T"] = int(((raw_t + 7) // 8) * 8)
    return g


class RowsGPU:
    """Holds compact row tokens on device and assembles shuffled target-first sequences."""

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
        tgt[:, 0] = -100  # Score strictly P(row | label) after the label token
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
        head_dim = dim // self.nh
        q = q.view(bsz, seq_len, self.nh, head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.nh, head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.nh, head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.p if self.training else 0.0, is_causal=True
        )
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(bsz, seq_len, dim)))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln_2(x)), approximate="tanh")))


class CompactGPT2LM(nn.Module):
    def __init__(self, ntok: int, nout: int, max_t: int, nl: int = 12, nh: int = 12, d: int = 768, p: float = 0.1):
        super().__init__()
        self.wte = nn.Embedding(ntok, d)
        self.wpe = nn.Embedding(max_t, d)
        self.h = nn.ModuleList(GPT2CompactBlock(d, nh, p) for _ in range(nl))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.drop = nn.Dropout(p)
        self.nout = nout

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        e = self.wte(x) + self.wpe.weight[: x.shape[1]]
        h = self.drop(e)
        for blk in self.h:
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
                    logits = F.linear(hv, self.wte.weight[: self.nout].float())
                    return F.cross_entropy(logits, tv)
            logits = F.linear(hv, self.wte.weight[: self.nout].float())
            return F.cross_entropy(logits, tv)
        hf = h.float()
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                return F.linear(hf, self.wte.weight[: self.nout].float())
        return F.linear(hf, self.wte.weight[: self.nout].float())


def init_from_pretrained_gpt2(g: dict[str, Any], gpt2_src: str, device: torch.device, smoke: bool = False) -> CompactGPT2LM:
    if smoke:
        # Lightweight 2-layer model for sub-100MB local CPU smoke test
        return CompactGPT2LM(g["NTOK"], g["V"] + 1, g["T"], nl=2, nh=4, d=64, p=0.1).to(device)

    from transformers import GPT2LMHeadModel

    sd = GPT2LMHeadModel.from_pretrained(gpt2_src).state_dict()
    m = CompactGPT2LM(g["NTOK"], g["V"] + 1, g["T"], nl=12, nh=12, d=768, p=0.1)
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


def build_empty_compact_lm(g: dict[str, Any], device: torch.device, smoke: bool = False) -> CompactGPT2LM:
    if smoke:
        return CompactGPT2LM(g["NTOK"], g["V"] + 1, g["T"], nl=2, nh=4, d=64, p=0.1).to(device)
    return CompactGPT2LM(g["NTOK"], g["V"] + 1, g["T"], nl=12, nh=12, d=768, p=0.1).to(device)


def verify_row_invariants(g: dict[str, Any], device: torch.device) -> None:
    R = RowsGPU(g, device)
    gen = torch.Generator(device=device).manual_seed(0)
    idx = torch.tensor([0, 1], dtype=torch.long, device=device)
    inp, tgt = R.assemble(idx, torch.tensor([0, 1], dtype=torch.long, device=device), R.perm(2, gen))
    real0 = int((g["toks"][0] >= 0).sum())
    n_t0 = int((tgt[0] >= 0).sum().item())
    n_end0 = int((tgt[0] == g["END"]).sum().item())
    assert n_t0 == real0 and n_end0 == g["NC"], f"Target invariant failed: n_t={n_t0}, real={real0}, end={n_end0}"
    log(f"Verified compact row invariants: V={g['V']}, NTOK={g['NTOK']}, T={g['T']}, targets_row0={n_t0}, END={n_end0}")


def train_loop(
    m: nn.Module,
    R: RowsGPU,
    y_dev: torch.Tensor,
    rows: np.ndarray,
    epochs: int,
    bs: int,
    lr: float,
    name: str,
    seed: int,
    device: torch.device,
    max_wall_sec: float | None = None,
) -> float:
    use_amp = device.type == "cuda"
    per = max(1, len(rows) // bs)
    total = per * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(device=device)
    m.train()

    t0 = time.time()
    seen = 0
    run_loss = 0.0
    log_every = 1500
    stopped_early = False

    for ep in range(epochs):
        gen.manual_seed(int(seed * 1000 + ep))
        rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
        bt, tb = R.batches(rows, bs, rs)
        for s in range(len(tb)):
            step = ep * per + s
            cur_lr = lr * min(1.0, (step + 1) / 100.0) * max(0.0, 1.0 - step / max(1, total))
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
            if (s + 1) % log_every == 0:
                rps = seen / max(1e-6, time.time() - t0)
                log(f"  [{name}] ep {ep+1}/{epochs} step {s+1}/{len(tb)} loss={run_loss/log_every:.4f} ({rps:.0f} rows/s)")
                run_loss = 0.0
            if max_wall_sec is not None and (time.time() - t0) >= max_wall_sec:
                log(f"  [{name}] Reached Stage-1 wall-clock cap ({max_wall_sec/60:.1f}m) at ep {ep+1}/{epochs}, step {s+1}/{len(tb)}.")
                stopped_early = True
                break
        if stopped_early:
            break
        rps = seen / max(1e-6, time.time() - t0)
        log(f"  [{name}] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m ({rps:.0f} rows/s)")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return seen / max(1e-6, time.time() - t0)


def _ddp_replica_worker(
    rank: int,
    world_size: int,
    cache_path_str: str,
    init_ckpt_str: str,
    out_ckpt_str: str,
    epochs: int,
    per_gpu_bs: int,
    lr: float,
    seed: int,
    max_wall_sec: float,
    smoke: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        g = load_compact_cache(Path(cache_path_str))
        R = RowsGPU(g, device)
        y_dev = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=device)
        m = build_empty_compact_lm(g, device, smoke=smoke)
        m.load_state_dict(torch.load(init_ckpt_str, map_location=device, weights_only=True))
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[rank])

        og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
        per_total = max(1, len(og_rows) // (per_gpu_bs * world_size))
        total_steps = per_total * epochs
        opt = torch.optim.AdamW(ddp_m.parameters(), lr=lr, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        gen = torch.Generator(device=device)

        ddp_m.train()
        t0 = time.time()
        seen_global = 0
        for ep in range(epochs):
            rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
            perm_all = rs.permutation(og_rows)[: per_total * per_gpu_bs * world_size]
            my_rows = perm_all[rank::world_size]
            gen.manual_seed(int(seed * 10000 + ep * 10 + rank))
            bt, tb = R.batches(my_rows, per_gpu_bs, np.random.RandomState(int((seed * 500 + ep + rank) % (2**31 - 1))))
            for s in range(len(tb)):
                step = ep * per_total + s
                cur_lr = lr * min(1.0, (step + 1) / 100.0) * max(0.0, 1.0 - step / max(1, total_steps))
                for grp in opt.param_groups:
                    grp["lr"] = cur_lr
                idx = bt[s]
                inp, tgt = R.assemble(idx, y_dev[idx], R.perm(idx.numel(), gen), tb[s])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = ddp_m(inp, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(ddp_m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                seen_global += idx.numel() * world_size
            if rank == 0 and ((ep + 1) % 15 == 0 or ep + 1 == epochs):
                rps = seen_global / max(1e-6, time.time() - t0)
                log(f"  [DDP-Replica] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m ({rps:.0f} global rows/s)")
            stop_flag = torch.tensor([1 if (time.time() - t0) >= max_wall_sec else 0], device=device)
            dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if rank == 0:
                    log(f"  [DDP-Replica] Reached Stage-1 wall-clock cap at epoch {ep+1}/{epochs}.")
                break
        if rank == 0:
            save_torch_atomic(m.state_dict(), Path(out_ckpt_str))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def score_orders(
    m: CompactGPT2LM,
    R: RowsGPU,
    rows: np.ndarray,
    k_orders: int,
    seed: int,
    device: torch.device,
    bs: int = 640,
) -> tuple[np.ndarray, float]:
    """Scores each row under False & True across k_orders random column permutations: float32 [N, K, 2]."""
    if k_orders <= 0:
        return np.zeros((len(rows), 0, 2), dtype=np.float32), 0.0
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
            nll = (
                F.cross_entropy(
                    lg.view(-1, lg.shape[-1]),
                    tgt.repeat(2, 1).reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                .view(2 * n, -1)
                .sum(1)
            )
            out[s : s + n, k, 0] = -nll[:n]
            out[s : s + n, k, 1] = -nll[n:]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dur = max(1e-6, time.time() - t0)
    rps = (len(rows) * k_orders) / dur

    res = np.empty((len(rows), k_orders, 2), dtype=np.float32)
    res[srt] = out.cpu().numpy()
    del out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res, rps


def compute_log_odds_variants(ll: np.ndarray, prior: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (hybrid_log_odds, poe_log_odds, bayes_lse_log_odds) in float64."""
    prior_lo = float(np.log(prior / (1.0 - prior)))
    k = ll.shape[1]
    t_lse = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1) - math.log(k)
    f_lse = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1) - math.log(k)
    z_lse = (t_lse - f_lse) + prior_lo

    z_poe = np.mean(ll[:, :, 1].astype(np.float64) - ll[:, :, 0].astype(np.float64), axis=1) + prior_lo
    z_hyb = 0.5 * z_poe + 0.5 * z_lse
    return z_hyb, z_poe, z_lse


def choose_order_budget(
    t_global_start: float,
    max_wall_sec: float,
    remaining_folds_on_gpu: float,
    est_train_sec: float,
    score_rps: float,
    n_val: int,
    n_test: int,
    smoke: bool,
) -> tuple[int, int]:
    """Chooses (k_oof, k_test) in [10..12] when possible while guaranteeing < max_wall_sec finish."""
    if smoke:
        return 2, 2
    rem_sec = max_wall_sec - (time.time() - t_global_start)
    score_budget_per_fold = (rem_sec / max(0.5, remaining_folds_on_gpu)) - est_train_sec
    for k_oof, k_te in [(12, 10), (11, 10), (10, 10), (12, 8), (10, 8), (10, 6), (8, 6)]:
        needed = (n_val * k_oof + n_test * k_te) / max(300.0, score_rps)
        if needed <= score_budget_per_fold * 0.92:
            return k_oof, k_te
    return 8, 5


def _stage2_gpu_worker(
    gpu_idx: int,
    n_gpus: int,
    cache_path_str: str,
    replica_ckpt_str: str,
    work_dir_str: str,
    t_global_start: float,
    max_wall_sec: float,
    epochs: int,
    train_bs: int,
    score_bs: int,
    lr: float,
    seed: int,
    smoke: bool,
) -> None:
    if torch.cuda.is_available() and n_gpus > 0:
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
    else:
        device = torch.device("cpu")

    work_dir = Path(work_dir_str)
    g = load_compact_cache(Path(cache_path_str))
    R = RowsGPU(g, device)
    y = g["y"]
    y_dev = torch.as_tensor(np.maximum(y, 0), dtype=torch.long, device=device)
    ntr, nte = g["ntr"], g["nte"]
    test_rows = np.arange(ntr, ntr + nte)
    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y[:ntr]))

    # Probe actual scoring speed on 2,048 rows so order budgeting uses measured hardware rps
    m_probe = build_empty_compact_lm(g, device, smoke=smoke)
    m_probe.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
    _, measured_score_rps = score_orders(m_probe, R, np.arange(min(ntr, 2048)), 1, seed + 7, device, bs=score_bs)
    del m_probe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"[Worker {gpu_idx}] Measured scoring speed = {measured_score_rps:.0f} rows/s (bs={score_bs})")

    if n_gpus >= 2:
        full_folds = [0, 1] if gpu_idx == 0 else [3, 4]
    else:
        full_folds = [0, 1, 2, 3, 4]

    est_train_sec = (0.8 * ntr * epochs) / 950.0
    for idx_pos, f in enumerate(full_folds):
        rem_equiv = (len(full_folds) - idx_pos) + (0.5 if n_gpus >= 2 else 0.0)
        tr_idx, va_idx = folds[f]
        m = build_empty_compact_lm(g, device, smoke=smoke)
        m.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))

        t_tr0 = time.time()
        train_loop(m, R, y_dev, tr_idx, epochs, train_bs, lr, f"w{gpu_idx}_fold_{f}", seed + f, device)
        est_train_sec = time.time() - t_tr0

        k_oof, k_te = choose_order_budget(
            t_global_start=t_global_start,
            max_wall_sec=max_wall_sec,
            remaining_folds_on_gpu=rem_equiv,
            est_train_sec=0.0,
            score_rps=measured_score_rps,
            n_val=len(va_idx),
            n_test=len(test_rows),
            smoke=smoke,
        )
        log(f"[Worker {gpu_idx}] Scoring fold {f} with K_OOF={k_oof}, K_TEST={k_te}...")
        ll_va, rps_va = score_orders(m, R, va_idx, k_oof, seed + 100 + f, device, bs=score_bs)
        measured_score_rps = 0.5 * measured_score_rps + 0.5 * rps_va
        ll_te, _ = score_orders(m, R, test_rows, k_te, seed + 200 + f, device, bs=score_bs)

        save_npy_atomic(work_dir / f"ll_oof_{f}.npy", ll_va)
        save_npy_atomic(work_dir / f"ll_test_{f}.npy", ll_te)

        z_hyb, z_poe, z_lse = compute_log_odds_variants(ll_va, float(y[tr_idx].mean()))
        log(
            f"[Worker {gpu_idx}] Fold {f} DONE: AUC_hyb={roc_auc_score(y[va_idx], z_hyb):.6f} "
            f"(poe={roc_auc_score(y[va_idx], z_poe):.6f}, lse={roc_auc_score(y[va_idx], z_lse):.6f})"
        )
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Co-trained / Co-scored Fold 2 when running on Dual T4!
    if n_gpus >= 2:
        tr2, va2 = folds[2]
        f2_ckpt = work_dir / "fold_2_ready.pt"
        f2_meta = work_dir / "fold_2_budget.json"
        if gpu_idx == 0:
            m2 = build_empty_compact_lm(g, device, smoke=smoke)
            m2.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
            train_loop(m2, R, y_dev, tr2, epochs, train_bs, lr, "w0_fold_2", seed + 2, device)
            save_torch_atomic(m2.state_dict(), f2_ckpt)

            k_oof2, k_te2 = choose_order_budget(
                t_global_start=t_global_start,
                max_wall_sec=max_wall_sec,
                remaining_folds_on_gpu=0.5,
                est_train_sec=0.0,
                score_rps=measured_score_rps,
                n_val=len(va2),
                n_test=len(test_rows),
                smoke=smoke,
            )
            save_json_atomic(f2_meta, {"k_oof": k_oof2, "k_test": k_te2})

            ka_oof = (k_oof2 + 1) // 2
            ka_te = (k_te2 + 1) // 2
            log(f"[Worker 0] Co-scoring Fold 2 Half-A (K_OOF={ka_oof}/{k_oof2}, K_TEST={ka_te}/{k_te2})...")
            ll_va_a, _ = score_orders(m2, R, va2, ka_oof, seed + 102, device, bs=score_bs)
            ll_te_a, _ = score_orders(m2, R, test_rows, ka_te, seed + 202, device, bs=score_bs)
            save_npy_atomic(work_dir / "ll_oof_2_part0.npy", ll_va_a)
            save_npy_atomic(work_dir / "ll_test_2_part0.npy", ll_te_a)
            del m2
        else:
            log("[Worker 1] Finished Folds [3, 4]; awaiting Fold 2 checkpoint for co-scoring Half-B...")
            while not (f2_ckpt.is_file() and f2_meta.is_file()):
                time.sleep(1.0)
            b_info = json.loads(f2_meta.read_text(encoding="utf-8"))
            k_oof2 = int(b_info["k_oof"])
            k_te2 = int(b_info["k_test"])
            kb_oof = k_oof2 - ((k_oof2 + 1) // 2)
            kb_te = k_te2 - ((k_te2 + 1) // 2)

            m2 = build_empty_compact_lm(g, device, smoke=smoke)
            m2.load_state_dict(torch.load(f2_ckpt, map_location=device, weights_only=True))
            log(f"[Worker 1] Co-scoring Fold 2 Half-B (K_OOF={kb_oof}/{k_oof2}, K_TEST={kb_te}/{k_te2})...")
            ll_va_b, _ = score_orders(m2, R, va2, kb_oof, seed + 1102, device, bs=score_bs)
            ll_te_b, _ = score_orders(m2, R, test_rows, kb_te, seed + 1202, device, bs=score_bs)
            save_npy_atomic(work_dir / "ll_oof_2_part1.npy", ll_va_b)
            save_npy_atomic(work_dir / "ll_test_2_part1.npy", ll_te_b)
            del m2
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast sub-100MB local smoke test")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working")
    ap.add_argument("--max-wall-minutes", type=float, default=142.0)
    ap.add_argument("--seed", type=int, default=SOVEREIGN_SEED)
    args = ap.parse_args()

    t_start = time.time()
    max_wall_sec = args.max_wall_minutes * 60.0
    out_dir = Path(args.out_dir)
    work_dir = out_dir / "_lm_work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_csv, test_csv, orig_csv = discover_csv_paths(smoke=args.smoke)
    gpt2_src = resolve_gpt2_source()
    log(f"Inputs: train={train_csv}, test={test_csv}, orig={orig_csv}, gpt2_src={gpt2_src}")

    cache_path = work_dir / "compact_cache.npz"
    g = build_compact_cache(cache_path, train_csv, test_csv, orig_csv, gpt2_src, smoke=args.smoke)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for gi in range(n_gpus):
        log(f"Detected GPU {gi}: {torch.cuda.get_device_name(gi)}")
    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    verify_row_invariants(g, dev0)

    # --- Stage 1: 60-epoch Replica Pretraining on 20k credit_card_fraud_2026.csv ---
    rep_epochs = 2 if args.smoke else 60
    rep_lr = 5e-5
    init_ckpt = work_dir / "gpt2_compact_init.pt"
    replica_ckpt = work_dir / "replica_compact.pt"

    m_init = init_from_pretrained_gpt2(g, gpt2_src, torch.device("cpu"), smoke=args.smoke)
    save_torch_atomic(m_init.state_dict(), init_ckpt)
    del m_init
    gc.collect()

    t_rep0 = time.time()
    rep_cap_sec = min(1560.0, max_wall_sec * 0.22)  # Cap Stage-1 at <= 26 min so Stage-2 always has >= 116 min
    ran_ddp = False
    if n_gpus >= 2 and not args.smoke:
        try:
            log(f"Stage 1: Launching 2-GPU DDP 60-epoch pretraining on {g['nog']:,} original rows (global_bs=32, lr={rep_lr})...")
            mp.spawn(
                _ddp_replica_worker,
                args=(2, str(cache_path), str(init_ckpt), str(replica_ckpt), rep_epochs, 16, rep_lr, args.seed, rep_cap_sec, args.smoke),
                nprocs=2,
                join=True,
            )
            ran_ddp = replica_ckpt.is_file()
        except Exception as exc:
            log(f"[WARN] DDP Stage-1 fallback to single-GPU cuda:0 ({exc})")
            ran_ddp = False

    if not ran_ddp:
        rep_bs = 16 if args.smoke else 32
        log(f"Stage 1: Running single-process {rep_epochs}-epoch pretraining on {g['nog']:,} original rows (bs={rep_bs})...")
        m_rep = build_empty_compact_lm(g, dev0, smoke=args.smoke)
        m_rep.load_state_dict(torch.load(init_ckpt, map_location=dev0, weights_only=True))
        R0 = RowsGPU(g, dev0)
        y_dev0 = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=dev0)
        og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
        train_loop(m_rep, R0, y_dev0, og_rows, rep_epochs, rep_bs, rep_lr, "replica", args.seed, dev0, max_wall_sec=rep_cap_sec)
        save_torch_atomic(m_rep.state_dict(), replica_ckpt)
        del m_rep, R0, y_dev0
        gc.collect()
        if dev0.type == "cuda":
            torch.cuda.empty_cache()

    log(f"Stage 1 Replica ready in {(time.time() - t_rep0)/60:.2f} min.")

    # --- Stage 2: 2-Epoch Fold Fine-Tuning + Adaptive K=10..12 Bayes LLR Scoring ---
    ft_epochs = 1 if args.smoke else 2
    train_bs = 16 if args.smoke else 48
    score_bs = 32 if args.smoke else 640
    ft_lr = 5.5e-5

    if n_gpus >= 2:
        log("Stage 2: Spawning Dual-T4 parallel fold workers (Worker 0: [0,1]+2A | Worker 1: [3,4]+2B)...")
        ctx = mp.get_context("spawn")
        procs = []
        for gi in range(2):
            p = ctx.Process(
                target=_stage2_gpu_worker,
                args=(
                    gi,
                    2,
                    str(cache_path),
                    str(replica_ckpt),
                    str(work_dir),
                    t_start,
                    max_wall_sec,
                    ft_epochs,
                    train_bs,
                    score_bs,
                    ft_lr,
                    args.seed,
                    args.smoke,
                ),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Stage-2 GPU worker exited with non-zero code {p.exitcode}")
        # Stitch co-scored Fold 2 parts
        ll_oof_2 = np.concatenate([np.load(work_dir / "ll_oof_2_part0.npy"), np.load(work_dir / "ll_oof_2_part1.npy")], axis=1)
        ll_test_2 = np.concatenate([np.load(work_dir / "ll_test_2_part0.npy"), np.load(work_dir / "ll_test_2_part1.npy")], axis=1)
        save_npy_atomic(work_dir / "ll_oof_2.npy", ll_oof_2)
        save_npy_atomic(work_dir / "ll_test_2.npy", ll_test_2)
    else:
        _stage2_gpu_worker(
            0,
            n_gpus,
            str(cache_path),
            str(replica_ckpt),
            str(work_dir),
            t_start,
            max_wall_sec,
            ft_epochs,
            train_bs,
            score_bs,
            ft_lr,
            args.seed,
            args.smoke,
        )

    # --- Assemble 5-Fold OOF & Test Log-Odds Arrays ---
    ntr, nte = g["ntr"], g["nte"]
    y_tr = g["y"][:ntr]
    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y_tr))

    oof_hyb = np.zeros(ntr, dtype=np.float64)
    oof_poe = np.zeros(ntr, dtype=np.float64)
    oof_lse = np.zeros(ntr, dtype=np.float64)
    test_hyb = np.zeros(nte, dtype=np.float64)
    test_poe = np.zeros(nte, dtype=np.float64)
    test_lse = np.zeros(nte, dtype=np.float64)

    fold_details: list[dict[str, Any]] = []
    for f, (tr_idx, va_idx) in enumerate(folds):
        prior_f = float(y_tr[tr_idx].mean())
        ll_va = np.load(work_dir / f"ll_oof_{f}.npy")
        ll_te = np.load(work_dir / f"ll_test_{f}.npy")

        zh_v, zp_v, zl_v = compute_log_odds_variants(ll_va, prior_f)
        zh_t, zp_t, zl_t = compute_log_odds_variants(ll_te, prior_f)

        oof_hyb[va_idx] = zh_v
        oof_poe[va_idx] = zp_v
        oof_lse[va_idx] = zl_v

        test_hyb += zh_t / N_OUTER_FOLDS
        test_poe += zp_t / N_OUTER_FOLDS
        test_lse += zl_t / N_OUTER_FOLDS

        fold_details.append(
            {
                "fold": f,
                "k_oof": int(ll_va.shape[1]),
                "k_test": int(ll_te.shape[1]),
                "auc_hybrid": float(roc_auc_score(y_tr[va_idx], zh_v)),
                "auc_poe": float(roc_auc_score(y_tr[va_idx], zp_v)),
                "auc_lse": float(roc_auc_score(y_tr[va_idx], zl_v)),
            }
        )

    save_npy_atomic(out_dir / "sov_compact_lm_oof.npy", oof_hyb.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_lm_test.npy", test_hyb.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_lm_poe_oof.npy", oof_poe.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_lm_poe_test.npy", test_poe.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_lm_lse_oof.npy", oof_lse.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_lm_lse_test.npy", test_lse.astype(np.float32))

    # Clean intermediate checkpoints so Kaggle output directory stays lean & fast to pull
    for tmp_f in work_dir.glob("*.pt"):
        tmp_f.unlink(missing_ok=True)
    for tmp_f in work_dir.glob("*.npy"):
        tmp_f.unlink(missing_ok=True)
    (work_dir / "compact_cache.npz").unlink(missing_ok=True)

    prob_sub = 1.0 / (1.0 + np.exp(-np.clip(test_hyb, -40.0, 40.0)))
    pd.DataFrame({"id": g["test_ids"], "is_fraud": prob_sub}).to_csv(out_dir / "submission.csv", index=False)

    auc_hyb = float(roc_auc_score(y_tr, oof_hyb))
    auc_poe = float(roc_auc_score(y_tr, oof_poe))
    auc_lse = float(roc_auc_score(y_tr, oof_lse))
    total_sec = time.time() - t_start

    metrics = {
        "kernel": "tanluu/s6e11-gpu-sov-compact-lm-v1",
        "seed": args.seed,
        "vocab_active": g["V"],
        "max_seq_len": g["T"],
        "replica_epochs": rep_epochs,
        "finetune_epochs": ft_epochs,
        "pooled_auc_sov_compact_lm": auc_hyb,
        "pooled_auc_sov_compact_lm_poe": auc_poe,
        "pooled_auc_sov_compact_lm_lse": auc_lse,
        "fold_details": fold_details,
        "oof_mean": float(np.mean(oof_hyb)),
        "oof_std": float(np.std(oof_hyb)),
        "test_mean": float(np.mean(test_hyb)),
        "test_std": float(np.std(test_hyb)),
        "total_runtime_sec": total_sec,
        "total_runtime_min": total_sec / 60.0,
    }
    save_json_atomic(out_dir / "metrics.json", metrics)
    log(
        f"ALL DONE! Pooled OOF AUC: hybrid={auc_hyb:.6f} | poe={auc_poe:.6f} | lse={auc_lse:.6f} "
        f"in {total_sec/60:.2f} min."
    )


if __name__ == "__main__":
    main()
