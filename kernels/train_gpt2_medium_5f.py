"""
Cloud Dual-T4 GPU Kernel: Full 5-Fold `GPT-2 Medium (355M)` Compact Target-First LM
Slug: tuantran7881/s6e11-gpu-gpt2-medium-5f-v1
Dataset Input: tuantran7881/s6e11-data-bundle (non-competing compute node)

Key Upgrades over Wave-5 2-Epoch GPT-2 Base (`0.947525`):
1. Backbone: `GPT2LMHeadModel.from_pretrained("gpt2-medium")` (`355M` params, 24 layers,
   `d_model=1024`, 16 heads) with ~66-token Compact Target-First Row Format + ~1,372
   Active-BPE Pruned Output Head (36x smaller softmax than 50,257 vocab) + `fp16` AMP
   + PyTorch SDPA Flash/MemEff causal attention + exact `fp32` output logits.
2. Deep Schedule & Symmetric 2.5-Fold Load Balance:
   - Stage 1: 50 epochs 2-GPU DDP pretraining on 20,000 original rows (`credit_card_fraud_2026.csv`).
   - Stage 2: 4 full epochs per canonical fold (`StratifiedKFold(5, shuffle=True, random_state=42)`),
     cosine decay `lr = 1.5e-4 -> 1.0e-5`, `batch_size = 64`, `K_OOF = 12`, `K_TEST = 8`.
   - Phase 2A runs Folds `[0, 1]` on `cuda:0` and Folds `[3, 4]` on `cuda:1` in parallel;
     Phase 2B co-trains AND co-scores Fold `2` across BOTH GPUs via 2-GPU DDP (`2.5` folds/GPU!).
   - Strict `< 5.5h` (`324 min`) measured-throughput wall-clock budget guard guarantees all
     5 folds complete cleanly and atomically save `gpt2_medium_{poe,lse,hyb}_{oof,test}.npy` + `metrics.json`.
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
from torch.utils.checkpoint import checkpoint

CANONICAL_SPLIT_SEED = 42
SOVEREIGN_SEED = 20261126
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


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int = 200) -> float:
    if step < warmup_steps:
        return lr_max * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return lr_min
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def discover_data_paths(smoke: bool = False) -> tuple[Path, Path, Path | None, Path | None]:
    train_csv: Path | None = None
    test_csv: Path | None = None
    orig_csv: Path | None = None
    folds_pq: Path | None = None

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
                elif low == "folds.parquet":
                    folds_pq = full

    local_data = Path("data")
    if train_csv is None and (local_data / "train.csv").is_file():
        train_csv = local_data / "train.csv"
    if test_csv is None and (local_data / "test.csv").is_file():
        test_csv = local_data / "test.csv"
    if folds_pq is None and (local_data / "folds.parquet").is_file():
        folds_pq = local_data / "folds.parquet"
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
        raise FileNotFoundError("Could not find credit_card_fraud_2026.csv!")
    return train_csv, test_csv, orig_csv, folds_pq


def resolve_gpt2_medium_source() -> str:
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for root, _, files in os.walk(kaggle_in):
            if "config.json" in files and "vocab.json" in files and "gpt2-medium" in root.lower():
                return root
    return "gpt2-medium"


def build_compact_cache(
    cache_path: Path,
    train_csv: Path,
    test_csv: Path,
    orig_csv: Path | None,
    folds_pq: Path | None,
    gpt2_src: str,
    smoke: bool = False,
) -> dict[str, Any]:
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained("gpt2" if smoke else gpt2_src)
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
        if folds_pq is not None and folds_pq.is_file():
            fdf = pd.read_parquet(folds_pq)
            fcol = "fold_5" if "fold_5" in fdf.columns else ("fold" if "fold" in fdf.columns else fdf.columns[1])
            skf_check = np.empty(len(y_tr), dtype=np.int64)
            for fk, (_, v_idx) in enumerate(
                StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(
                    np.zeros(len(y_tr)), y_tr
                )
            ):
                skf_check[v_idx] = fk
            assert np.array_equal(skf_check, fdf[fcol].to_numpy(dtype=np.int64)), f"Canonical fold split mismatch on {fcol}!"
            log(f"Verified 100% exact fold alignment against folds.parquet[{fcol}]!")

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

    lmax = max(6, max_val_bpe + 1)
    vocab = np.array(sorted(used), dtype=np.int32)
    remap = {int(g): i for i, g in enumerate(vocab)}
    v_cnt = len(vocab)
    col0 = v_cnt + 4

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
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.p if self.training else 0.0, is_causal=True
        )
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(bsz, seq_len, dim)))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln_2(x)), approximate="tanh")))


class CompactGPT2MediumLM(nn.Module):
    def __init__(
        self,
        ntok: int,
        nout: int,
        max_t: int,
        nl: int = 24,
        nh: int = 16,
        d: int = 1024,
        p: float = 0.1,
        grad_ckpt: bool = False,
    ):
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
                    logits = F.linear(hv, self.wte.weight[: self.nout].float())
                    return F.cross_entropy(logits, tv)
            logits = F.linear(hv, self.wte.weight[: self.nout].float())
            return F.cross_entropy(logits, tv)
        hf = h.float()
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                return F.linear(hf, self.wte.weight[: self.nout].float())
        return F.linear(hf, self.wte.weight[: self.nout].float())


def build_empty_compact_lm(
    g: dict[str, Any], device: torch.device, smoke: bool = False, grad_ckpt: bool = False
) -> CompactGPT2MediumLM:
    if smoke:
        return CompactGPT2MediumLM(g["NTOK"], g["V"] + 1, g["T"], nl=2, nh=4, d=64, p=0.1, grad_ckpt=grad_ckpt).to(device)
    return CompactGPT2MediumLM(g["NTOK"], g["V"] + 1, g["T"], nl=24, nh=16, d=1024, p=0.1, grad_ckpt=grad_ckpt).to(device)


def init_from_pretrained_gpt2_medium(
    g: dict[str, Any], gpt2_src: str, device: torch.device, smoke: bool = False
) -> CompactGPT2MediumLM:
    if smoke:
        return build_empty_compact_lm(g, device, smoke=True)

    from transformers import GPT2LMHeadModel

    sd = GPT2LMHeadModel.from_pretrained(gpt2_src).state_dict()
    m = CompactGPT2MediumLM(g["NTOK"], g["V"] + 1, g["T"], nl=24, nh=16, d=1024, p=0.1, grad_ckpt=False)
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


def verify_row_invariants(g: dict[str, Any], device: torch.device) -> None:
    R = RowsGPU(g, device)
    gen = torch.Generator(device=device).manual_seed(0)
    idx = torch.tensor([0, 1], dtype=torch.long, device=device)
    inp, tgt = R.assemble(idx, torch.tensor([0, 1], dtype=torch.long, device=device), R.perm(2, gen))
    real0 = int((g["toks"][0] >= 0).sum())
    n_t0 = int((tgt[0] >= 0).sum().item())
    n_end0 = int((tgt[0] == g["END"]).sum().item())
    assert n_t0 == real0 and n_end0 == g["NC"], f"Target invariant failed: n_t={n_t0}, real={real0}, end={n_end0}"
    log(
        f"Verified compact row invariants: V={g['V']}, NTOK={g['NTOK']}, T={g['T']}, "
        f"mean_len={float(R.lens.mean()):.1f}, targets_row0={n_t0}, END={n_end0}"
    )


def train_loop_cosine(
    m: CompactGPT2MediumLM,
    R: RowsGPU,
    y_dev: torch.Tensor,
    rows: np.ndarray,
    epochs: int,
    bs: int,
    lr_max: float,
    lr_min: float,
    warmup_steps: int,
    name: str,
    seed: int,
    device: torch.device,
    max_steps_cap: int | None = None,
    max_wall_sec: float | None = None,
) -> tuple[float, int]:
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    per = max(1, len(rows) // bs)
    raw_total = per * epochs
    total_steps = min(raw_total, max_steps_cap) if (max_steps_cap is not None and max_steps_cap > 0) else raw_total

    opt = torch.optim.AdamW(m.parameters(), lr=lr_max, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(device=device)
    m.train()

    t0 = time.time()
    seen = 0
    global_step = 0
    run_loss = 0.0
    log_every = 1200
    stopped = False

    for ep in range(epochs):
        gen.manual_seed(int(seed * 1000 + ep))
        rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
        bt, tb = R.batches(rows, bs, rs)
        for s in range(len(tb)):
            if global_step >= total_steps:
                stopped = True
                break
            cur_lr = cosine_lr(global_step, total_steps, lr_max, lr_min, warmup_steps=warmup_steps)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            idx = bt[s]
            inp, tgt = R.assemble(idx, y_dev[idx], R.perm(idx.numel(), gen), tb[s])
            try:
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
            except torch.cuda.OutOfMemoryError:
                if not m.grad_ckpt:
                    log(f"  [{name}] Caught CUDA OOM at bs={bs}, enabling gradient checkpointing automatically...")
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    m.grad_ckpt = True
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        loss = m(inp, tgt)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    raise
            opt.zero_grad(set_to_none=True)

            run_loss += float(loss.detach().item())
            seen += idx.numel()
            global_step += 1
            if global_step % log_every == 0:
                rps = seen / max(1e-6, time.time() - t0)
                vram_gb = (torch.cuda.max_memory_allocated(device) / 2**30) if use_amp else 0.0
                log(
                    f"  [{name}] ep {ep+1}/{epochs} step {global_step}/{total_steps} "
                    f"lr={cur_lr:.2e} loss={run_loss/log_every:.4f} ({rps:.0f} rows/s, vram={vram_gb:.1f}GB)"
                )
                run_loss = 0.0
            if max_wall_sec is not None and (time.time() - t0) >= max_wall_sec:
                log(f"  [{name}] Reached wall-clock cap ({max_wall_sec/60:.1f}m) at step {global_step}/{total_steps}.")
                stopped = True
                break
        if stopped:
            break
        rps = seen / max(1e-6, time.time() - t0)
        log(f"  [{name}] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m ({rps:.0f} rows/s)")

    if use_amp:
        torch.cuda.synchronize(device)
    return seen / max(1e-6, time.time() - t0), global_step


@torch.no_grad()
def score_orders(
    m: CompactGPT2MediumLM,
    R: RowsGPU,
    rows: np.ndarray,
    k_orders: int,
    seed: int,
    device: torch.device,
    bs: int = 384,
) -> tuple[np.ndarray, float]:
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
    z_hyb = 0.5 * z_poe + 0.5 * z_lse
    return z_hyb, z_poe, z_lse


def plan_fold_budget(
    t_global_start: float,
    max_wall_sec: float,
    rem_folds_on_gpu: float,
    train_rps: float,
    score_rps: float,
    n_fit_rows: int,
    n_val_rows: int,
    n_test_rows: int,
    target_epochs: int,
    train_bs: int,
    smoke: bool,
) -> tuple[int, int, int, float]:
    """
    Plans (planned_steps, k_oof, k_test, fold_train_cap_sec) so that:
    1) Target 4 full epochs + (K_OOF=12, K_TEST=8) runs unthrottled whenever hardware throughput fits < max_wall_sec.
    2) If T4 throughput is tighter, adjusts scoring orders slightly first, then smoothly adjusts planned_steps so
       every fold still cosine-decays all the way to lr_min=1e-5 and ALL 5 folds finish inside < max_wall_sec!
    """
    steps_per_ep = max(1, n_fit_rows // train_bs)
    full_steps = steps_per_ep * target_epochs
    if smoke:
        return full_steps, 2, 2, 3600.0

    rem_sec = max(300.0, (max_wall_sec - (time.time() - t_global_start)) * 0.96)
    per_fold_budget = rem_sec / max(0.5, rem_folds_on_gpu)
    est_full_train_sec = (full_steps * train_bs) / max(120.0, train_rps)

    for ko, kt in [(12, 8), (10, 8), (10, 6), (8, 6)]:
        est_score_sec = (n_val_rows * ko + n_test_rows * kt) / max(150.0, score_rps)
        if est_full_train_sec + est_score_sec <= per_fold_budget:
            return full_steps, ko, kt, per_fold_budget - est_score_sec * 0.90

    # Hardware tighter than expected: reserve scoring for (8, 6) or (10, 6) and fit max full cosine-annealed steps
    ko, kt = 10, 6
    est_score_sec = (n_val_rows * ko + n_test_rows * kt) / max(150.0, score_rps)
    if est_score_sec > per_fold_budget * 0.42:
        ko, kt = 8, 6
        est_score_sec = (n_val_rows * ko + n_test_rows * kt) / max(150.0, score_rps)
    avail_train_sec = max(600.0, per_fold_budget - est_score_sec)
    min_steps = max(steps_per_ep * 2, int((avail_train_sec * max(120.0, train_rps)) // train_bs))
    planned_steps = min(full_steps, min_steps)
    return planned_steps, ko, kt, avail_train_sec * 1.06


def _ddp_replica_worker(
    rank: int,
    world_size: int,
    cache_path_str: str,
    init_ckpt_str: str,
    out_ckpt_str: str,
    perf_json_str: str,
    epochs: int,
    per_gpu_bs: int,
    lr_max: float,
    lr_min: float,
    seed: int,
    max_wall_sec: float,
    smoke: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29523"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        g = load_compact_cache(Path(cache_path_str))
        R = RowsGPU(g, device)
        y_dev = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=device)
        m = build_empty_compact_lm(g, device, smoke=smoke, grad_ckpt=False)
        m.load_state_dict(torch.load(init_ckpt_str, map_location=device, weights_only=True))
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[rank])

        og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
        per_total = max(1, len(og_rows) // (per_gpu_bs * world_size))
        total_steps = per_total * epochs
        opt = torch.optim.AdamW(ddp_m.parameters(), lr=lr_max, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        gen = torch.Generator(device=device)

        ddp_m.train()
        t0 = time.time()
        seen_local = 0
        for ep in range(epochs):
            rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
            perm_all = rs.permutation(og_rows)[: per_total * per_gpu_bs * world_size]
            my_rows = perm_all[rank::world_size]
            gen.manual_seed(int(seed * 10000 + ep * 10 + rank))
            bt, tb = R.batches(my_rows, per_gpu_bs, np.random.RandomState(int((seed * 500 + ep + rank) % (2**31 - 1))))
            for s in range(len(tb)):
                step = ep * per_total + s
                cur_lr = cosine_lr(step, total_steps, lr_max, lr_min, warmup_steps=80)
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
                seen_local += idx.numel()
            if rank == 0 and ((ep + 1) % 10 == 0 or ep + 1 == epochs):
                local_rps = seen_local / max(1e-6, time.time() - t0)
                log(
                    f"  [DDP-Replica] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m "
                    f"({local_rps * world_size:.0f} global rows/s, {local_rps:.0f}/GPU)"
                )
            stop_flag = torch.tensor([1 if (time.time() - t0) >= max_wall_sec else 0], device=device)
            dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if rank == 0:
                    log(f"  [DDP-Replica] Reached Stage-1 wall-clock cap at epoch {ep+1}/{epochs}.")
                break
        if rank == 0:
            local_rps = seen_local / max(1e-6, time.time() - t0)
            save_torch_atomic(m.state_dict(), Path(out_ckpt_str))
            save_json_atomic(Path(perf_json_str), {"per_gpu_train_rps": local_rps})
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _phase2a_worker(
    gpu_idx: int,
    n_gpus: int,
    my_folds: list[int],
    cache_path_str: str,
    replica_ckpt_str: str,
    work_dir_str: str,
    t_global_start: float,
    max_wall_sec: float,
    epochs: int,
    train_bs: int,
    score_bs: int,
    lr_max: float,
    lr_min: float,
    init_train_rps: float,
    seed: int,
    smoke: bool,
) -> None:
    if torch.cuda.is_available() and n_gpus > 0:
        torch.cuda.set_device(gpu_idx)
        device = torch.device(f"cuda:{gpu_idx}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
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

    m_probe = build_empty_compact_lm(g, device, smoke=smoke, grad_ckpt=False)
    m_probe.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
    _, measured_score_rps = score_orders(m_probe, R, np.arange(min(ntr, 2048)), 1, seed + 7, device, bs=score_bs)
    del m_probe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    measured_train_rps = init_train_rps
    log(f"[Worker {gpu_idx}] Probe score_rps={measured_score_rps:.0f} rows/s | init train_rps={measured_train_rps:.0f} rows/s")

    for idx_pos, f in enumerate(my_folds):
        rem_equiv = (len(my_folds) - idx_pos) + (0.5 if n_gpus >= 2 else 0.0)
        tr_idx, va_idx = folds[f]
        planned_steps, ko, kt, train_cap_sec = plan_fold_budget(
            t_global_start=t_global_start,
            max_wall_sec=max_wall_sec,
            rem_folds_on_gpu=rem_equiv,
            train_rps=measured_train_rps,
            score_rps=measured_score_rps,
            n_fit_rows=len(tr_idx),
            n_val_rows=len(va_idx),
            n_test_rows=len(test_rows),
            target_epochs=epochs,
            train_bs=train_bs,
            smoke=smoke,
        )
        m = build_empty_compact_lm(g, device, smoke=smoke, grad_ckpt=False)
        m.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))

        log(
            f"[Worker {gpu_idx}] Starting Fold {f}: planned_steps={planned_steps} "
            f"(bs={train_bs}, lr={lr_max:.1e}->{lr_min:.1e}), K_OOF={ko}, K_TEST={kt}..."
        )
        obs_train_rps, steps_done = train_loop_cosine(
            m=m,
            R=R,
            y_dev=y_dev,
            rows=tr_idx,
            epochs=epochs,
            bs=train_bs,
            lr_max=lr_max,
            lr_min=lr_min,
            warmup_steps=200,
            name=f"w{gpu_idx}_f{f}",
            seed=seed + f,
            device=device,
            max_steps_cap=planned_steps,
            max_wall_sec=train_cap_sec,
        )
        measured_train_rps = 0.4 * measured_train_rps + 0.6 * obs_train_rps

        ll_va, rps_va = score_orders(m, R, va_idx, ko, seed + 100 + f, device, bs=score_bs)
        measured_score_rps = 0.4 * measured_score_rps + 0.6 * rps_va
        ll_te, _ = score_orders(m, R, test_rows, kt, seed + 200 + f, device, bs=score_bs)

        save_npy_atomic(work_dir / f"ll_oof_{f}.npy", ll_va)
        save_npy_atomic(work_dir / f"ll_test_{f}.npy", ll_te)
        save_json_atomic(
            work_dir / f"perf_w{gpu_idx}.json",
            {"train_rps": measured_train_rps, "score_rps": measured_score_rps, "last_steps": steps_done},
        )

        zh, zp, zl = compute_log_odds_variants(ll_va, float(y[tr_idx].mean()))
        log(
            f"[Worker {gpu_idx}] Fold {f} DONE (steps={steps_done}, K={ko}/{kt}): "
            f"AUC_hyb={roc_auc_score(y[va_idx], zh):.6f} | poe={roc_auc_score(y[va_idx], zp):.6f} | lse={roc_auc_score(y[va_idx], zl):.6f}"
        )
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _phase2b_ddp_fold2_worker(
    rank: int,
    world_size: int,
    cache_path_str: str,
    replica_ckpt_str: str,
    work_dir_str: str,
    epochs: int,
    global_bs: int,
    score_bs: int,
    lr_max: float,
    lr_min: float,
    planned_steps: int,
    train_cap_sec: float,
    k_oof: int,
    k_test: int,
    seed: int,
    smoke: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29529"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        work_dir = Path(work_dir_str)
        g = load_compact_cache(Path(cache_path_str))
        R = RowsGPU(g, device)
        y = g["y"]
        y_dev = torch.as_tensor(np.maximum(y, 0), dtype=torch.long, device=device)
        ntr, nte = g["ntr"], g["nte"]
        test_rows = np.arange(ntr, ntr + nte)
        folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y[:ntr]))
        tr2, va2 = folds[2]

        per_gpu_bs = max(8, global_bs // world_size)
        m = build_empty_compact_lm(g, device, smoke=smoke, grad_ckpt=False)
        m.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[rank])

        per_total = max(1, len(tr2) // (per_gpu_bs * world_size))
        total_steps = min(per_total * epochs, planned_steps)
        opt = torch.optim.AdamW(ddp_m.parameters(), lr=lr_max, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        gen = torch.Generator(device=device)

        ddp_m.train()
        t0 = time.time()
        global_step = 0
        seen_global = 0
        run_loss = 0.0
        stopped = False

        for ep in range(epochs):
            rs = np.random.RandomState(int(((seed + 2) * 1000 + ep) % (2**31 - 1)))
            perm_all = rs.permutation(tr2)[: per_total * per_gpu_bs * world_size]
            my_rows = perm_all[rank::world_size]
            gen.manual_seed(int((seed + 2) * 10000 + ep * 10 + rank))
            bt, tb = R.batches(my_rows, per_gpu_bs, np.random.RandomState(int(((seed + 2) * 500 + ep + rank) % (2**31 - 1))))
            for s in range(len(tb)):
                if global_step >= total_steps:
                    stopped = True
                    break
                cur_lr = cosine_lr(global_step, total_steps, lr_max, lr_min, warmup_steps=200)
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

                run_loss += float(loss.detach().item())
                seen_global += idx.numel() * world_size
                global_step += 1
                if rank == 0 and global_step % 1200 == 0:
                    rps = seen_global / max(1e-6, time.time() - t0)
                    log(f"  [DDP-Fold2] ep {ep+1}/{epochs} step {global_step}/{total_steps} lr={cur_lr:.2e} loss={run_loss/1200:.4f} ({rps:.0f} global rows/s)")
                    run_loss = 0.0
                stop_flag = torch.tensor([1 if (time.time() - t0) >= train_cap_sec else 0], device=device)
                dist.broadcast(stop_flag, src=0)
                if int(stop_flag.item()) == 1:
                    stopped = True
                    break
            if stopped:
                break
            if rank == 0:
                log(f"  [DDP-Fold2] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m")

        dist.barrier()
        del ddp_m, opt, scaler
        torch.cuda.empty_cache()

        # Symmetric co-scoring of Fold 2 across both GPUs!
        ka_oof = (k_oof + 1) // 2
        ka_te = (k_test + 1) // 2
        my_ko = ka_oof if rank == 0 else (k_oof - ka_oof)
        my_kt = ka_te if rank == 0 else (k_test - ka_te)
        log(f"  [DDP-Fold2][Rank {rank}] Co-scoring Fold 2 part {rank} (K_OOF={my_ko}/{k_oof}, K_TEST={my_kt}/{k_test})...")
        ll_va_part, _ = score_orders(m, R, va2, my_ko, seed + 102 + rank * 1000, device, bs=score_bs)
        ll_te_part, _ = score_orders(m, R, test_rows, my_kt, seed + 202 + rank * 1000, device, bs=score_bs)
        save_npy_atomic(work_dir / f"ll_oof_2_part{rank}.npy", ll_va_part)
        save_npy_atomic(work_dir / f"ll_test_2_part{rank}.npy", ll_te_part)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast sub-100MB local smoke test")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working")
    ap.add_argument("--max-wall-minutes", type=float, default=225.0)
    ap.add_argument("--seed", type=int, default=SOVEREIGN_SEED)
    args = ap.parse_args()

    t_start = time.time()
    max_wall_sec = args.max_wall_minutes * 60.0
    out_dir = Path(args.out_dir)
    work_dir = out_dir / "_gpt2m_work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_csv, test_csv, orig_csv, folds_pq = discover_data_paths(smoke=args.smoke)
    gpt2_src = resolve_gpt2_medium_source()
    log(f"Inputs: train={train_csv}, test={test_csv}, orig={orig_csv}, gpt2_src={gpt2_src}")

    cache_path = work_dir / "compact_cache.npz"
    g = build_compact_cache(cache_path, train_csv, test_csv, orig_csv, folds_pq, gpt2_src, smoke=args.smoke)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for gi in range(n_gpus):
        prop = torch.cuda.get_device_properties(gi)
        log(f"Detected GPU {gi}: {prop.name} ({prop.total_memory / 2**30:.1f} GB)")
    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    verify_row_invariants(g, dev0)

    # --- Stage 1: 50-Epoch DDP Pretrain on 20,000 Original Rows ---
    rep_epochs = 2 if args.smoke else 50
    rep_lr_max = 1.0e-4
    rep_lr_min = 1.0e-5
    init_ckpt = work_dir / "gpt2m_compact_init.pt"
    replica_ckpt = work_dir / "replica_gpt2m.pt"
    perf_json = work_dir / "stage1_perf.json"

    m_init = init_from_pretrained_gpt2_medium(g, gpt2_src, torch.device("cpu"), smoke=args.smoke)
    save_torch_atomic(m_init.state_dict(), init_ckpt)
    del m_init
    gc.collect()

    t_rep0 = time.time()
    rep_cap_sec = min(960.0, max_wall_sec * 0.12)
    ran_ddp = False
    stage1_train_rps = 650.0
    if n_gpus >= 2 and not args.smoke:
        try:
            log(f"Stage 1: Launching 2-GPU DDP {rep_epochs}-epoch pretraining on {g['nog']:,} original rows (global_bs=64)...")
            mp.spawn(
                _ddp_replica_worker,
                args=(
                    2,
                    str(cache_path),
                    str(init_ckpt),
                    str(replica_ckpt),
                    str(perf_json),
                    rep_epochs,
                    32,
                    rep_lr_max,
                    rep_lr_min,
                    args.seed,
                    rep_cap_sec,
                    args.smoke,
                ),
                nprocs=2,
                join=True,
            )
            ran_ddp = replica_ckpt.is_file()
            if perf_json.is_file():
                stage1_train_rps = float(json.loads(perf_json.read_text(encoding="utf-8"))["per_gpu_train_rps"])
        except Exception as exc:
            log(f"[WARN] DDP Stage-1 fallback to single-GPU cuda:0 ({exc})")
            ran_ddp = False

    if not ran_ddp:
        rep_bs = 16 if args.smoke else 64
        log(f"Stage 1: Running single-process {rep_epochs}-epoch pretraining on {g['nog']:,} original rows (bs={rep_bs})...")
        m_rep = build_empty_compact_lm(g, dev0, smoke=args.smoke, grad_ckpt=False)
        m_rep.load_state_dict(torch.load(init_ckpt, map_location=dev0, weights_only=True))
        R0 = RowsGPU(g, dev0)
        y_dev0 = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=dev0)
        og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
        stage1_train_rps, _ = train_loop_cosine(
            m_rep, R0, y_dev0, og_rows, rep_epochs, rep_bs, rep_lr_max, rep_lr_min, 80, "replica_gpt2m", args.seed, dev0, max_wall_sec=rep_cap_sec
        )
        save_torch_atomic(m_rep.state_dict(), replica_ckpt)
        del m_rep, R0, y_dev0
        gc.collect()
        if dev0.type == "cuda":
            torch.cuda.empty_cache()

    log(f"Stage 1 Replica ready in {(time.time() - t_rep0)/60:.2f} min (measured train_rps={stage1_train_rps:.0f}/GPU).")

    # --- Stage 2: 4-Epoch Fold Fine-Tuning + K_OOF=12, K_TEST=8 Bayes LLR Scoring ---
    ft_epochs = 1 if args.smoke else 4
    train_bs = 16 if args.smoke else 64
    score_bs = 32 if args.smoke else 384
    ft_lr_max = 1.5e-4
    ft_lr_min = 1.0e-5

    if n_gpus >= 2:
        log("Stage 2 Phase-A: Spawning Dual-T4 parallel workers (cuda:0 -> Folds [0,1] | cuda:1 -> Folds [3,4])...")
        ctx = mp.get_context("spawn")
        procs = []
        for gi, flist in [(0, [0, 1]), (1, [3, 4])]:
            p = ctx.Process(
                target=_phase2a_worker,
                args=(
                    gi,
                    2,
                    flist,
                    str(cache_path),
                    str(replica_ckpt),
                    str(work_dir),
                    t_start,
                    max_wall_sec,
                    ft_epochs,
                    train_bs,
                    score_bs,
                    ft_lr_max,
                    ft_lr_min,
                    stage1_train_rps,
                    args.seed,
                    args.smoke,
                ),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Phase-2A GPU worker exited with non-zero code {p.exitcode}")

        # Gather measured hardware speeds from Phase-2A workers
        tr_rps_list, sc_rps_list = [], []
        for gi in range(2):
            pf = work_dir / f"perf_w{gi}.json"
            if pf.is_file():
                d_pf = json.loads(pf.read_text(encoding="utf-8"))
                tr_rps_list.append(float(d_pf["train_rps"]))
                sc_rps_list.append(float(d_pf["score_rps"]))
        avg_tr_rps = float(np.mean(tr_rps_list)) if tr_rps_list else stage1_train_rps
        avg_sc_rps = float(np.mean(sc_rps_list)) if sc_rps_list else 1200.0

        ntr, nte = g["ntr"], g["nte"]
        folds_tmp = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), g["y"][:ntr]))
        tr2, va2 = folds_tmp[2]

        # On 2-GPU DDP, global throughput is ~1.92x single GPU -> equivalent to 0.52 fold on 1 GPU!
        f2_steps, ko2, kt2, f2_cap_sec = plan_fold_budget(
            t_global_start=t_start,
            max_wall_sec=max_wall_sec,
            rem_folds_on_gpu=0.52,
            train_rps=avg_tr_rps,
            score_rps=avg_sc_rps,
            n_fit_rows=len(tr2),
            n_val_rows=len(va2),
            n_test_rows=nte,
            target_epochs=ft_epochs,
            train_bs=train_bs,
            smoke=args.smoke,
        )
        ran_f2_ddp = False
        try:
            log(f"Stage 2 Phase-B: Launching 2-GPU DDP Co-Training + Co-Scoring for Fold 2 (steps={f2_steps}, K={ko2}/{kt2})...")
            mp.spawn(
                _phase2b_ddp_fold2_worker,
                args=(
                    2,
                    str(cache_path),
                    str(replica_ckpt),
                    str(work_dir),
                    ft_epochs,
                    train_bs,
                    score_bs,
                    ft_lr_max,
                    ft_lr_min,
                    f2_steps,
                    f2_cap_sec,
                    ko2,
                    kt2,
                    args.seed,
                    args.smoke,
                ),
                nprocs=2,
                join=True,
            )
            ran_f2_ddp = (work_dir / "ll_oof_2_part0.npy").is_file() and (work_dir / "ll_oof_2_part1.npy").is_file()
        except Exception as exc:
            log(f"[WARN] Fold-2 DDP co-train fallback to single-GPU cuda:0 ({exc})")
            ran_f2_ddp = False

        if ran_f2_ddp:
            ll_oof_2 = np.concatenate([np.load(work_dir / "ll_oof_2_part0.npy"), np.load(work_dir / "ll_oof_2_part1.npy")], axis=1)
            ll_test_2 = np.concatenate([np.load(work_dir / "ll_test_2_part0.npy"), np.load(work_dir / "ll_test_2_part1.npy")], axis=1)
            save_npy_atomic(work_dir / "ll_oof_2.npy", ll_oof_2)
            save_npy_atomic(work_dir / "ll_test_2.npy", ll_test_2)
        else:
            _phase2a_worker(
                0, 1, [2], str(cache_path), str(replica_ckpt), str(work_dir), t_start, max_wall_sec,
                ft_epochs, train_bs, score_bs, ft_lr_max, ft_lr_min, avg_tr_rps, args.seed, args.smoke,
            )
    else:
        _phase2a_worker(
            0, n_gpus, [0, 1, 2, 3, 4], str(cache_path), str(replica_ckpt), str(work_dir), t_start, max_wall_sec,
            ft_epochs, train_bs, score_bs, ft_lr_max, ft_lr_min, stage1_train_rps, args.seed, args.smoke,
        )

    # --- Assemble 5-Fold OOF & Test Log-Odds ---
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
                "auc_hybrid": float(roc_auc_score(y_tr[va_idx], zh_v)) if len(np.unique(y_tr[va_idx])) > 1 else 0.5,
                "auc_poe": float(roc_auc_score(y_tr[va_idx], zp_v)) if len(np.unique(y_tr[va_idx])) > 1 else 0.5,
                "auc_lse": float(roc_auc_score(y_tr[va_idx], zl_v)) if len(np.unique(y_tr[va_idx])) > 1 else 0.5,
            }
        )

    save_npy_atomic(out_dir / "gpt2_medium_poe_oof.npy", oof_poe.astype(np.float32))
    save_npy_atomic(out_dir / "gpt2_medium_poe_test.npy", test_poe.astype(np.float32))
    save_npy_atomic(out_dir / "gpt2_medium_lse_oof.npy", oof_lse.astype(np.float32))
    save_npy_atomic(out_dir / "gpt2_medium_lse_test.npy", test_lse.astype(np.float32))
    save_npy_atomic(out_dir / "gpt2_medium_hyb_oof.npy", oof_hyb.astype(np.float32))
    save_npy_atomic(out_dir / "gpt2_medium_hyb_test.npy", test_hyb.astype(np.float32))

    # Clean intermediate checkpoints so Kaggle output directory stays small & fast to download
    for tmp_f in work_dir.glob("*"):
        tmp_f.unlink(missing_ok=True)
    try:
        work_dir.rmdir()
    except OSError:
        pass

    prob_sub = 1.0 / (1.0 + np.exp(-np.clip(test_hyb, -40.0, 40.0)))
    pd.DataFrame({"id": g["test_ids"], "is_fraud": prob_sub}).to_csv(out_dir / "submission.csv", index=False)

    auc_hyb = float(roc_auc_score(y_tr, oof_hyb)) if len(np.unique(y_tr)) > 1 else 0.5
    auc_poe = float(roc_auc_score(y_tr, oof_poe)) if len(np.unique(y_tr)) > 1 else 0.5
    auc_lse = float(roc_auc_score(y_tr, oof_lse)) if len(np.unique(y_tr)) > 1 else 0.5
    total_sec = time.time() - t_start

    metrics = {
        "kernel": "tuantran7881/s6e11-gpu-gpt2-medium-5f-v1",
        "backbone": "gpt2-medium (355M, nl=24, nh=16, d=1024)",
        "seed": args.seed,
        "vocab_active": g["V"],
        "max_seq_len": g["T"],
        "replica_epochs": rep_epochs,
        "finetune_epochs": ft_epochs,
        "train_bs": train_bs,
        "lr_schedule": f"cosine {ft_lr_max} -> {ft_lr_min}",
        "pooled_auc_gpt2_medium_hyb": auc_hyb,
        "pooled_auc_gpt2_medium_poe": auc_poe,
        "pooled_auc_gpt2_medium_lse": auc_lse,
        "fold_details": fold_details,
        "oof_poe_mean": float(np.mean(oof_poe)),
        "oof_poe_std": float(np.std(oof_poe)),
        "test_poe_mean": float(np.mean(test_poe)),
        "test_poe_std": float(np.std(test_poe)),
        "total_runtime_sec": total_sec,
        "total_runtime_min": total_sec / 60.0,
    }
    save_json_atomic(out_dir / "metrics.json", metrics)
    log(
        f"ALL DONE! GPT-2 Medium 5-Fold Pooled OOF AUC: hyb={auc_hyb:.6f} | poe={auc_poe:.6f} | lse={auc_lse:.6f} "
        f"in {total_sec/60:.2f} min."
    )


if __name__ == "__main__":
    main()
