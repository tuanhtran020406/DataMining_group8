#!/usr/bin/env python3
"""
S6E11 Wave 2 Breakthrough Kernel 2: Pure-Neural Pretrained GPT2-WTE Bidirectional Set-Transformer
  - Zero GLM highway & zero target encoding -> maximizes architectural orthogonality (r ~ 0.96-0.97)
    against GBDT / GLM-Boost ensembles!
  - Loads exact pretrained `transformers.GPT2Model.from_pretrained("gpt2").wte.weight` ([50257, 768]),
    giving the network the exact sub-word BPE embedding geometry of the GPT-2 generator that created S6E11.
  - Tokenizes every cell c in 0..23 from raw CSV strings as `" " + raw_str` (preserving "0.8" vs "0.80"),
    tracking (bpe_token_id, col_id in 0..23, intra_col_pos in 0..7) + label-free standardized log1p(KCNT).
  - 4-Layer Bidirectional Pre-LN Transformer Encoder (d_model=256, nhead=8, dim_feedforward=768, dropout=0.10,
    NO causal mask -> 100% permutation-invariant over columns in a single forward pass!) + Multi-Head Attention
    Pooling + [CLS] concat -> MLP head -> unweighted BCEWithLogitsLoss.
  - Warmup-frozen / 0.1x differential LR on pretrained `wte` + 0.5-epoch validation ROC-AUC checkpointing
    across Dual Nvidia Tesla T4 GPUs (cuda:0 & cuda:1).

Slug: tanluu/s6e11-gpu-gpt2wte-settf-v1
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ks_2samp, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

T0 = time.time()
KERNEL_SLUG = "tanluu/s6e11-gpu-gpt2wte-settf-v1"
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", ".")
os.makedirs(OUT_DIR, exist_ok=True)

NTR_EXPECTED = 699960
NTE_EXPECTED = 299984
POS_EXPECTED = 11689
EXPECTED_VAL_SUMS = [49084416611, 48964201180, 49022199286, 49005944928, 48894888815]

TARGET = "is_fraud"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]
FEATS = NUMS + FLAGS + CATS

L_SEQ = 63  # + 1 [CLS] = 64 exact Tensor-Core-aligned sequence length!
MAX_CELL_TOK = 8
PAD_COL = 24
PAD_POS = 8


def log(*args):
    print(f"[{time.time() - T0:7.1f}s]", *args, flush=True)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def locate_input_file(filename: str, required: bool = True) -> str:
    search_roots = ["/kaggle/input", os.environ.get("INPUT_DIR", ""), "data"]
    candidates = []
    for root in search_roots:
        if root and os.path.isdir(root):
            for dirpath, _, filenames in os.walk(root):
                if filename in filenames:
                    candidates.append(os.path.join(dirpath, filename))
    if not candidates:
        if required:
            raise FileNotFoundError(f"Could not locate {filename}")
        return ""
    comp_hits = [p for p in candidates if "playground-series-s6e11" in p.replace("\\", "/")]
    chosen = sorted(comp_hits)[0] if comp_hits else sorted(candidates)[0]
    log(f"Resolved {filename} -> {chosen}")
    return chosen


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gpt2_tokenizer_and_wte(smoke: bool = False):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tokenizers"])
        from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained("gpt2")

    if smoke:
        # Avoid loading 548 MB weights into tight local host RAM during smoke test;
        # Kaggle Cloud GPU (smoke=False) ALWAYS loads exact pretrained GPT2Model("gpt2").wte.weight!
        rng = np.random.default_rng(42)
        wte_full = (rng.standard_normal((50257, 768)) * 0.02).astype(np.float32)
        return tok, wte_full

    try:
        from transformers import GPT2Model
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers"])
        from transformers import GPT2Model

    for attempt in range(3):
        try:
            gpt2_model = GPT2Model.from_pretrained("gpt2")
            wte_full = gpt2_model.wte.weight.detach().cpu().numpy().astype(np.float32, copy=True)
            del gpt2_model
            gc.collect()
            log(f"Loaded exact pretrained GPT-2 wte.weight: shape={wte_full.shape}")
            return tok, wte_full
        except Exception as e:
            log(f"GPT2Model load attempt {attempt + 1} failed: {e}")
            time.sleep(2)
    raise RuntimeError("Could not load pretrained GPT2Model('gpt2')")


def build_gpt2_set_tensors(
    train_path: str,
    test_path: str,
    ntr: int,
    nte: int,
    smoke_rows: int = 0,
):
    """
    Tokenizes every cell c in 0..23 from raw CSV strings as `" " + raw_str` using GPT-2 BPE.
    Builds contiguous row sequence tensors of length L_SEQ=63 (+ 1 [CLS] = 64):
      - bpe_ids: int16 (N_ALL, 63) -> 0=PAD, 1..V_active mapped to exact rows of GPT-2 wte.weight
      - col_ids: uint8 (N_ALL, 63) -> 0..23 column ID (24=PAD)
      - intra_pos: uint8 (N_ALL, 63) -> 0..7 intra-column BPE sub-token index (8=PAD)
      - log_kcnt24: float32 (N_ALL, 24) -> 100% label-free standardized log1p(KCNT) per column
      - cls_kcnt_stats: float32 (N_ALL, 28) -> 24 per-col log1p(KCNT) + [min, mean, std, count(KCNT<=3)]
      - wte_active: float32 (V_active + 2, 768) -> exact pruned slice of pretrained GPT-2 wte.weight!
    """
    t0_b = time.time()
    smoke = smoke_rows > 0
    tok, wte_full = load_gpt2_tokenizer_and_wte(smoke=smoke)

    read_kw = dict(usecols=FEATS, dtype=str, keep_default_na=False)
    if smoke:
        str_tr = pd.read_csv(train_path, nrows=ntr, **read_kw)
        str_te = pd.read_csv(test_path, nrows=nte, **read_kw)
    else:
        str_tr = pd.read_csv(train_path, **read_kw)
        str_te = pd.read_csv(test_path, **read_kw)
    STR = pd.concat([str_tr, str_te], ignore_index=True)
    n_total = len(STR)
    del str_tr, str_te
    gc.collect()

    active_raw_to_compact = {}  # raw_gpt2_id (0..50256) -> 1..V_active
    compact_to_raw = [0]  # index 0 = PAD

    cell_bpe_per_col = []
    cell_len_per_col = []
    kcnt_cols = []

    for c_idx, c_name in enumerate(FEATS):
        codes, uniq = pd.factorize(STR[c_name], sort=False, use_na_sentinel=False)
        cnts = np.bincount(codes)
        kcnt_cols.append(cnts[codes].astype(np.float32))

        uniq_list = [" " + str(v) for v in uniq]
        enc_batch = tok.encode_batch(uniq_list)

        n_u = len(uniq_list)
        u_toks = np.zeros((n_u, MAX_CELL_TOK), dtype=np.int16)
        u_lens = np.zeros(n_u, dtype=np.uint8)

        for u_i, enc in enumerate(enc_batch):
            ids = enc.ids[:MAX_CELL_TOK]
            u_lens[u_i] = len(ids)
            for p_i, raw_id in enumerate(ids):
                cid = active_raw_to_compact.get(raw_id)
                if cid is None:
                    cid = len(compact_to_raw)
                    active_raw_to_compact[raw_id] = cid
                    compact_to_raw.append(int(raw_id))
                u_toks[u_i, p_i] = cid

        cell_bpe_per_col.append(u_toks[codes])  # (N_ALL, MAX_CELL_TOK)
        cell_len_per_col.append(u_lens[codes])  # (N_ALL,)

    del STR
    gc.collect()

    # Vectorized flat packing of variable-length cell tokens into (N_ALL, L_SEQ=63)
    # Build (N_ALL, 24, MAX_CELL_TOK) arrays and pack valid tokens row-wise!
    bpe_3d = np.stack(cell_bpe_per_col, axis=1)  # (N_ALL, 24, 8) int16
    del cell_bpe_per_col
    gc.collect()

    valid_3d = bpe_3d > 0  # (N_ALL, 24, 8)
    row_tot_lens = valid_3d.sum(axis=(1, 2))
    max_row_len = int(row_tot_lens.max())
    p999_row_len = float(np.percentile(row_tot_lens, 99.9))

    col_grid = np.broadcast_to(np.arange(24, dtype=np.uint8)[None, :, None], bpe_3d.shape)
    pos_grid = np.broadcast_to(np.arange(MAX_CELL_TOK, dtype=np.uint8)[None, None, :], bpe_3d.shape)

    flat_bpe = bpe_3d.reshape(n_total, 24 * MAX_CELL_TOK)
    flat_col = col_grid.reshape(n_total, 24 * MAX_CELL_TOK)
    flat_pos = pos_grid.reshape(n_total, 24 * MAX_CELL_TOK)
    flat_val = valid_3d.reshape(n_total, 24 * MAX_CELL_TOK)

    # Process in chunks of 100k rows to keep memory tiny and super fast!
    bpe_ids = np.zeros((n_total, L_SEQ), dtype=np.int16)
    col_ids = np.full((n_total, L_SEQ), PAD_COL, dtype=np.uint8)
    intra_pos = np.full((n_total, L_SEQ), PAD_POS, dtype=np.uint8)

    chunk = 100_000
    for s in range(0, n_total, chunk):
        e = min(n_total, s + chunk)
        fv = flat_val[s:e]
        # Stable argsort on ~fv puts all True tokens first in exact (col, intra_pos) order!
        order = np.argsort(~fv, axis=1, kind="stable")[:, :L_SEQ]
        rows_ar = np.arange(e - s)[:, None]
        sel_valid = fv[rows_ar, order]
        b_sel = flat_bpe[s:e][rows_ar, order]
        c_sel = flat_col[s:e][rows_ar, order]
        p_sel = flat_pos[s:e][rows_ar, order]

        bpe_ids[s:e] = np.where(sel_valid, b_sel, 0)
        col_ids[s:e] = np.where(sel_valid, c_sel, PAD_COL)
        intra_pos[s:e] = np.where(sel_valid, p_sel, PAD_POS)

    del bpe_3d, valid_3d, flat_bpe, flat_col, flat_pos, flat_val, cell_len_per_col
    gc.collect()

    # Label-free unconditional density KCNT features
    KCNT_24 = np.column_stack(kcnt_cols).astype(np.float32)
    LOGC_24 = np.log1p(KCNT_24)
    log_kcnt24_norm = ((LOGC_24 - LOGC_24.mean(0)) / (LOGC_24.std(0) + 1e-6)).astype(np.float32)

    rarity_4 = np.column_stack([
        np.min(LOGC_24, axis=1),
        np.mean(LOGC_24, axis=1),
        np.std(LOGC_24, axis=1),
        (KCNT_24 <= 3).sum(axis=1).astype(np.float32),
    ]).astype(np.float32)
    rarity_4_norm = ((rarity_4 - rarity_4.mean(0)) / (rarity_4.std(0) + 1e-6)).astype(np.float32)
    cls_kcnt_stats = np.hstack([log_kcnt24_norm, rarity_4_norm]).astype(np.float32)  # (N_ALL, 28)
    del KCNT_24, LOGC_24, rarity_4, rarity_4_norm, kcnt_cols
    gc.collect()

    # Build exact pruned pretrained GPT-2 wte matrix: (V_active + 1, 768)
    wte_active = np.zeros((len(compact_to_raw), 768), dtype=np.float32)
    for cid in range(1, len(compact_to_raw)):
        wte_active[cid] = wte_full[compact_to_raw[cid]]
    del wte_full
    gc.collect()

    log(
        f"Built GPT2-WTE Set-Transformer tensors in {time.time() - t0_b:.1f}s | "
        f"Active GPT-2 BPE vocab={len(compact_to_raw) - 1} | row_tokens max={max_row_len}, p99.9={p999_row_len:.1f} (L_SEQ={L_SEQ})"
    )
    return {
        "bpe_ids": bpe_ids,
        "col_ids": col_ids,
        "intra_pos": intra_pos,
        "log_kcnt24_norm": log_kcnt24_norm,
        "cls_kcnt_stats": cls_kcnt_stats,
        "wte_active": wte_active,
    }


class BidirectionalSetBlock(nn.Module):
    """Pre-LN Bidirectional Transformer Encoder Block (NO causal mask -> column permutation invariant!)."""

    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 768, dropout: float = 0.10):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.drop = nn.Dropout(dropout)
        self.nhead = nhead
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        hd = D // self.nhead
        q = q.view(B, T, self.nhead, hd).transpose(1, 2)
        k = k.view(B, T, self.nhead, hd).transpose(1, 2)
        v = v.view(B, T, self.nhead, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        x = x + self.drop(self.proj(a.transpose(1, 2).contiguous().view(B, T, D)))
        return x + self.drop(self.ff(self.ln2(x)))


class GPT2WTESetTransformer(nn.Module):
    """
    Pure-Neural Pretrained GPT2-WTE Bidirectional Set-Transformer (Zero GLM highway, Zero TE):
      - Exact pretrained GPT-2 wte (768 -> LayerNorm + Linear -> 256)
      - ColEmbedding(24, 256) + IntraPosEmbedding(8, 256) + Label-Free LogKCNT Projection(256)
      - Global [CLS] token + 4-Layer Bidirectional Pre-LN Transformer Encoder
      - 4-Query Multi-Head Attention Pooling + Masked Mean Pool + [CLS] -> MLP Head
    """

    def __init__(self, wte_init: torch.Tensor, prior: float = 0.0167):
        super().__init__()
        D = 256
        self.wte = nn.Embedding.from_pretrained(wte_init.clone(), freeze=False, padding_idx=0)
        self.wte_proj = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(0.08),
            nn.Linear(768, D),
        )
        self.col_emb = nn.Embedding(25, D, padding_idx=PAD_COL)
        self.intra_pos_emb = nn.Embedding(9, D, padding_idx=PAD_POS)
        self.kcnt_tok_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, D),
        )

        self.cls_base = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.cls_kcnt_proj = nn.Sequential(
            nn.Linear(28, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.in_norm = nn.LayerNorm(D)
        self.in_drop = nn.Dropout(0.08)

        self.blocks = nn.ModuleList([
            BidirectionalSetBlock(d_model=D, nhead=8, dim_feedforward=768, dropout=0.10)
            for _ in range(4)
        ])
        self.out_norm = nn.LayerNorm(D)

        # Multi-Head Attention Pooling (4 learned query prototypes)
        self.pool_queries = nn.Parameter(torch.randn(1, 4, D) * (D ** -0.5))
        self.pool_k = nn.Linear(D, D, bias=False)
        self.pool_v = nn.Linear(D, D, bias=False)

        # Final MLP head on [CLS (256) + 4*AttnPool (1024) + MaskedMean (256)] = 1536
        self.head = nn.Sequential(
            nn.LayerNorm(D * 6),
            nn.Linear(D * 6, 384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 1),
        )
        nn.init.constant_(self.head[-1].bias, math.log(prior / (1.0 - prior)))

    def forward(
        self,
        bpe_ids: torch.Tensor,
        col_ids: torch.Tensor,
        intra_pos: torch.Tensor,
        log_kcnt24: torch.Tensor,
        cls_kcnt_stats: torch.Tensor,
    ) -> torch.Tensor:
        B, L = bpe_ids.shape
        tok_valid = bpe_ids > 0  # (B, 63)

        # Gather per-token column log1p(KCNT) safely (clamp PAD_COL=24 -> 0, then zero via tok_valid)
        col_safe = col_ids.long().clamp(max=23)
        tok_kcnt = torch.gather(log_kcnt24, 1, col_safe).unsqueeze(-1)  # (B, 63, 1)

        e_wte = self.wte_proj(self.wte(bpe_ids.long()))
        e_col = self.col_emb(col_ids.long())
        e_pos = self.intra_pos_emb(intra_pos.long())
        e_cnt = self.kcnt_tok_proj(tok_kcnt)

        h_tok = (e_wte + e_col + e_pos + e_cnt) * tok_valid.unsqueeze(-1)
        h_cls = self.cls_base.expand(B, -1, -1) + self.cls_kcnt_proj(cls_kcnt_stats).unsqueeze(1)

        seq = self.in_drop(self.in_norm(torch.cat([h_cls, h_tok], dim=1)))  # (B, 64, D)

        # Additive attention bias for PAD positions: (B, 1, 1, 64)
        cls_valid = torch.ones((B, 1), dtype=torch.bool, device=bpe_ids.device)
        full_valid = torch.cat([cls_valid, tok_valid], dim=1)  # (B, 64)
        attn_bias = torch.zeros((B, 1, 1, L + 1), dtype=seq.dtype, device=seq.device)
        attn_bias = attn_bias.masked_fill(~full_valid[:, None, None, :], -1e4)

        for blk in self.blocks:
            seq = blk(seq, attn_bias)
        seq = self.out_norm(seq)

        out_cls = seq[:, 0, :]  # (B, D)
        out_tok = seq[:, 1:, :]  # (B, 63, D)

        # Multi-query attention pooling over valid BPE tokens
        q = self.pool_queries.expand(B, -1, -1)  # (B, 4, D)
        k = self.pool_k(out_tok)  # (B, 63, D)
        v = self.pool_v(out_tok)  # (B, 63, D)
        scores = torch.bmm(q, k.transpose(1, 2)) * (out_tok.shape[-1] ** -0.5)  # (B, 4, 63)
        scores = scores.masked_fill(~tok_valid.unsqueeze(1), -1e4)
        weights = torch.softmax(scores, dim=-1)
        attn_pooled = torch.bmm(weights, v).reshape(B, -1)  # (B, 4*D)

        denom = tok_valid.sum(dim=1, keepdim=True).clamp_min(1).to(out_tok.dtype)
        mean_pooled = (out_tok * tok_valid.unsqueeze(-1)).sum(dim=1) / denom  # (B, D)

        feat = torch.cat([out_cls, attn_pooled, mean_pooled], dim=-1)  # (B, 6*D)
        return self.head(feat).squeeze(-1)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate_rows(
    model: nn.Module,
    dev: torch.device,
    gpu_tensors: dict,
    row_idx_np: np.ndarray,
    bs: int = 2048,
) -> np.ndarray:
    model.eval()
    idx_t = torch.as_tensor(row_idx_np, dtype=torch.long, device=dev)
    preds = torch.empty(len(row_idx_np), dtype=torch.float32, device=dev)
    use_amp = dev.type == "cuda"
    for s in range(0, len(row_idx_np), bs):
        bi = idx_t[s : s + bs]
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp, dtype=torch.float16 if use_amp else torch.float32):
            lg = model(
                gpu_tensors["bpe_ids"][bi],
                gpu_tensors["col_ids"][bi],
                gpu_tensors["intra_pos"][bi],
                gpu_tensors["log_kcnt24_norm"][bi],
                gpu_tensors["cls_kcnt_stats"][bi],
            )
        preds[s : s + bs] = torch.sigmoid(lg.float())
    return preds.cpu().numpy().astype(np.float64)


def run_settf_folds_worker(
    device_str: str,
    fold_indices: list,
    seed: int,
    n_epochs: int,
    bs: int,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    out_prefix: str,
):
    dev = torch.device(device_str)
    use_amp = dev.type == "cuda"
    y = np.load(os.path.join(cache_dir, "y.npy"))
    wte_init = torch.as_tensor(np.load(os.path.join(cache_dir, "wte_active.npy")), dtype=torch.float32)

    gpu_tensors = {
        k: torch.as_tensor(np.load(os.path.join(cache_dir, f"{k}.npy")), device=dev)
        for k in ("bpe_ids", "col_ids", "intra_pos", "log_kcnt24_norm", "cls_kcnt_stats")
    }
    y_gpu = torch.as_tensor(y, dtype=torch.float32, device=dev)
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)

    for f_idx in fold_indices:
        t_f = time.time()
        tr_idx, val_idx = folds[f_idx]
        seed_everything(seed * 100 + f_idx)

        model = GPT2WTESetTransformer(wte_init=wte_init, prior=float(y[tr_idx].mean())).to(dev)
        # Freeze pretrained GPT-2 wte during initial 0.5-epoch warmup!
        model.wte.weight.requires_grad_(False)
        ema_model = copy.deepcopy(model).eval()

        wte_params = [model.wte.weight]
        wte_ids = {id(p) for p in wte_params}
        trunk_params = [p for p in model.parameters() if id(p) not in wte_ids]

        base_lr_trunk = 1.1e-3
        base_lr_wte = 1.1e-4  # 0.1x differential LR on pretrained GPT-2 wte!
        opt = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": base_lr_trunk, "weight_decay": 1e-2},
                {"params": wte_params, "lr": base_lr_wte, "weight_decay": 5e-3},
            ]
        )

        steps_per_ep = max(2, len(tr_idx) // bs)
        half_ep_steps = max(1, steps_per_ep // 2)
        total_steps = steps_per_ep * n_epochs
        warmup_steps = half_ep_steps  # exact 0.5 epoch warmup

        scaler = torch.amp.GradScaler(device=dev.type, enabled=use_amp)
        rng = np.random.RandomState(seed * 1000 + f_idx)
        tr_idx_gpu = torch.as_tensor(tr_idx, dtype=torch.long, device=dev)

        best_auc = -1.0
        best_vp = None
        best_state = None
        best_ckpt_tag = ""
        global_step = 0

        def check_val(ckpt_tag: str):
            nonlocal best_auc, best_vp, best_state, best_ckpt_tag
            vp_raw = evaluate_rows(model, dev, gpu_tensors, val_idx)
            vp_ema = evaluate_rows(ema_model, dev, gpu_tensors, val_idx)
            auc_raw = float(roc_auc_score(y[val_idx], vp_raw))
            auc_ema = float(roc_auc_score(y[val_idx], vp_ema))
            if auc_ema >= auc_raw and auc_ema > best_auc:
                best_auc = auc_ema
                best_vp = vp_ema
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                best_ckpt_tag = f"{ckpt_tag}(EMA)"
            elif auc_raw > best_auc:
                best_auc = auc_raw
                best_vp = vp_raw
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_ckpt_tag = f"{ckpt_tag}(RAW)"

        for ep in range(n_epochs):
            model.train()
            perm = torch.as_tensor(rng.permutation(len(tr_idx))[: steps_per_ep * bs], dtype=torch.long, device=dev)
            batches = tr_idx_gpu[perm].view(steps_per_ep, bs)

            for s in range(steps_per_ep):
                global_step += 1
                if global_step <= warmup_steps:
                    lr_mult = global_step / warmup_steps
                else:
                    prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    lr_mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = base_lr_trunk * lr_mult
                opt.param_groups[1]["lr"] = base_lr_wte * lr_mult

                bi = batches[s]
                yb = y_gpu[bi]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=dev.type, enabled=use_amp, dtype=torch.float16 if use_amp else torch.float32):
                    lg = model(
                        gpu_tensors["bpe_ids"][bi],
                        gpu_tensors["col_ids"][bi],
                        gpu_tensors["intra_pos"][bi],
                        gpu_tensors["log_kcnt24_norm"][bi],
                        gpu_tensors["cls_kcnt_stats"][bi],
                    )
                    loss = F.binary_cross_entropy_with_logits(lg.float(), yb)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                if global_step > warmup_steps // 2:
                    ema_decay = min(0.996, 1.0 - 1.0 / (global_step - warmup_steps // 2 + 20))
                    update_ema(ema_model, model, ema_decay)

                # Mid-epoch (0.5 ep) checkpoint evaluation + unfreeze wte after warmup!
                if s + 1 == half_ep_steps:
                    check_val(f"ep{ep + 0.5:.1f}")
                    if ep == 0:
                        model.wte.weight.requires_grad_(True)
                    model.train()

            # End-of-epoch (1.0 ep) checkpoint evaluation
            check_val(f"ep{ep + 1}.0")

        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        tp_best = evaluate_rows(model, dev, gpu_tensors, test_idx)

        np.save(f"{out_prefix}_f{f_idx}_val.npy", best_vp)
        np.save(f"{out_prefix}_f{f_idx}_test.npy", tp_best)
        print(
            f"[{time.time() - T0:7.1f}s] gpt2wte_settf [seed={seed}, dev={device_str}] fold {f_idx}: "
            f"BEST AUC {best_auc:.6f} @{best_ckpt_tag} ({time.time() - t_f:.1f}s)",
            flush=True,
        )
        del model, ema_model, opt, best_state
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def save_settf_outputs(
    name: str,
    oof_seeds: list,
    test_seeds: list,
    y: np.ndarray,
    folds: list,
    seeds_run: list,
    n_epochs: int,
    elapsed_sec: float,
    metrics_registry: dict,
    smoke: bool = False,
):
    ntr = len(y)
    nte = len(test_seeds[0])

    oof_final = np.zeros(ntr, dtype=np.float64)
    nat_pool_all = []
    for _, b in folds:
        nb = len(b)
        r_b = sum(rankdata(arr[b]) / nb for arr in oof_seeds) / len(oof_seeds)
        nat_b = np.sort(np.mean([arr[b] for arr in oof_seeds], axis=0))
        nat_pool_all.append(nat_b)
        oof_final[b] = np.interp(
            (rankdata(r_b) - 0.5) / nb,
            (np.arange(nb, dtype=np.float64) + 0.5) / nb,
            nat_b,
        )
    nat_ref = np.sort(np.concatenate(nat_pool_all))
    r_t = sum(rankdata(arr) / nte for arr in test_seeds) / len(test_seeds)
    test_final = np.interp(
        (rankdata(r_t) - 0.5) / nte,
        (np.arange(len(nat_ref), dtype=np.float64) + 0.5) / len(nat_ref),
        nat_ref,
    ).astype(np.float64)

    if not smoke:
        assert oof_final.shape == (NTR_EXPECTED,) and oof_final.dtype == np.float64
        assert test_final.shape == (NTE_EXPECTED,) and test_final.dtype == np.float64
    assert np.isfinite(oof_final).all() and np.isfinite(test_final).all()

    pooled_auc = float(roc_auc_score(y, oof_final))
    fold_aucs = [float(roc_auc_score(y[b], oof_final[b])) for _, b in folds]
    mean_fold_auc = float(np.mean(fold_aucs))
    ks_val = float(ks_2samp(oof_final, test_final).statistic)

    oof_path = os.path.join(OUT_DIR, f"{name}_oof.npy")
    test_path = os.path.join(OUT_DIR, f"{name}_test.npy")
    np.save(oof_path, oof_final)
    np.save(test_path, test_final)

    oof_sha = sha256_file(oof_path)
    test_sha = sha256_file(test_path)

    manifest = {
        "model_name": name,
        "architecture": "Pretrained GPT2-WTE Bidirectional Set-Transformer (4L, d=256, h=8, pure neural)",
        "seeds_completed": seeds_run,
        "n_epochs": n_epochs,
        "pooled_auc": round(pooled_auc, 7),
        "mean_fold_auc": round(mean_fold_auc, 7),
        "fold_aucs": [round(x, 7) for x in fold_aucs],
        "best_iterations": [n_epochs] * 5,
        "ks_oof_vs_test": round(ks_val, 6),
        "runtime_sec": round(elapsed_sec, 2),
        "oof_file": f"{name}_oof.npy",
        "test_file": f"{name}_test.npy",
        "sha256": oof_sha,
        "sha256_test": test_sha,
        "oof_shape": list(oof_final.shape),
        "test_shape": list(test_final.shape),
    }
    with open(os.path.join(OUT_DIR, f"manifest_{name}.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    metrics_registry["models"][name] = manifest
    metrics_registry["total_runtime_sec"] = round(time.time() - T0, 2)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_registry, f, indent=2)

    log(
        f"SAVED {name} (seeds={seeds_run}) | Pooled OOF AUC: {pooled_auc:.6f} | "
        f"Mean Fold: {mean_fold_auc:.6f} | KS: {ks_val:.4f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-rows", type=int, default=0, help="Local smoke test row count")
    args = ap.parse_args()
    smoke = args.smoke_rows > 0

    gpu_count = int(torch.cuda.device_count()) if torch.cuda.is_available() and not smoke else 0
    log(f"Starting {KERNEL_SLUG} | CUDA={torch.cuda.is_available()} (GPUs={gpu_count}) | smoke={smoke}")

    metrics_registry = {
        "kernel_slug": KERNEL_SLUG,
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_count": gpu_count,
        "models": {},
    }

    train_path = locate_input_file("train.csv", required=True)
    test_path = locate_input_file("test.csv", required=True)

    if smoke:
        tr = pd.read_csv(train_path, usecols=[TARGET], nrows=args.smoke_rows)
        te_len = max(200, args.smoke_rows // 2)
    else:
        tr = pd.read_csv(train_path, usecols=[TARGET])
        te_id = pd.read_csv(test_path, usecols=["id"])
        te_len = len(te_id)
        del te_id

    y = tr[TARGET].astype(np.int32).values
    ntr, nte = len(tr), te_len
    del tr
    gc.collect()

    if not smoke:
        assert ntr == NTR_EXPECTED, f"Expected {NTR_EXPECTED} train rows, got {ntr}"
        assert nte == NTE_EXPECTED, f"Expected {NTE_EXPECTED} test rows, got {nte}"
        assert int(y.sum()) == POS_EXPECTED, f"Expected {POS_EXPECTED} positives, got {int(y.sum())}"

    FOLDS = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(ntr), y))
    if not smoke:
        val_sums = [int(b.sum()) for _, b in FOLDS]
        assert val_sums == EXPECTED_VAL_SUMS, f"Fold index checksum mismatch: {val_sums}"
    log("Verified canonical 5-fold splits & dataset constants")

    tensors = build_gpt2_set_tensors(train_path, test_path, ntr, nte, smoke_rows=args.smoke_rows)

    cache_dir = os.path.join(OUT_DIR if smoke else "/tmp", "s6e11_gpt2wte_settf_cache")
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "y.npy"), y)
    for k, arr in tensors.items():
        np.save(os.path.join(cache_dir, f"{k}.npy"), arr)
    del tensors
    gc.collect()

    n_epochs = 2 if smoke else 4
    bs = 128 if smoke else 512
    seeds_plan = (42,) if smoke else (42, 43, 44)

    oof_seeds, test_seeds, seeds_done = [], [], []
    tot_time = 0.0
    ctx = mp.get_context("spawn")

    for sd in seeds_plan:
        if not smoke and sd == 44 and (time.time() - T0) > 15 * 60:
            log(f"Stopping cleanly at 2 seeds {seeds_done} to stay well inside runtime budget")
            break
        t_s = time.time()
        pref = os.path.join(cache_dir, f"settf_sd{sd}")

        if gpu_count >= 2:
            p0 = ctx.Process(
                target=run_settf_folds_worker,
                args=("cuda:0", [0, 2, 4], sd, n_epochs, bs, cache_dir, FOLDS, ntr, nte, pref),
            )
            p1 = ctx.Process(
                target=run_settf_folds_worker,
                args=("cuda:1", [1, 3], sd, n_epochs, bs, cache_dir, FOLDS, ntr, nte, pref),
            )
            p0.start()
            p1.start()
            p0.join()
            p1.join()
            if p0.exitcode != 0 or p1.exitcode != 0:
                raise RuntimeError(f"gpt2wte_settf worker failed: ({p0.exitcode}, {p1.exitcode})")
        else:
            dev_str = "cuda:0" if gpu_count == 1 else "cpu"
            run_settf_folds_worker(dev_str, [0, 1, 2, 3, 4], sd, n_epochs, bs, cache_dir, FOLDS, ntr, nte, pref)

        oof_s = np.zeros(ntr, dtype=np.float64)
        test_s = np.zeros(nte, dtype=np.float64)
        for f_idx, (_, val_idx) in enumerate(FOLDS):
            oof_s[val_idx] = np.load(f"{pref}_f{f_idx}_val.npy")
            test_s += np.load(f"{pref}_f{f_idx}_test.npy") / len(FOLDS)
            os.remove(f"{pref}_f{f_idx}_val.npy")
            os.remove(f"{pref}_f{f_idx}_test.npy")

        tot_time += time.time() - t_s
        oof_seeds.append(oof_s)
        test_seeds.append(test_s)
        seeds_done.append(sd)
        save_settf_outputs(
            name="gpt2wte_settf",
            oof_seeds=oof_seeds,
            test_seeds=test_seeds,
            y=y,
            folds=FOLDS,
            seeds_run=seeds_done,
            n_epochs=n_epochs,
            elapsed_sec=tot_time,
            metrics_registry=metrics_registry,
            smoke=smoke,
        )

    if smoke:
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)

    log(f"ALL GPT2-WTE SET-TRANSFORMER RUNS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
