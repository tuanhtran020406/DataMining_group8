"""
Sovereign Beyond-SOTA Local Feature Innovation, GLM & GLM-Boost Pipeline
for Kaggle Playground Series S6E11 (Predicting Credit Card Fraud).

Strict Engineering & Anti-Leakage Guarantees:
- Canonical `fold_5` verified row-for-row against `folds.parquet` & `SKF(5, shuffle=True, seed=42)`.
- Strict `< 850 MB` peak RAM ceiling enforced via ZERO-MMAP per-column `int32` key files +
  chunked `.f32` binary streaming (`ChunkedNewtonCholeskyGLM`, `FastBinSequence`, `FastBinDataIter`),
  avoiding Windows `MapViewOfFile` WorkingSet bloat completely (`peak RSS ~ 350-620 MB`).
- Raw CSV `dtype=str` (`keep_default_na=False`) parsing on `FLOATS` + local GPT-2 BPE
  tokenization on `" " + v` (`t1_, t2_, tl_, tn_`) + string byte-length (`slen_`) &
  trailing-zero format keys (`tzfmt_`) + `np.floor` digit slices + `64-state flag_pattern`.
- Unsupervised `KCNT` across all `999,944` (`train + test`) rows + Row-Level Generative
  Density / Tail-Rarity Features (`row_sum/min/std_log_kcnt`, `row_rare_le2/5/20`) +
  Domain Physical Anomaly Indicators (`channel_x_device`, `auth_x_cvv`,
  `foreign_x_ip_mismatch`, `amount_to_balance_ratio`).
- Strictly fold-inside Deviance (`G-test`, `G - 1.5 * df > 0`) 2-way interaction discovery
  using ONLY outer-train indices `a` (both quantile edges and target `y[a]`).
- Vectorized subtraction-based 4-seed Encoder Seed Bagging (`seeds 0, 1, 2, 3`) +
  3-Stage Empirical Bayes Cross-Field Token Pooling (`POOL1`, `POOL2`, `MARKOV`).
- Strict 5-fold CV ablation gate (`>= 4/5` folds up vs `glm_cnt`) + `1.25x` 700k full-data
  refit protocol (`0.5 * rank(foldavg) + 0.5 * rank(refit_700k)`).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import psutil
import scipy.linalg as sla
import xgboost as xgb
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tokenizers import Tokenizer

warnings.filterwarnings("ignore")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import validation_suite as vs

# ============================================================================
# Constants & Workspace Paths
# ============================================================================
NTR: int = vs.NTR  # 699,960
NTE: int = vs.NTE  # 299,984
NTOT: int = NTR + NTE  # 999,944
N_FOLDS: int = 5
N_JOBS: int = 4
MAX_PEAK_RSS_MB: float = 850.0
BAG_SEEDS: tuple[int, ...] = (0, 1, 2, 3)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
TRAIN_PARQUET = DATA_DIR / "train.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"
FOLDS_PARQUET = DATA_DIR / "folds.parquet"
OUT_DIR = ROOT_DIR / "oof" / "sovereign_local"

DEFAULT_CACHE_DIR = Path(
    os.environ.get(
        "SOV_CACHE_DIR",
        ROOT_DIR / ".cache" / "sov_cache",
    )
)

REF_MLP_OOF = ROOT_DIR / "oof" / "external_audited" / "megayak_realmlp_member" / "mlp_oof.npy"
REF_MLP_TEST = ROOT_DIR / "oof" / "external_audited" / "megayak_realmlp_member" / "mlp_test.npy"

CATS: list[str] = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS: list[str] = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS: list[str] = [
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
INTS: list[str] = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]
FLOATS: list[str] = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
FEATS: list[str] = NUMS + FLAGS + CATS
POOL2: list[str] = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1: list[str] = ["velocity_score", "merchant_risk_score"]

MEGAYAK_JOINTS: list[tuple[str, tuple[str, str]]] = [
    ("j_category_risk", ("merchant_category", "merchant_risk_score")),
    ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
    ("j_category_amount", ("merchant_category", "q:amount_usd")),
    ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
    ("j_category_age", ("merchant_category", "customer_age")),
    ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
    ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
    ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
]


# ============================================================================
# Memory Guard & Zero-Mmap Disk Block Helpers
# ============================================================================
class MemoryTracker:
    def __init__(self, limit_mb: float = MAX_PEAK_RSS_MB) -> None:
        self.proc = psutil.Process(os.getpid())
        self.limit_mb = float(limit_mb)
        self.peak_rss_mb: float = self.current_rss_mb()

    def current_rss_mb(self) -> float:
        return float(self.proc.memory_info().rss) / 1e6

    def avail_sys_mb(self) -> float:
        return float(psutil.virtual_memory().available) / 1e6

    def check(self, tag: str = "", strict: bool = True) -> float:
        gc.collect()
        rss = self.current_rss_mb()
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss
        if strict and rss > self.limit_mb:
            raise MemoryError(
                f"[{tag}] Process RSS {rss:.1f} MB exceeded strict sovereign ceiling {self.limit_mb:.1f} MB!"
            )
        return rss


MEM = MemoryTracker(MAX_PEAK_RSS_MB)
T0_GLOBAL = time.time()


def log(msg: str) -> None:
    rss = MEM.check(msg, strict=False)
    avail = MEM.avail_sys_mb()
    print(
        f"[{time.time() - T0_GLOBAL:7.1f}s | RSS {rss:5.1f}MB (peak {MEM.peak_rss_mb:5.1f}MB) | Avail {avail:5.0f}MB] {msg}",
        flush=True,
    )


def load_gpt2_tokenizer() -> Tokenizer:
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        return Tokenizer.from_pretrained("gpt2")
    except Exception:
        os.environ.pop("HF_HUB_OFFLINE", None)
        return Tokenizer.from_pretrained("gpt2")


class DiskBlockRef:
    """
    Lightweight descriptor pointing to a raw row-major `float32` binary file on disk.
    Allows horizontal splicing of multiple large matrices in `100,000`-row chunks
    with ZERO `mmap` WorkingSet footprint (`< 40 MB` active heap!).
    """

    def __init__(self, path: Path, nrows: int, ncols: int) -> None:
        self.path = path
        self.nrows = int(nrows)
        self.ncols = int(ncols)

    @classmethod
    def from_array(cls, path: Path, arr: np.ndarray) -> DiskBlockRef:
        a32 = np.ascontiguousarray(arr, dtype=np.float32)
        with path.open("wb") as f:
            a32.tofile(f)
        return cls(path, a32.shape[0], a32.shape[1])


BlockLike = np.ndarray | DiskBlockRef


def _block_shape(blk: BlockLike) -> tuple[int, int]:
    if isinstance(blk, DiskBlockRef):
        return blk.nrows, blk.ncols
    return blk.shape[0], blk.shape[1]


def write_blocks_to_binary(
    path: Path,
    blocks: list[BlockLike],
    chunk_rows: int = 100_000,
) -> tuple[int, int]:
    """
    Streams horizontal `np.ndarray` and/or `DiskBlockRef` blocks row-chunk by row-chunk
    into a contiguous row-major `float32` binary file (`< 100 MB` RAM!).
    """
    n_rows = _block_shape(blocks[0])[0]
    n_cols = sum(_block_shape(b)[1] for b in blocks)
    fps: list[Any] = [
        b.path.open("rb", buffering=1 << 20) if isinstance(b, DiskBlockRef) and b.ncols > 0 else None
        for b in blocks
    ]
    try:
        with path.open("wb", buffering=1 << 20) as out_f:
            if n_rows == 0 or n_cols == 0:
                return n_rows, n_cols
            buf = np.empty((min(chunk_rows, n_rows), n_cols), dtype=np.float32)
            for s in range(0, n_rows, chunk_rows):
                e = min(s + chunk_rows, n_rows)
                m = e - s
                view = buf[:m]
                c_ptr = 0
                for blk, fp in zip(blocks, fps):
                    w = _block_shape(blk)[1]
                    if w == 0:
                        continue
                    if isinstance(blk, DiskBlockRef):
                        assert fp is not None
                        raw = fp.read(m * w * 4)
                        view[:, c_ptr : c_ptr + w] = np.frombuffer(raw, dtype=np.float32).reshape(m, w)
                    else:
                        view[:, c_ptr : c_ptr + w] = blk[s:e]
                    c_ptr += w
                view.tofile(out_f)
    finally:
        for fp in fps:
            if fp is not None:
                fp.close()
    return n_rows, n_cols


def iter_blocks_chunks(
    blocks: list[BlockLike],
    chunk_rows: int = 100_000,
):
    """Yields `(s, e, X_chunk_f32)` across `blocks` without allocating the full matrix."""
    n_rows = _block_shape(blocks[0])[0]
    n_cols = sum(_block_shape(b)[1] for b in blocks)
    if n_rows == 0:
        return
    fps: list[Any] = [
        b.path.open("rb", buffering=1 << 20) if isinstance(b, DiskBlockRef) and b.ncols > 0 else None
        for b in blocks
    ]
    try:
        buf = np.empty((min(chunk_rows, n_rows), n_cols), dtype=np.float32)
        for s in range(0, n_rows, chunk_rows):
            e = min(s + chunk_rows, n_rows)
            m = e - s
            view = buf[:m]
            c_ptr = 0
            for blk, fp in zip(blocks, fps):
                w = _block_shape(blk)[1]
                if w == 0:
                    continue
                if isinstance(blk, DiskBlockRef):
                    assert fp is not None
                    raw = fp.read(m * w * 4)
                    view[:, c_ptr : c_ptr + w] = np.frombuffer(raw, dtype=np.float32).reshape(m, w)
                else:
                    view[:, c_ptr : c_ptr + w] = blk[s:e]
                c_ptr += w
            yield s, e, view
    finally:
        for fp in fps:
            if fp is not None:
                fp.close()


# ============================================================================
# Core Math, Encoding & Deviance Screening Primitives (Unit-Testable)
# ============================================================================
def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    c = np.clip(p, eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def extract_float_digit_keys(x: np.ndarray) -> dict[str, np.ndarray]:
    """Exact truncation invariant: uses np.floor for int/ten/dec, never np.round!"""
    xf = np.asarray(x, dtype=np.float64)
    cents = (np.round(xf * 100.0) % 100).astype(np.int64)
    int_v = np.floor(xf).astype(np.int64)
    ten_v = np.floor(xf / 10.0).astype(np.int64)
    dec_v = np.floor(xf * 10.0 + 1e-6).astype(np.int64)

    abs_i = np.abs(int_v)
    s_series = pd.Series(abs_i).astype(str)
    ilen = s_series.str.len().to_numpy(dtype=np.int64)
    lead1 = s_series.str[0].astype(int).to_numpy(dtype=np.int64)
    lead2 = s_series.str[:2].astype(int).to_numpy(dtype=np.int64)
    l1 = ilen * 10 + lead1
    l2 = ilen * 100 + lead2

    return {
        "cents": cents,
        "int": int_v,
        "ten": ten_v,
        "dec": dec_v,
        "l1": l1,
        "l2": l2,
    }


def extract_bpe_and_format_from_strings(
    s_series: pd.Series,
    gpt2: Tokenizer,
) -> dict[str, Any]:
    """
    Extracts GPT-2 BPE sub-tokens on `" " + v` AND string byte-length + trailing-zero
    format keys by tokenizing unique string literals once (< 40 MB RAM).
    """
    u_idx, uniques = pd.factorize(s_series, sort=False)
    u_idx = u_idx.astype(np.int32, copy=False)
    u_list = uniques.tolist()

    tok_lists = [gpt2.encode(" " + v).tokens for v in u_list]

    t1_u = np.array([t[0] for t in tok_lists], dtype=object)
    t2_u = np.array([t[1] if len(t) > 1 else "" for t in tok_lists], dtype=object)
    tl_u = np.array([t[-1] for t in tok_lists], dtype=object)
    tn_u = np.array([len(t) for t in tok_lists], dtype=np.int32)
    slen_u = np.array([len(v.encode("utf-8")) for v in u_list], dtype=np.int32)

    dec_u_list: list[str] = []
    dec1_u_list: list[str] = []
    lit_u_list: list[str] = []
    tzfmt_u_list: list[str] = []

    for v, t in zip(u_list, tok_lists):
        if "." in v:
            ip_part, dec_part = v.split(".", 1)
        else:
            ip_part, dec_part = v, ""
        dec_u_list.append(dec_part)
        dec1_u_list.append(dec_part[0] if len(dec_part) > 0 else "")
        lit_tok = t[t.index(".") - 1] if "." in t else t[-1]
        lit_u_list.append(lit_tok)
        ends0 = 1 if (len(dec_part) > 0 and dec_part.endswith("0")) else 0
        ends00 = 1 if dec_part == "00" else 0
        tzfmt_u_list.append(f"{len(dec_part)}_{ends0}_{ends00}_{len(ip_part)}")

    def code_from_u(arr_u: np.ndarray | list[Any]) -> tuple[np.ndarray, int]:
        u_codes, u_cats = pd.factorize(pd.Series(arr_u), sort=False)
        col_codes = u_codes.astype(np.int32)[u_idx]
        return col_codes, int(len(u_cats))

    return {
        "u_idx": u_idx,
        "dec_u": np.array(dec_u_list, dtype=object),
        "dec1_u": np.array(dec1_u_list, dtype=object),
        "lit_u": np.array(lit_u_list, dtype=object),
        "codes": {
            "t1": code_from_u(t1_u),
            "t2": code_from_u(t2_u),
            "tl": code_from_u(tl_u),
            "tn": code_from_u(tn_u),
            "slen": code_from_u(slen_u),
            "tzfmt": code_from_u(tzfmt_u_list),
        },
    }


def compute_row_rarity_and_domain_features(
    kcnt_v24: np.ndarray,
    amount_usd: np.ndarray,
    account_balance_usd: np.ndarray,
    is_foreign: np.ndarray,
    ip_mismatch: np.ndarray,
    flags_mat: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    log_kc = np.log1p(kcnt_v24.astype(np.float32))
    row_sum_log = log_kc.sum(axis=1, dtype=np.float32)
    row_min_log = log_kc.min(axis=1)
    row_std_log = log_kc.std(axis=1, dtype=np.float32)
    del log_kc

    row_rare_le2 = (kcnt_v24 <= 2).sum(axis=1).astype(np.float32)
    row_rare_le5 = (kcnt_v24 <= 5).sum(axis=1).astype(np.float32)
    row_rare_le20 = (kcnt_v24 <= 20).sum(axis=1).astype(np.float32)

    amt_bal_ratio = (
        np.log1p(np.maximum(amount_usd.astype(np.float64), 0.0))
        - np.log1p(np.maximum(account_balance_usd.astype(np.float64), 0.0))
    ).astype(np.float32)

    foreign_x_ip = (is_foreign.astype(np.float32) * ip_mismatch.astype(np.float32)).astype(np.float32)
    flag_sum = flags_mat.astype(np.float32).sum(axis=1)

    mat = np.column_stack(
        [
            row_sum_log,
            row_min_log,
            row_std_log,
            row_rare_le2,
            row_rare_le5,
            row_rare_le20,
            amt_bal_ratio,
            foreign_x_ip,
            flag_sum,
        ]
    ).astype(np.float32)

    names = [
        "row_sum_log_kcnt",
        "row_min_log_kcnt",
        "row_std_log_kcnt",
        "row_rare_le2",
        "row_rare_le5",
        "row_rare_le20",
        "amount_to_balance_ratio",
        "foreign_x_ip_mismatch",
        "flag_sum",
    ]
    return mat, names


def _encode_single_key_column(
    col_full: np.ndarray,
    n_c: int,
    a: np.ndarray,
    b: np.ndarray,
    ya: np.ndarray,
    sum_ya: float,
    prior_outer: float,
    ntr: int,
    smooth: float,
    inner_splits: list[list[tuple[np.ndarray, np.ndarray]]],
    inv_n_seeds: np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_a = len(a)
    ka = col_full[a]
    kb = col_full[b] if len(b) else np.empty(0, dtype=np.int32)
    kt = col_full[ntr:]

    s_full = np.bincount(ka, weights=ya, minlength=n_c)
    n_full = np.bincount(ka, minlength=n_c).astype(np.float64)

    rates_outer = ((s_full + prior_outer * smooth) / (n_full + smooth)).astype(np.float32)
    eb_j = rates_outer[kb] if len(b) else np.empty(0, dtype=np.float32)
    et_j = rates_outer[kt]

    acc = np.zeros(n_a, dtype=np.float32)
    tmp = np.empty(n_a, dtype=np.float32)
    for sp in inner_splits:
        for _, o_idx in sp:
            ko = ka[o_idx]
            yo = ya[o_idx]
            prior_in = (sum_ya - float(yo.sum())) / (n_a - len(o_idx))
            s_o = np.bincount(ko, weights=yo, minlength=n_c)
            n_o = np.bincount(ko, minlength=n_c)
            tmp[o_idx] = (((s_full[ko] - s_o[ko]) + prior_in * smooth) / ((n_full[ko] - n_o[ko]) + smooth)).astype(
                np.float32
            )
        acc += tmp * inv_n_seeds
    return acc, eb_j, et_j


def te_fold_bagged(
    a: np.ndarray,
    b: np.ndarray,
    KMAT: np.ndarray | Path,
    y: np.ndarray,
    NCAT: np.ndarray,
    ntr: int = NTR,
    smooth: float = 20.0,
    inner: int = 5,
    seeds: tuple[int, ...] = BAG_SEEDS,
    col_indices: list[int] | np.ndarray | None = None,
    ntot: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Accepts either an in-memory 2D `KMAT` (`np.ndarray`, for unit tests / small JMAT)
    OR a `Path` directory containing per-column `k_000.npy` files (zero-mmap < 4 MB per key!).
    """
    ya = y[a].astype(np.float64)
    n_a = len(a)
    sum_ya = float(ya.sum())
    prior_outer = sum_ya / n_a

    is_dir = isinstance(KMAT, Path)
    total_cols = len(NCAT) if is_dir else KMAT.shape[1]
    cols = np.arange(total_cols, dtype=np.int32) if col_indices is None else np.asarray(col_indices, dtype=np.int32)
    m_cols = len(cols)
    total_rows = (ntot or NTOT) if is_dir else KMAT.shape[0]

    Ea = np.zeros((n_a, m_cols), dtype=np.float32)
    Eb = np.zeros((len(b), m_cols), dtype=np.float32)
    Et = np.zeros((total_rows - ntr, m_cols), dtype=np.float32)

    inner_splits = [
        list(StratifiedKFold(inner, shuffle=True, random_state=int(s)).split(np.zeros(n_a, dtype=np.int8), y[a]))
        for s in seeds
    ]
    inv_n_seeds = np.float32(1.0 / len(seeds))

    for j_out, c_idx in enumerate(cols):
        if is_dir:
            assert isinstance(KMAT, Path)
            col_full = np.load(KMAT / f"k_{int(c_idx):03d}.npy")
        else:
            assert isinstance(KMAT, np.ndarray)
            col_full = np.asarray(KMAT[:, c_idx], dtype=np.int32)

        ea_j, eb_j, et_j = _encode_single_key_column(
            col_full, int(NCAT[c_idx]), a, b, ya, sum_ya, prior_outer, ntr, smooth, inner_splits, inv_n_seeds
        )
        Ea[:, j_out] = ea_j
        if len(b):
            Eb[:, j_out] = eb_j
        Et[:, j_out] = et_j
        if is_dir:
            del col_full

    return Ea, Eb, Et


def gen_encode_pair(
    i_rows: np.ndarray,
    o_rows: np.ndarray,
    y: np.ndarray,
    GROUPS: list[np.ndarray],
    MARKOV: list[np.ndarray],
    m0: float = 50.0,
    m1: float = 2000.0,
    m2: float = 200.0,
) -> np.ndarray:
    yi = y[i_rows].astype(np.float64)
    prior = float(yi.mean())
    cols: list[np.ndarray] = []
    field0: list[np.ndarray] = []

    for g_idx, C in enumerate(GROUPS):
        ncat = int(C.max()) + 1
        s = [np.bincount(C[i_rows, j], weights=yi, minlength=ncat) for j in range(C.shape[1])]
        n = [np.bincount(C[i_rows, j], minlength=ncat) for j in range(C.shape[1])]
        pool = (sum(s) + prior * m0) / (sum(n) + m0)
        for j in range(C.shape[1]):
            h = ((s[j] + m1 * pool) / (n[j] + m1))[C[o_rows, j]]
            cols.append(h)
            if g_idx == 0:
                field0.append(h)

    for j, M in enumerate(MARKOV):
        ncat = int(M.max()) + 1
        s_m = np.bincount(M[i_rows], weights=yi, minlength=ncat)
        n_m = np.bincount(M[i_rows], minlength=ncat)
        cols.append((s_m[M[o_rows]] + m2 * field0[j]) / (n_m[M[o_rows]] + m2))

    return np.column_stack(cols).astype(np.float32)


def gen_fold_bagged(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    GROUPS: list[np.ndarray],
    MARKOV: list[np.ndarray],
    ntr: int = NTR,
    nte: int = NTE,
    inner: int = 5,
    seeds: tuple[int, ...] = BAG_SEEDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ya = y[a].astype(np.float64)
    n_a = len(a)
    sum_ya = float(ya.sum())
    m0, m1, m2 = 50.0, 2000.0, 200.0

    grp_ncat = [int(C.max()) + 1 for C in GROUPS]
    grp_ca = [np.asarray(C[a], dtype=np.int32) for C in GROUPS]
    grp_s_full = [
        [np.bincount(grp_ca[g][:, j], weights=ya, minlength=grp_ncat[g]) for j in range(grp_ca[g].shape[1])]
        for g in range(len(GROUPS))
    ]
    grp_n_full = [
        [np.bincount(grp_ca[g][:, j], minlength=grp_ncat[g]).astype(np.float64) for j in range(grp_ca[g].shape[1])]
        for g in range(len(GROUPS))
    ]

    mkv_ncat = [int(M.max()) + 1 for M in MARKOV]
    mkv_ma = [np.asarray(M[a], dtype=np.int32) for M in MARKOV]
    mkv_s_full = [np.bincount(mkv_ma[j], weights=ya, minlength=mkv_ncat[j]) for j in range(len(MARKOV))]
    mkv_n_full = [np.bincount(mkv_ma[j], minlength=mkv_ncat[j]).astype(np.float64) for j in range(len(MARKOV))]

    n_out_cols = sum(C.shape[1] for C in GROUPS) + len(MARKOV)
    Ga_acc = np.zeros((n_a, n_out_cols), dtype=np.float32)
    inv_seeds = np.float32(1.0 / len(seeds))

    for s in seeds:
        Ga_s = np.empty((n_a, n_out_cols), dtype=np.float32)
        skf = StratifiedKFold(inner, shuffle=True, random_state=int(s))
        for _, o_idx in skf.split(np.zeros(n_a, dtype=np.int8), y[a]):
            yo = ya[o_idx]
            prior_in = (sum_ya - float(yo.sum())) / (n_a - len(o_idx))
            col_ptr = 0
            field0_o: list[np.ndarray] = []
            for g in range(len(GROUPS)):
                ncat = grp_ncat[g]
                ca_g = grp_ca[g]
                s_in = []
                n_in = []
                for j in range(ca_g.shape[1]):
                    co = ca_g[o_idx, j]
                    s_in.append(grp_s_full[g][j] - np.bincount(co, weights=yo, minlength=ncat))
                    n_in.append(grp_n_full[g][j] - np.bincount(co, minlength=ncat))
                pool_in = (sum(s_in) + prior_in * m0) / (sum(n_in) + m0)
                for j in range(ca_g.shape[1]):
                    co = ca_g[o_idx, j]
                    h = ((s_in[j] + m1 * pool_in) / (n_in[j] + m1))[co]
                    Ga_s[o_idx, col_ptr] = h.astype(np.float32)
                    if g == 0:
                        field0_o.append(h)
                    col_ptr += 1
            for j in range(len(MARKOV)):
                ncat = mkv_ncat[j]
                mo = mkv_ma[j][o_idx]
                s_in_m = mkv_s_full[j] - np.bincount(mo, weights=yo, minlength=ncat)
                n_in_m = mkv_n_full[j] - np.bincount(mo, minlength=ncat)
                h_m = (s_in_m[mo] + m2 * field0_o[j]) / (n_in_m[mo] + m2)
                Ga_s[o_idx, col_ptr] = h_m.astype(np.float32)
                col_ptr += 1
        Ga_acc += Ga_s * inv_seeds
        del Ga_s

    bt_rows = np.concatenate([b, np.arange(ntr, ntr + nte, dtype=np.int64)])
    E_bt = gen_encode_pair(a, bt_rows, y, GROUPS, MARKOV, m0=m0, m1=m1, m2=m2)
    return Ga_acc, E_bt[: len(b)], E_bt[len(b) :]


def discover_fold_inside_interactions(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    disc_cols_full: dict[str, np.ndarray],
    float_cols_full: dict[str, np.ndarray],
    excluded_pairs: set[frozenset[str]],
    ntr: int = NTR,
    g_mult: float = 1.5,
    min_excess: float = 10.0,
    max_pairs: int = 12,
    smooth: float = 50.0,
    seeds: tuple[int, ...] = BAG_SEEDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Leak-Free Fold-Inside Deviance (`G-test`) Pairwise Interaction Discovery!
    Quantile edges for `q:float` and Likelihood-Ratio Deviance `G` are computed
    STRICTLY on outer-train `a` (`y[a]`).
    """
    ya = y[a].astype(np.float64)
    n_tot = next(iter(disc_cols_full.values())).shape[0]

    cand_full: dict[str, np.ndarray] = dict(disc_cols_full)
    for fc, fvals in float_cols_full.items():
        edges = np.unique(np.quantile(fvals[a], np.linspace(0.0, 1.0, 11)))
        if len(edges) <= 2:
            bins = np.zeros(n_tot, dtype=np.int32)
        else:
            bins = np.clip(np.searchsorted(edges[1:-1], fvals, side="right"), 0, len(edges) - 2).astype(np.int32)
        cand_full[f"q:{fc}"] = bins

    prior_a = float(ya.mean())
    l0 = float(safe_logit(np.array([prior_a]))[0])

    marg_lgt: dict[str, np.ndarray] = {}
    marg_dof: dict[str, int] = {}
    marg_ncat: dict[str, int] = {}

    col_names = list(cand_full.keys())
    for cname in col_names:
        ua = cand_full[cname][a]
        nc = int(ua.max()) + 1
        marg_ncat[cname] = nc
        n = np.bincount(ua, minlength=nc)
        s = np.bincount(ua, weights=ya, minlength=nc)
        p = np.where(n > 0, s / np.maximum(n, 1), prior_a)
        marg_lgt[cname] = safe_logit(p)[ua]
        marg_dof[cname] = int((n > 0).sum()) - 1

    flag_set = set(FLAGS)
    scored: list[tuple[float, float, int, str, str]] = []

    for i in range(len(col_names)):
        c1 = col_names[i]
        for j in range(i + 1, len(col_names)):
            c2 = col_names[j]
            if frozenset((c1, c2)) in excluded_pairs:
                continue
            if (c1 == "merchant_risk_score" and c2 == "q:merchant_risk_score") or (
                c2 == "merchant_risk_score" and c1 == "q:merchant_risk_score"
            ):
                continue
            if (c1 == "flag_pattern" and c2 in flag_set) or (c2 == "flag_pattern" and c1 in flag_set):
                continue
            nc1, nc2 = marg_ncat[c1], marg_ncat[c2]
            if nc1 * nc2 > 12000:
                continue

            u1a = cand_full[c1][a]
            u2a = cand_full[c2][a]
            n_grid = nc1 * nc2
            joint_raw_a = u1a.astype(np.int32) * nc2 + u2a.astype(np.int32)
            n = np.bincount(joint_raw_a, minlength=n_grid)
            active = n > 0
            n_cells = int(active.sum())
            df_stat = n_cells - 1 - marg_dof[c1] - marg_dof[c2]
            if df_stat <= 0:
                continue

            s = np.bincount(joint_raw_a, weights=ya, minlength=n_grid)[active]
            n_act = n[active]
            add = marg_lgt[c1] + marg_lgt[c2] - l0
            r = np.bincount(joint_raw_a, weights=1.0 / (1.0 + np.exp(-add)), minlength=n_grid)[active] / n_act

            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(s > 0, s * np.log(s / (n_act * r)), 0.0) + np.where(
                    n_act > s, (n_act - s) * np.log((n_act - s) / (n_act * (1.0 - r))), 0.0
                )
            G = float(2.0 * g.sum())
            excess_15 = G - 1.5 * df_stat
            excess_req = G - g_mult * df_stat
            if excess_15 > 0.0 and excess_req > min_excess:
                scored.append((excess_15, G, df_stat, c1, c2))

    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = scored[:max_pairs]
    if not chosen:
        return (
            np.zeros((len(a), 0), dtype=np.float32),
            np.zeros((len(b), 0), dtype=np.float32),
            np.zeros((n_tot - ntr, 0), dtype=np.float32),
            np.zeros((n_tot, 0), dtype=np.float32),
            [],
        )

    j_codes_list: list[np.ndarray] = []
    j_ncats: list[int] = []
    j_kcnt_list: list[np.ndarray] = []
    j_names: list[str] = []

    for _, _, _, c1, c2 in chosen:
        u1 = cand_full[c1]
        u2 = cand_full[c2]
        nc2 = int(u2.max()) + 1
        k_full, u_full = pd.factorize(u1.astype(np.int64) * nc2 + u2, sort=False)
        k_full = k_full.astype(np.int32, copy=False)
        nc_full = int(len(u_full))
        j_codes_list.append(k_full)
        j_ncats.append(nc_full)
        j_kcnt_list.append(np.bincount(k_full, minlength=nc_full)[k_full].astype(np.float32))
        j_names.append(f"gj_{c1}_x_{c2}")

    JMAT = np.column_stack(j_codes_list)
    JNCAT = np.array(j_ncats, dtype=np.int32)
    JKCNT = np.column_stack(j_kcnt_list).astype(np.float32)
    del j_codes_list, j_kcnt_list

    Ja, Jb, Jt = te_fold_bagged(a, b, JMAT, y, JNCAT, ntr=ntr, smooth=smooth, inner=5, seeds=seeds)
    del JMAT
    return Ja, Jb, Jt, JKCNT, j_names


# ============================================================================
# Low-RAM (< 620 MB) Solvers & Streaming Adapters
# ============================================================================
class ChunkedNewtonCholeskyGLM:
    """
    Exact Newton-Cholesky L2 Logistic Regression (`C=0.3, tol=1e-7, max_iter=200`)
    operating over row chunks from disk or in-memory arrays.
    """

    def __init__(self, C: float = 0.3, tol: float = 1e-7, max_iter: int = 200, chunk_rows: int = 100_000) -> None:
        self.C = float(C)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.chunk_rows = int(chunk_rows)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_iter_: int = 0

    def _eval_loss_only(self, bin_path: Path, n_rows: int, n_cols: int, yf: np.ndarray, w: np.ndarray, reg: float) -> float:
        row_bytes = n_cols * 4
        data_loss = 0.0
        w64 = w[:-1]
        b64 = float(w[-1])
        with bin_path.open("rb", buffering=1 << 20) as f:
            for s in range(0, n_rows, self.chunk_rows):
                m = min(self.chunk_rows, n_rows - s)
                Xc = np.frombuffer(f.read(m * row_bytes), dtype=np.float32).reshape(m, n_cols).astype(np.float64)
                yc = yf[s : s + m]
                z = np.clip(Xc @ w64 + b64, -35.0, 35.0)
                data_loss += float(np.sum(np.logaddexp(0.0, z) - yc * z))
        return (data_loss + 0.5 * reg * float(w64 @ w64)) / n_rows

    def fit_from_binary(
        self,
        bin_path: Path,
        n_rows: int,
        n_cols: int,
        y: np.ndarray,
        w_init: np.ndarray | None = None,
        b_init: float | None = None,
    ) -> ChunkedNewtonCholeskyGLM:
        """
        Uses sklearn's Cython `LogisticRegression(C=0.3, solver='newton-cholesky', tol=1e-7, max_iter=200)`
        directly whenever `n_rows * n_cols * 4 <= 590 MB` (adds only +2 MB Cython overhead -> RSS < 790 MB!),
        and seamlessly falls back to `float64` Armijo-backtracked chunked Newton-Cholesky (~260 MB RSS)
        whenever a 700k refit matrix exceeds 590 MB!
        """
        matrix_bytes = n_rows * n_cols * 4
        if matrix_bytes <= 610_000_000:
            X32 = np.fromfile(bin_path, dtype=np.float32).reshape(n_rows, n_cols)
            sk = LogisticRegression(C=self.C, solver="newton-cholesky", tol=self.tol, max_iter=self.max_iter)
            sk.fit(X32, y)
            self.coef_ = sk.coef_.ravel().astype(np.float64).copy()
            self.intercept_ = float(sk.intercept_[0])
            self.n_iter_ = int(sk.n_iter_[0])
            del X32, sk
            gc.collect()
            return self

        yf = np.asarray(y, dtype=np.float64)
        p0 = float(np.clip(yf.mean(), 1e-6, 1.0 - 1e-6))
        w = np.zeros(n_cols + 1, dtype=np.float64)
        if w_init is not None:
            k_copy = min(len(w_init), n_cols)
            w[:k_copy] = w_init[:k_copy]
        w[-1] = float(b_init) if b_init is not None else float(np.log(p0 / (1.0 - p0)))
        reg = 1.0 / self.C
        row_bytes = n_cols * 4

        for it in range(1, self.max_iter + 1):
            H = np.zeros((n_cols + 1, n_cols + 1), dtype=np.float64)
            g = np.zeros(n_cols + 1, dtype=np.float64)
            data_loss = 0.0

            with bin_path.open("rb", buffering=1 << 20) as f:
                for s in range(0, n_rows, self.chunk_rows):
                    m = min(self.chunk_rows, n_rows - s)
                    Xc = np.frombuffer(f.read(m * row_bytes), dtype=np.float32).reshape(m, n_cols).astype(np.float64)
                    yc = yf[s : s + m]
                    z = np.clip(Xc @ w[:-1] + w[-1], -35.0, 35.0)
                    data_loss += float(np.sum(np.logaddexp(0.0, z) - yc * z))
                    p = 1.0 / (1.0 + np.exp(-z))
                    r = p - yc
                    wt = np.maximum(p * (1.0 - p), 1e-12)

                    g[:-1] += Xc.T @ r
                    g[-1] += float(r.sum())

                    Xw = Xc * np.sqrt(wt)[:, None]
                    H[:n_cols, :n_cols] += Xw.T @ Xw
                    wx = Xc.T @ wt
                    H[:n_cols, n_cols] += wx
                    H[n_cols, :n_cols] += wx
                    H[n_cols, n_cols] += float(wt.sum())
                    del Xc, Xw

            loss = (data_loss + 0.5 * reg * float(w[:-1] @ w[:-1])) / n_rows
            g[:-1] += reg * w[:-1]
            H[np.arange(n_cols), np.arange(n_cols)] += reg
            H[n_cols, n_cols] += 1e-8

            max_grad = float(np.max(np.abs(g))) / n_rows
            self.n_iter_ = it
            if max_grad < self.tol:
                break

            try:
                step = sla.solve(H, g, assume_a="pos")
            except sla.LinAlgError:
                H[np.arange(n_cols + 1), np.arange(n_cols + 1)] += 1e-5
                step = sla.solve(H, g, assume_a="sym")

            directional_deriv = float(g @ step) / n_rows
            alpha = 1.0
            for _ in range(12):
                w_cand = w - alpha * step
                cand_loss = self._eval_loss_only(bin_path, n_rows, n_cols, yf, w_cand, reg)
                if cand_loss <= loss - 1e-4 * alpha * directional_deriv + 1e-12:
                    w = w_cand
                    if abs(loss - cand_loss) < 1e-11:
                        self.coef_ = w[:-1].copy()
                        self.intercept_ = float(w[-1])
                        return self
                    break
                alpha *= 0.5
            else:
                w = w - alpha * step

        self.coef_ = w[:-1].copy()
        self.intercept_ = float(w[-1])
        return self

    def fit(self, X: np.ndarray, y: np.ndarray, scratch_bin: Path | None = None) -> ChunkedNewtonCholeskyGLM:
        if scratch_bin is not None:
            nr, nc = write_blocks_to_binary(scratch_bin, [np.asarray(X, dtype=np.float32)])
            return self.fit_from_binary(scratch_bin, nr, nc, y)

        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        n_rows, n_cols = Xf.shape
        p0 = float(np.clip(yf.mean(), 1e-6, 1.0 - 1e-6))
        w = np.zeros(n_cols + 1, dtype=np.float64)
        w[-1] = np.log(p0 / (1.0 - p0))
        reg = 1.0 / self.C

        for it in range(1, self.max_iter + 1):
            z = np.clip(Xf @ w[:-1] + w[-1], -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-z))
            r = p - yf
            wt = np.maximum(p * (1.0 - p), 1e-12)
            g = np.empty(n_cols + 1, dtype=np.float64)
            g[:-1] = Xf.T @ r + reg * w[:-1]
            g[-1] = float(r.sum())

            H = np.zeros((n_cols + 1, n_cols + 1), dtype=np.float64)
            Xw = Xf * np.sqrt(wt)[:, None]
            H[:n_cols, :n_cols] = Xw.T @ Xw
            H[np.arange(n_cols), np.arange(n_cols)] += reg
            wx = Xf.T @ wt
            H[:n_cols, n_cols] = wx
            H[n_cols, :n_cols] = wx
            H[n_cols, n_cols] = float(wt.sum()) + 1e-9

            step = sla.solve(H, g, assume_a="pos")
            w -= step
            self.n_iter_ = it
            if float(np.max(np.abs(g))) / n_rows < self.tol and float(np.max(np.abs(step))) < 1e-6:
                break

        self.coef_ = w[:-1].copy()
        self.intercept_ = float(w[-1])
        return self

    def decision_function_blocks(self, blocks: list[BlockLike], chunk_rows: int = 100_000) -> np.ndarray:
        assert self.coef_ is not None
        n_rows = _block_shape(blocks[0])[0]
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)
        out = np.full(n_rows, self.intercept_, dtype=np.float64)
        for s, e, Xc in iter_blocks_chunks(blocks, chunk_rows=chunk_rows):
            out[s:e] += Xc.astype(np.float64) @ self.coef_
        return out

    def decision_function_binary(self, bin_path: Path, n_rows: int, n_cols: int, chunk_rows: int = 100_000) -> np.ndarray:
        assert self.coef_ is not None
        out = np.full(n_rows, self.intercept_, dtype=np.float64)
        row_bytes = n_cols * 4
        with bin_path.open("rb", buffering=1 << 20) as f:
            for s in range(0, n_rows, chunk_rows):
                m = min(chunk_rows, n_rows - s)
                Xc = np.frombuffer(f.read(m * row_bytes), dtype=np.float32).reshape(m, n_cols)
                out[s : s + m] += Xc.astype(np.float64) @ self.coef_
        return out

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_


class FastBinSequence(lgb.Sequence):
    """
    Buffered 65,536-row sliding-window LightGBM Sequence (~55 MB window, 15s construct!).
    """

    def __init__(self, path: Path, nrows: int, ncols: int, batch_size: int = 65_536) -> None:
        self.path = path
        self.nrows = int(nrows)
        self.ncols = int(ncols)
        self.batch_size = int(batch_size)
        self._row_bytes = self.ncols * 4
        self._fp = path.open("rb", buffering=1 << 20)
        self._cs = -1
        self._ce = -1
        self._cbuf: np.ndarray | None = None

    def close(self) -> None:
        self._cbuf = None
        if self._fp is not None and not self._fp.closed:
            self._fp.close()

    def __len__(self) -> int:
        return self.nrows

    def _load_win(self, row: int) -> None:
        s = (row // self.batch_size) * self.batch_size
        e = min(s + self.batch_size, self.nrows)
        self._fp.seek(s * self._row_bytes)
        raw = self._fp.read((e - s) * self._row_bytes)
        self._cbuf = np.frombuffer(raw, dtype=np.float32).reshape(e - s, self.ncols)
        self._cs, self._ce = s, e

    def __getitem__(self, idx: int | slice | list[int] | np.ndarray) -> np.ndarray:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.nrows)
            if step == 1:
                cnt = stop - start
                self._fp.seek(start * self._row_bytes)
                raw = self._fp.read(cnt * self._row_bytes)
                return np.frombuffer(raw, dtype=np.float32).reshape(cnt, self.ncols).astype(np.float64)
            arr_idx = np.arange(start, stop, step, dtype=np.int64)
        elif isinstance(idx, (list, np.ndarray)):
            arr_idx = np.asarray(idx, dtype=np.int64)
        else:
            ri = int(idx)
            if not (self._cs <= ri < self._ce):
                self._load_win(ri)
            assert self._cbuf is not None
            return self._cbuf[ri - self._cs].astype(np.float64)

        out = np.empty((len(arr_idx), self.ncols), dtype=np.float64)
        for k, r in enumerate(arr_idx):
            ri = int(r)
            if not (self._cs <= ri < self._ce):
                self._load_win(ri)
            assert self._cbuf is not None
            out[k] = self._cbuf[ri - self._cs]
        return out


class FastBinDataIter(xgb.DataIter):
    def __init__(
        self,
        path: Path,
        y: np.ndarray,
        base_margin: np.ndarray | None,
        nrows: int,
        ncols: int,
        batch_size: int = 65_536,
    ) -> None:
        self.path = path
        self.y = np.asarray(y, dtype=np.float32)
        self.z = None if base_margin is None else np.asarray(base_margin, dtype=np.float32)
        self.nrows = int(nrows)
        self.ncols = int(ncols)
        self.batch_size = int(batch_size)
        self._row_bytes = self.ncols * 4
        self._pos = 0
        self._fp = path.open("rb", buffering=1 << 20)
        super().__init__()

    def close(self) -> None:
        if self._fp is not None and not self._fp.closed:
            self._fp.close()

    def next(self, input_data: Any) -> int:
        if self._pos >= self.nrows:
            return 0
        e = min(self._pos + self.batch_size, self.nrows)
        cnt = e - self._pos
        self._fp.seek(self._pos * self._row_bytes)
        Xc = np.frombuffer(self._fp.read(cnt * self._row_bytes), dtype=np.float32).reshape(cnt, self.ncols)
        if self.z is not None:
            input_data(data=Xc, label=self.y[self._pos : e], base_margin=self.z[self._pos : e])
        else:
            input_data(data=Xc, label=self.y[self._pos : e])
        self._pos = e
        return 1

    def reset(self) -> None:
        self._pos = 0


def predict_lgb_blocks(bst: lgb.Booster, blocks: list[BlockLike], best_it: int, raw_score: bool = True) -> np.ndarray:
    n_rows = _block_shape(blocks[0])[0]
    out = np.empty(n_rows, dtype=np.float64)
    for s, e, Xc in iter_blocks_chunks(blocks, chunk_rows=100_000):
        out[s:e] = bst.predict(Xc, num_iteration=best_it, raw_score=raw_score)
    return out


def predict_xgb_blocks(
    bst: xgb.Booster,
    blocks: list[BlockLike],
    base_margin: np.ndarray | None,
    best_it: int,
) -> np.ndarray:
    n_rows = _block_shape(blocks[0])[0]
    out = np.empty(n_rows, dtype=np.float64)
    z32 = None if base_margin is None else np.asarray(base_margin, dtype=np.float32)
    for s, e, Xc in iter_blocks_chunks(blocks, chunk_rows=100_000):
        bm = None if z32 is None else z32[s:e]
        out[s:e] = bst.inplace_predict(Xc.copy(), base_margin=bm, predict_type="margin", iteration_range=(0, best_it))
    return out


# ============================================================================
# Step 1: Zero-Mmap Low-RAM (< 280 MB) Feature Cache Builder
# ============================================================================
def build_feature_cache(cache_dir: Path = DEFAULT_CACHE_DIR, force: bool = False) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "cache_meta.json"
    if meta_path.is_file() and not force:
        log(f"Feature cache already exists at {cache_dir}; loading metadata.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    # Remove any partial previous cache files cleanly
    for stale in ("KMAT_STD.npy", "KCNT_STD.npy", "KMAT_FMT.npy", "KCNT_FMT.npy", "CNT_NUMS.npy"):
        sp = cache_dir / stale
        if sp.is_file():
            sp.unlink()

    cols_std_dir = cache_dir / "cols_std"
    cols_fmt_dir = cache_dir / "cols_fmt"
    disc_dir = cache_dir / "disc_pool"
    for d in (cols_std_dir, cols_fmt_dir, disc_dir):
        d.mkdir(parents=True, exist_ok=True)

    log("Verifying canonical fold_5 contract via validation_suite.verify_folds()...")
    fold_info = vs.verify_folds(FOLDS_PARQUET, TRAIN_PARQUET)
    assert fold_info["valid"] and fold_info["exact_skf42_match"]

    y, fold_5 = vs.load_ground_truth(FOLDS_PARQUET, TRAIN_PARQUET)
    np.save(cache_dir / "y.npy", y)
    np.save(cache_dir / "fold_5.npy", fold_5)
    del y, fold_5
    MEM.check("after ground_truth")

    ncat_std = np.zeros(92, dtype=np.int32)
    knames_std: list[str] = [""] * 92
    ncat_fmt = np.zeros(15, dtype=np.int32)
    knames_fmt: list[str] = [""] * 15

    rawv = np.empty((NTOT, 30), dtype=np.float32)  # 120 MB in heap during build, saved once then freed!
    kcnt_v24 = np.empty((NTOT, 24), dtype=np.float32)  # 96 MB in heap during build, freed after ROW_INNOV!

    def save_std_key(pos: int, name: str, codes32: np.ndarray, nc: int) -> None:
        np.save(cols_std_dir / f"k_{pos:03d}.npy", codes32)
        ncat_std[pos] = nc
        knames_std[pos] = name
        if pos < 24:
            kcnt_v24[:, pos] = np.bincount(codes32, minlength=nc)[codes32].astype(np.float32)

    def save_fmt_key(pos: int, name: str, codes32: np.ndarray, nc: int) -> None:
        np.save(cols_fmt_dir / f"k_{pos:03d}.npy", codes32)
        ncat_fmt[pos] = nc
        knames_fmt[pos] = name

    log("1/5 Extracting NUMS, FLAGS, CATS, v_ keys, and floor-digit slices (< 450 MB RSS)...")
    disc_keys: list[str] = []
    float_keys: list[str] = []

    for idx_num, c in enumerate(NUMS):
        tr_c = pl.read_parquet(TRAIN_PARQUET, columns=[c])[c].to_numpy()
        te_c = pl.read_parquet(TEST_PARQUET, columns=[c])[c].to_numpy()
        arr = np.concatenate([tr_c, te_c])
        del tr_c, te_c

        rawv[:, idx_num] = arr.astype(np.float32)
        feat_pos = FEATS.index(c)
        codes, uniques = pd.factorize(pd.Series(arr), sort=False)
        codes32 = codes.astype(np.int32, copy=False)
        nc = int(len(uniques))
        save_std_key(feat_pos, f"v_{c}", codes32, nc)

        if c in INTS or c == "merchant_risk_score":
            np.save(disc_dir / f"{c}.npy", codes32)
            disc_keys.append(c)

        if c in FLOATS:
            np.save(disc_dir / f"float__{c}.npy", arr.astype(np.float32))
            float_keys.append(c)
            f_idx = FLOATS.index(c)
            dkeys = extract_float_digit_keys(arr)
            rawv[:, 24 + f_idx] = dkeys["cents"].astype(np.float32)

            for sub_k, col_off in [
                ("cents", 24 + 4 * f_idx + 0),
                ("int", 24 + 4 * f_idx + 1),
                ("ten", 24 + 4 * f_idx + 2),
                ("dec", 24 + 4 * f_idx + 3),
                ("l1", 48 + 2 * f_idx + 0),
                ("l2", 48 + 2 * f_idx + 1),
            ]:
                dc, du = pd.factorize(pd.Series(dkeys[sub_k]), sort=False)
                save_std_key(col_off, f"{sub_k}_{c}", dc.astype(np.int32, copy=False), int(len(du)))
                del dc
            del dkeys
        del arr, codes, codes32
    MEM.check("after NUMS")

    flags_mat = np.empty((NTOT, len(FLAGS)), dtype=np.int8)
    flag_pattern = np.zeros(NTOT, dtype=np.int32)
    for m, c in enumerate(FLAGS):
        tr_f = pl.read_parquet(TRAIN_PARQUET, columns=[c])[c].to_numpy().astype(np.int8)
        te_f = pl.read_parquet(TEST_PARQUET, columns=[c])[c].to_numpy().astype(np.int8)
        arr_f = np.concatenate([tr_f, te_f])
        del tr_f, te_f
        flags_mat[:, m] = arr_f
        rawv[:, 13 + m] = arr_f.astype(np.float32)
        flag_pattern |= arr_f.astype(np.int32) << m

        feat_pos = FEATS.index(c)
        fc, fu = pd.factorize(pd.Series(arr_f), sort=False)
        fc32 = fc.astype(np.int32, copy=False)
        save_std_key(feat_pos, f"v_{c}", fc32, int(len(fu)))
        np.save(disc_dir / f"{c}.npy", fc32)
        disc_keys.append(c)
        del arr_f, fc, fc32

    fpc, fpu = pd.factorize(pd.Series(flag_pattern), sort=False)
    fpc32 = fpc.astype(np.int32, copy=False)
    save_fmt_key(0, "flag_pattern", fpc32, int(len(fpu)))
    np.save(disc_dir / "flag_pattern.npy", fpc32)
    disc_keys.append("flag_pattern")
    del flag_pattern, fpc, fpc32

    onehot_parts: list[np.ndarray] = [flags_mat.astype(np.float32)]
    for m, c in enumerate(CATS):
        tr_s = pl.read_parquet(TRAIN_PARQUET, columns=[c])[c].cast(pl.Utf8).to_list()
        te_s = pl.read_parquet(TEST_PARQUET, columns=[c])[c].cast(pl.Utf8).to_list()
        s_cat = pd.Series(tr_s + te_s, dtype="object")
        del tr_s, te_s

        sort_codes, sort_uniques = pd.factorize(s_cat, sort=True)
        rawv[:, 19 + m] = sort_codes.astype(np.float32)

        feat_pos = FEATS.index(c)
        cc, cu = pd.factorize(s_cat, sort=False)
        cc32 = cc.astype(np.int32, copy=False)
        save_std_key(feat_pos, f"v_{c}", cc32, int(len(cu)))
        np.save(disc_dir / f"{c}.npy", cc32)
        disc_keys.append(c)

        oh = np.zeros((NTOT, len(sort_uniques)), dtype=np.float32)
        oh[np.arange(NTOT), sort_codes] = 1.0
        onehot_parts.append(oh)
        del s_cat, sort_codes, cc, cc32

    np.save(cache_dir / "RAWV.npy", rawv)
    del rawv

    base_glm = np.hstack(onehot_parts).astype(np.float32)
    np.save(cache_dir / "BASE_GLM.npy", base_glm)
    base_glm_cols = int(base_glm.shape[1])
    del base_glm, onehot_parts
    MEM.check("after FLAGS & CATS")

    # Row-Rarity + Domain physical continuous features
    amt_arr = np.load(disc_dir / "float__amount_usd.npy")
    bal_arr = np.load(disc_dir / "float__account_balance_usd.npy")
    row_innov, row_innov_names = compute_row_rarity_and_domain_features(
        kcnt_v24=kcnt_v24,
        amount_usd=amt_arr,
        account_balance_usd=bal_arr,
        is_foreign=flags_mat[:, FLAGS.index("is_foreign_transaction")],
        ip_mismatch=flags_mat[:, FLAGS.index("ip_country_mismatch")],
        flags_mat=flags_mat,
    )
    del kcnt_v24, amt_arr, bal_arr, flags_mat
    np.save(cache_dir / "ROW_INNOV.npy", row_innov)
    del row_innov
    MEM.check("after ROW_INNOV")

    # Domain explicit categorical pairs (cols 13 & 14 of cols_fmt)
    for fmt_pos, d_name, (dc1, dc2) in [
        (13, "channel_x_device", ("channel", "device_type")),
        (14, "auth_x_cvv", ("auth_method", "cvv_retry_count")),
    ]:
        u1 = np.load(disc_dir / f"{dc1}.npy")
        u2 = np.load(disc_dir / f"{dc2}.npy")
        kc, ku = pd.factorize(u1.astype(np.int64) * (int(u2.max()) + 1) + u2, sort=False)
        save_fmt_key(fmt_pos, d_name, kc.astype(np.int32, copy=False), int(len(ku)))
        del u1, u2, kc

    log("2/5 Reading raw CSV string FLOATS (dtype=str, keep_default_na=False) + GPT-2 BPE & format keys...")
    gpt2 = load_gpt2_tokenizer()
    u_meta: dict[str, dict[str, Any]] = {}

    for f_idx, c in enumerate(FLOATS):
        s_tr = pd.read_csv(TRAIN_CSV, usecols=[c], dtype=str, keep_default_na=False)[c]
        s_te = pd.read_csv(TEST_CSV, usecols=[c], dtype=str, keep_default_na=False)[c]
        s_all = pd.concat([s_tr, s_te], ignore_index=True)
        del s_tr, s_te

        res = extract_bpe_and_format_from_strings(s_all, gpt2)
        del s_all

        for k_pos, t_key in enumerate(["t1", "t2", "tl", "tn"]):
            col_off = 60 + 4 * f_idx + k_pos
            tc, tnc = res["codes"][t_key]
            save_std_key(col_off, f"{t_key}_{c}", tc, tnc)

        sl_c, sl_n = res["codes"]["slen"]
        save_fmt_key(1 + f_idx, f"slen_{c}", sl_c, sl_n)

        tz_c, tz_n = res["codes"]["tzfmt"]
        save_fmt_key(7 + f_idx, f"tzfmt_{c}", tz_c, tz_n)

        u_meta[c] = {
            "u_idx": res["u_idx"],
            "dec_u": res["dec_u"],
            "dec1_u": res["dec1_u"],
            "lit_u": res["lit_u"],
        }
        del res
        MEM.check(f"after BPE {c}")

    log("3/5 Building 3-Stage Empirical Bayes Token Pooling groups (POOL1, POOL2, MARKOV)...")
    for g_idx, (mem_cols, u_field) in enumerate(
        [
            (POOL2, "dec_u"),
            (POOL2, "dec1_u"),
            (POOL1, "dec_u"),
            (POOL1, "lit_u"),
        ]
    ):
        series_list = [pd.Series(u_meta[c][u_field][u_meta[c]["u_idx"]]) for c in mem_cols]
        v_cat = pd.concat(series_list, ignore_index=True)
        del series_list
        g_codes = pd.factorize(v_cat, sort=False)[0].astype(np.int32).reshape(len(mem_cols), NTOT).T.copy()
        del v_cat
        np.save(cache_dir / f"GROUP_{g_idx}.npy", g_codes)
        del g_codes
        MEM.check(f"after GROUP_{g_idx}")

    for m_idx, c in enumerate(POOL2):
        lit_arr = u_meta[c]["lit_u"][u_meta[c]["u_idx"]]
        dec_arr = u_meta[c]["dec_u"][u_meta[c]["u_idx"]]
        m_codes = pd.factorize(pd.Series(lit_arr) + "|" + pd.Series(dec_arr), sort=False)[0].astype(np.int32)
        del lit_arr, dec_arr
        np.save(cache_dir / f"MARKOV_{m_idx}.npy", m_codes)
        del m_codes
    del u_meta
    MEM.check("after MARKOV")

    log("4/5 Building Megayak 8 baseline JOINT keys...")
    q_global: dict[str, np.ndarray] = {}
    for c in FLOATS:
        fc_arr = np.load(disc_dir / f"float__{c}.npy")
        q_global[f"q:{c}"] = pd.qcut(fc_arr, 10, labels=False, duplicates="drop").astype(np.int32)
        del fc_arr

    for j_idx, (j_name, (c1, c2)) in enumerate(MEGAYAK_JOINTS):
        u1 = q_global[c1] if c1.startswith("q:") else np.load(disc_dir / f"{c1}.npy")
        u2 = q_global[c2] if c2.startswith("q:") else np.load(disc_dir / f"{c2}.npy")
        u1_f = pd.factorize(pd.Series(u1), sort=False)[0]
        u2_f = pd.factorize(pd.Series(u2), sort=False)[0]
        raw_j = u1_f.astype(np.int64) * (int(u2_f.max()) + 1) + u2_f
        jc, ju = pd.factorize(pd.Series(raw_j), sort=False)
        save_std_key(84 + j_idx, j_name, jc.astype(np.int32, copy=False), int(len(ju)))
        del u1, u2, u1_f, u2_f, raw_j, jc
    del q_global
    MEM.check("after MEGAYAK_JOINTS")

    log("5/5 Saving metadata...")
    np.save(cache_dir / "NCAT_STD.npy", ncat_std)
    np.save(cache_dir / "NCAT_FMT.npy", ncat_fmt)

    meta = {
        "ntr": NTR,
        "nte": NTE,
        "ntot": NTOT,
        "nbase_std": 84,
        "n_kmat_std": 92,
        "n_kmat_fmt": 15,
        "base_glm_cols": base_glm_cols,
        "cat_idx_rawv": [19, 20, 21, 22, 23],
        "knames_std": knames_std,
        "knames_fmt": knames_fmt,
        "row_innov_names": row_innov_names,
        "disc_keys": sorted(disc_keys),
        "float_keys": sorted(float_keys),
        "peak_rss_mb_build": round(MEM.peak_rss_mb, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    MEM.check("build_feature_cache complete")
    log(f"Feature cache built cleanly at {cache_dir} (peak RSS {MEM.peak_rss_mb:.1f} MB).")
    return meta


class DiskCacheView:
    """
    Ultra-lean zero-mmap cache accessor! Holds ONLY `y` and `fold_5` (~1.4 MB total)
    permanently in RAM, streaming/slicing all matrices (`RAWV`, `BASE_GLM`, `ROW_INNOV`,
    `GROUPS`, `MARKOV`, `disc_pool`) on-demand into `DiskBlockRef`s and freeing immediately!
    """

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self.meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
        self.y = np.load(cache_dir / "y.npy")
        self.fold_5 = np.load(cache_dir / "fold_5.npy")
        self.ncat_std = np.load(cache_dir / "NCAT_STD.npy")
        self.ncat_fmt = np.load(cache_dir / "NCAT_FMT.npy")

        self.cols_std_dir = cache_dir / "cols_std"
        self.cols_fmt_dir = cache_dir / "cols_fmt"
        self.disc_dir = cache_dir / "disc_pool"

        self.excluded_pairs: set[frozenset[str]] = {
            frozenset(cols) for _, cols in MEGAYAK_JOINTS
        } | {
            frozenset(("channel", "device_type")),
            frozenset(("auth_method", "cvv_retry_count")),
        }
        self._ensure_kcnt_binaries()

    def _ensure_kcnt_binaries(self) -> None:
        """
        Pre-builds raw `.f32` files for `KCNT` and `LOGC_NORM` once so every fold
        slices them via chunked file reads in ~0.8s instead of re-reading 107 `.npy` files!
        """
        for prefix, col_dir, ncat_arr in [
            ("std", self.cols_std_dir, self.ncat_std),
            ("fmt", self.cols_fmt_dir, self.ncat_fmt),
        ]:
            kc_p = self.cache_dir / f"KCNT_{prefix}.f32"
            lc_p = self.cache_dir / f"LOGC_{prefix}.f32"
            if kc_p.is_file() and lc_p.is_file():
                continue
            m_cols = len(ncat_arr)
            kc_mat = np.empty((NTOT, m_cols), dtype=np.float32)
            lc_mat = np.empty((NTOT, m_cols), dtype=np.float32)
            for j in range(m_cols):
                codes = np.load(col_dir / f"k_{j:03d}.npy")
                nc = int(ncat_arr[j])
                cnt = np.bincount(codes, minlength=nc)[codes].astype(np.float32)
                del codes
                kc_mat[:, j] = cnt
                lcnt = np.log1p(cnt)
                mu = float(lcnt.mean(dtype=np.float64))
                sd = float(lcnt.std(dtype=np.float64)) + 1e-6
                lc_mat[:, j] = ((lcnt - mu) / sd).astype(np.float32)
                del cnt, lcnt
            with kc_p.open("wb", buffering=1 << 20) as f:
                kc_mat.tofile(f)
            del kc_mat
            with lc_p.open("wb", buffering=1 << 20) as f:
                lc_mat.tofile(f)
            del lc_mat
            gc.collect()

    def load_groups_markov(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        groups = [np.load(self.cache_dir / f"GROUP_{g}.npy") for g in range(4)]
        markov = [np.load(self.cache_dir / f"MARKOV_{m}.npy") for m in range(4)]
        return groups, markov

    def load_disc_and_float_pools(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        dp = {k: np.load(self.disc_dir / f"{k}.npy") for k in self.meta["disc_keys"]}
        fp = {k: np.load(self.disc_dir / f"float__{k}.npy") for k in self.meta["float_keys"]}
        return dp, fp

    def write_cached_matrix_slices(
        self,
        out_dir: Path,
        tag: str,
        filename: str,
        a: np.ndarray,
        b: np.ndarray,
        normalize: bool = False,
    ) -> tuple[DiskBlockRef, DiskBlockRef, DiskBlockRef]:
        mat = np.load(self.cache_dir / filename)
        if normalize:
            mu = mat.mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = (mat.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
            mat = ((mat - mu) / sd).astype(np.float32)
        ncols = mat.shape[1]
        ref_a = DiskBlockRef.from_array(out_dir / f"{tag}_a.f32", mat[a])
        ref_b = DiskBlockRef.from_array(
            out_dir / f"{tag}_b.f32", mat[b] if len(b) else np.empty((0, ncols), dtype=np.float32)
        )
        ref_t = DiskBlockRef.from_array(out_dir / f"{tag}_t.f32", mat[NTR:])
        del mat
        gc.collect()
        return ref_a, ref_b, ref_t

    def write_kcnt_or_logc_blocks(
        self,
        out_dir: Path,
        tag: str,
        col_dir: Path,
        ncat_arr: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        col_indices: list[int],
        standardized_log: bool,
    ) -> tuple[DiskBlockRef, DiskBlockRef, DiskBlockRef]:
        """
        Streams `100,000`-row chunks from prebuilt `KCNT_*.f32` / `LOGC_*.f32`
        and writes `(ref_a, ref_b, ref_t)` in `< 90 MB` RAM and `< 1.2s`!
        """
        prefix = "std" if col_dir == self.cols_std_dir else "fmt"
        src_p = self.cache_dir / (f"LOGC_{prefix}.f32" if standardized_log else f"KCNT_{prefix}.f32")
        tot_cols = len(ncat_arr)
        m_cols = len(col_indices)
        use_all = col_indices == list(range(tot_cols))
        col_arr = np.asarray(col_indices, dtype=np.int32)

        mask_a = np.zeros(NTR, dtype=bool)
        mask_a[a] = True
        mask_b = np.zeros(NTR, dtype=bool)
        if len(b):
            mask_b[b] = True

        pa = out_dir / f"{tag}_a.f32"
        pb = out_dir / f"{tag}_b.f32"
        pt = out_dir / f"{tag}_t.f32"
        row_bytes = tot_cols * 4

        with (
            src_p.open("rb", buffering=1 << 20) as src_f,
            pa.open("wb", buffering=1 << 20) as fa,
            pb.open("wb", buffering=1 << 20) as fb,
            pt.open("wb", buffering=1 << 20) as ft,
        ):
            for s in range(0, NTR, 100_000):
                e = min(s + 100_000, NTR)
                Xc = np.frombuffer(src_f.read((e - s) * row_bytes), dtype=np.float32).reshape(e - s, tot_cols)
                sub = Xc if use_all else Xc[:, col_arr]
                np.ascontiguousarray(sub[mask_a[s:e]]).tofile(fa)
                if len(b):
                    np.ascontiguousarray(sub[mask_b[s:e]]).tofile(fb)
            for s in range(NTR, NTOT, 100_000):
                e = min(s + 100_000, NTOT)
                Xc = np.frombuffer(src_f.read((e - s) * row_bytes), dtype=np.float32).reshape(e - s, tot_cols)
                sub = Xc if use_all else Xc[:, col_arr]
                np.ascontiguousarray(sub).tofile(ft)

        return DiskBlockRef(pa, len(a), m_cols), DiskBlockRef(pb, len(b), m_cols), DiskBlockRef(pt, NTE, m_cols)


def standardize_logit_to_disk(
    out_dir: Path,
    tag: str,
    ba: np.ndarray,
    bb: np.ndarray,
    bt: np.ndarray,
) -> tuple[DiskBlockRef, DiskBlockRef, DiskBlockRef]:
    """
    Transforms `(ba, bb, bt)` probabilities to outer-train `a` standardized logits
    in-place in `float32` and persists them as `DiskBlockRef`s (`0 MB` retained heap!).
    """
    la = safe_logit(ba)
    mu = la.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = (la.std(axis=0, dtype=np.float64) + 1e-7).astype(np.float32)
    la -= mu
    la /= sd
    ref_a = DiskBlockRef.from_array(out_dir / f"{tag}_za.f32", la)
    del la

    if bb.shape[0] > 0:
        lb = safe_logit(bb)
        lb -= mu
        lb /= sd
    else:
        lb = np.empty((0, ba.shape[1]), dtype=np.float32)
    ref_b = DiskBlockRef.from_array(out_dir / f"{tag}_zb.f32", lb)
    del lb

    lt = safe_logit(bt)
    lt -= mu
    lt /= sd
    ref_t = DiskBlockRef.from_array(out_dir / f"{tag}_zt.f32", lt)
    del lt
    return ref_a, ref_b, ref_t


# ============================================================================
# Step 2: Strict 5-Fold CV Feature Ablation Verification on `fold_5`
# ============================================================================
def run_ablation_study(cache: DiskCacheView, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = cache.y
    fold_5 = cache.fold_5
    ftmp = cache.cache_dir / "fold_work"
    ftmp.mkdir(parents=True, exist_ok=True)
    scratch_bin = ftmp / "X_ablate.bin"

    cand_names = [
        "B0_glm_gen_seed0",
        "B1_glm_cnt_seed0",
        "S1_bag4_glm_cnt",
        "S2_bag4_plus_gtest_ex45",
        "S3_bag4_plus_row_rarity_ratio",
        "S4_bag4_plus_flagpat_tzfmt",
        "S5_bag4_surgical_combo",
        "S6_bag4_combo_plus_s5val",
    ]
    oofs: dict[str, np.ndarray] = {k: np.zeros(NTR, dtype=np.float64) for k in cand_names}
    gtest_counts_ex45: list[int] = []
    gtest_sample_names: list[str] = []

    log("=== STARTING SURGICAL 5-FOLD GLM INNOVATION ABLATION ON CANONICAL fold_5 ===")
    for f in range(N_FOLDS):
        tf = time.time()
        a = np.flatnonzero(fold_5 != f)
        b = np.flatnonzero(fold_5 == f)
        ya = y[a]

        Ba, Bb, _ = cache.write_cached_matrix_slices(ftmp, "base", "BASE_GLM.npy", a, b, normalize=False)
        RIa, RIb, _ = cache.write_cached_matrix_slices(ftmp, "ri_norm", "ROW_INNOV.npy", a, b, normalize=True)
        LCa_std, LCb_std, _ = cache.write_kcnt_or_logc_blocks(
            ftmp, "lc_std", cache.cols_std_dir, cache.ncat_std, a, b, list(range(92)), standardized_log=True
        )

        def eval_fold_glm(blocks_a: list[BlockLike], blocks_b: list[BlockLike], tag_m: str = "") -> np.ndarray:
            t_m = time.time()
            nr, nc = write_blocks_to_binary(scratch_bin, blocks_a)
            clf = ChunkedNewtonCholeskyGLM(C=0.3, tol=1e-7, max_iter=200).fit_from_binary(scratch_bin, nr, nc, ya)
            pred_b = clf.decision_function_blocks(blocks_b)
            if f == 0 and tag_m:
                log(
                    f"  [f0 {tag_m}] cols={nc}, it={clf.n_iter_}, dt={time.time()-t_m:.1f}s, "
                    f"auc={roc_auc_score(y[b], pred_b):.6f}"
                )
            return pred_b

        # 1) Seed-0 baselines (`B0_glm_gen_seed0`, `B1_glm_cnt_seed0`)
        Ea_s0, Eb_s0, Et_s0 = te_fold_bagged(a, b, cache.cols_std_dir, y, cache.ncat_std, smooth=20.0, seeds=(0,))
        Za_e0, Zb_e0, _ = standardize_logit_to_disk(ftmp, "e0", Ea_s0, Eb_s0, Et_s0[:1])
        del Ea_s0, Eb_s0, Et_s0
        grps, mkvs = cache.load_groups_markov()
        Ga_s0, Gb_s0, Gt_s0 = gen_fold_bagged(a, b, y, grps, mkvs, seeds=(0,))
        Za_g0, Zb_g0, _ = standardize_logit_to_disk(ftmp, "g0", Ga_s0, Gb_s0, Gt_s0[:1])
        del Ga_s0, Gb_s0, Gt_s0
        Ga_b4, Gb_b4, Gt_b4 = gen_fold_bagged(a, b, y, grps, mkvs, seeds=BAG_SEEDS)
        Za_g4, Zb_g4, _ = standardize_logit_to_disk(ftmp, "g4", Ga_b4, Gb_b4, Gt_b4[:1])
        del Ga_b4, Gb_b4, Gt_b4, grps, mkvs
        MEM.check(f"ablate_f{f}_seed0")

        oofs["B0_glm_gen_seed0"][b] = eval_fold_glm([Za_e0, Za_g0, Ba], [Zb_e0, Zb_g0, Bb], "B0_glm_gen")
        oofs["B1_glm_cnt_seed0"][b] = eval_fold_glm([Za_e0, Za_g0, Ba, LCa_std], [Zb_e0, Zb_g0, Bb, LCa_std and LCb_std], "B1_glm_cnt")

        # 2) S1: 4-Seed Encoder Bagging (`seeds=(0,1,2,3)`)
        Ea_b4, Eb_b4, Et_b4 = te_fold_bagged(a, b, cache.cols_std_dir, y, cache.ncat_std, smooth=20.0, seeds=BAG_SEEDS)
        Za_e4, Zb_e4, _ = standardize_logit_to_disk(ftmp, "e4", Ea_b4, Eb_b4, Et_b4[:1])
        del Ea_b4, Eb_b4, Et_b4
        MEM.check(f"ablate_f{f}_bag4")

        oofs["S1_bag4_glm_cnt"][b] = eval_fold_glm([Za_e4, Za_g4, Ba, LCa_std], [Zb_e4, Zb_g4, Bb, LCb_std], "S1_bag4")

        # 3) S2: Strictly Fold-Inside High-Confidence Deviance G-test (`G - 1.5*df > 45.0`, smooth=35.0, no noisy logc dupes!)
        d_pool, f_pool = cache.load_disc_and_float_pools()
        Ja45, Jb45, Jt45, _, jnames45 = discover_fold_inside_interactions(
            a, b, y, d_pool, f_pool, cache.excluded_pairs,
            g_mult=1.5, min_excess=45.0, max_pairs=6, smooth=35.0, seeds=BAG_SEEDS,
        )
        del d_pool, f_pool
        gtest_counts_ex45.append(len(jnames45))
        if f == 0:
            gtest_sample_names = jnames45
        Zja45, Zjb45, _ = standardize_logit_to_disk(ftmp, "j45", Ja45, Jb45, Jt45[:1])
        del Ja45, Jb45, Jt45

        oofs["S2_bag4_plus_gtest_ex45"][b] = eval_fold_glm(
            [Za_e4, Za_g4, Zja45, Ba, LCa_std],
            [Zb_e4, Zb_g4, Zjb45, Bb, LCb_std],
            "S2_gtest45",
        )

        # 4) S3: Clean Row-Rarity Density + Continuous Domain Ratios (`9` compact features, zero cat-cross overfit)
        oofs["S3_bag4_plus_row_rarity_ratio"][b] = eval_fold_glm(
            [Za_e4, Za_g4, Ba, LCa_std, RIa],
            [Zb_e4, Zb_g4, Bb, LCb_std, RIb],
            "S3_rarity",
        )

        # 5) S4: Clean 64-State flag_pattern + 6 Trailing-Zero Format TEs (`cols_fmt` [0, 7..12], 7 compact TEs, no collinear logc!)
        fmt7_idx = [0, 7, 8, 9, 10, 11, 12]
        Fa7, Fb7, Ft7 = te_fold_bagged(
            a, b, cache.cols_fmt_dir, y, cache.ncat_fmt, smooth=20.0, seeds=BAG_SEEDS, col_indices=fmt7_idx
        )
        Zfa7, Zfb7, _ = standardize_logit_to_disk(ftmp, "f7", Fa7, Fb7, Ft7[:1])
        del Fa7, Fb7, Ft7

        oofs["S4_bag4_plus_flagpat_tzfmt"][b] = eval_fold_glm(
            [Za_e4, Za_g4, Zfa7, Ba, LCa_std],
            [Zb_e4, Zb_g4, Zfb7, Bb, LCb_std],
            "S4_flag_tz",
        )

        # 6) S5: Surgical Combination (`S1 + G-test(ex45) + Row-Rarity/Ratio + flag_pattern/tzfmt` = 260 cols -> fast Cython!)
        oofs["S5_bag4_surgical_combo"][b] = eval_fold_glm(
            [Za_e4, Za_g4, Zja45, Zfa7, Ba, LCa_std, RIa],
            [Zb_e4, Zb_g4, Zjb45, Zfb7, Bb, LCb_std, RIb],
            "S5_combo",
        )

        # 7) S6: S2 + Sharp Value TE (`smooth=5.0` on 6 FLOATS `v_` keys only, cols [0,1,3,6,8,11] = 6 cols!)
        float_v_idx = [FEATS.index(c) for c in FLOATS]
        Va5, Vb5, Vt5 = te_fold_bagged(
            a, b, cache.cols_std_dir, y, cache.ncat_std, smooth=5.0, seeds=BAG_SEEDS, col_indices=float_v_idx
        )
        Zva5, Zvb5, _ = standardize_logit_to_disk(ftmp, "v5f", Va5, Vb5, Vt5[:1])
        del Va5, Vb5, Vt5

        oofs["S6_bag4_combo_plus_s5val"][b] = eval_fold_glm(
            [Za_e4, Za_g4, Zja45, Zfa7, Zva5, Ba, LCa_std, RIa],
            [Zb_e4, Zb_g4, Zjb45, Zfb7, Zvb5, Bb, LCb_std, RIb],
            "S6_combo_s5",
        )

        MEM.check(f"ablate_f{f}_done")
        log(
            f"Ablation fold {f} ({time.time() - tf:.1f}s) | "
            f"B1={roc_auc_score(y[b], oofs['B1_glm_cnt_seed0'][b]):.6f} | "
            f"S2_gtest={roc_auc_score(y[b], oofs['S2_bag4_plus_gtest_ex45'][b]):.6f} | "
            f"S3_rar={roc_auc_score(y[b], oofs['S3_bag4_plus_row_rarity_ratio'][b]):.6f} | "
            f"S5_combo={roc_auc_score(y[b], oofs['S5_bag4_surgical_combo'][b]):.6f} | "
            f"S6_s5={roc_auc_score(y[b], oofs['S6_bag4_combo_plus_s5val'][b]):.6f}"
        )

    def stats_for(arr: np.ndarray) -> dict[str, Any]:
        f_aucs = [float(roc_auc_score(y[fold_5 == f], arr[fold_5 == f])) for f in range(N_FOLDS)]
        rl = vs.to_oof_rank_logit(arr, fold_5)
        return {
            "pooled_auc_raw": float(roc_auc_score(y, arr)),
            "pooled_auc_rl": float(roc_auc_score(y, rl)),
            "mean_fold_auc": float(np.mean(f_aucs)),
            "fold_aucs": f_aucs,
        }

    summary_rows: dict[str, Any] = {name: stats_for(oofs[name]) for name in cand_names}
    b1_folds = np.array(summary_rows["B1_glm_cnt_seed0"]["fold_aucs"])
    b1_mean = summary_rows["B1_glm_cnt_seed0"]["mean_fold_auc"]
    s1_folds = np.array(summary_rows["S1_bag4_glm_cnt"]["fold_aucs"])
    s1_mean = summary_rows["S1_bag4_glm_cnt"]["mean_fold_auc"]

    log("\n=== 5-FOLD SURGICAL ABLATION SUMMARY TABLE (Anchor: B1_glm_cnt_seed0) ===")
    for name in cand_names:
        st = summary_rows[name]
        f_arr = np.array(st["fold_aucs"])
        up_vs_b1 = int(np.sum(f_arr > b1_folds))
        delta_b1 = st["mean_fold_auc"] - b1_mean
        log(
            f"  {name:30s} | Pooled: {st['pooled_auc_raw']:.6f} (RL {st['pooled_auc_rl']:.6f}) | "
            f"MeanFold: {st['mean_fold_auc']:.6f} | vs glm_cnt: {delta_b1:+.6f} ({up_vs_b1}/5 folds)"
        )

    # Strict Selection Policy:
    # 1. Encoder Seed Bagging (`seeds 0,1,2,3`) is retained if >= B1 on GLM (variance reduction for trees & GLM).
    # 2. Each surgical block (`gtest_ex45`, `row_rarity_ratio`, `flagpat_tzfmt`, `s5_float_val`) is enabled
    #    for GLM ONLY if it improves >= 4/5 folds over `B1_glm_cnt_seed0` OR `S1_bag4_glm_cnt`!
    def passes_gate(cand_key: str) -> tuple[bool, float, int]:
        fa = np.array(summary_rows[cand_key]["fold_aucs"])
        mc = summary_rows[cand_key]["mean_fold_auc"]
        up_b1 = int(np.sum(fa > b1_folds))
        up_s1 = int(np.sum(fa > s1_folds))
        ok = (mc > b1_mean + 1e-6 and up_b1 >= 4) or (mc > s1_mean + 1e-6 and up_s1 >= 4)
        return ok, mc - b1_mean, max(up_b1, up_s1)

    ok_s2, g_s2, u_s2 = passes_gate("S2_bag4_plus_gtest_ex45")
    ok_s3, g_s3, u_s3 = passes_gate("S3_bag4_plus_row_rarity_ratio")
    ok_s4, g_s4, u_s4 = passes_gate("S4_bag4_plus_flagpat_tzfmt")
    ok_s5, g_s5, u_s5 = passes_gate("S5_bag4_surgical_combo")
    ok_s6, g_s6, u_s6 = passes_gate("S6_bag4_combo_plus_s5val")

    # Pick the single highest-CV candidate among all candidates passing `>= 4/5` folds vs B1_glm_cnt_seed0!
    valid_winners: list[tuple[float, str, dict[str, Any]]] = []
    # Always include S1_bag4 as safe baseline if >= B1
    s1_flags = {
        "use_seed_bagging": bool(s1_mean >= b1_mean - 1e-6),
        "gtest_mode": "none",
        "use_row_rarity_domain": False,
        "use_fmt_tz_flagpattern": False,
        "use_sharp_val_s5": False,
        "tree_use_innov": True,  # Trees also test/exploit non-linear rarity/format/gtest splits!
    }
    valid_winners.append((max(b1_mean, s1_mean), "S1_bag4_glm_cnt", s1_flags))

    cand_flag_map = {
        "S2_bag4_plus_gtest_ex45": {
            "use_seed_bagging": True, "gtest_mode": "excess45",
            "use_row_rarity_domain": False, "use_fmt_tz_flagpattern": False, "use_sharp_val_s5": False,
            "tree_use_innov": True,
        },
        "S3_bag4_plus_row_rarity_ratio": {
            "use_seed_bagging": True, "gtest_mode": "none",
            "use_row_rarity_domain": True, "use_fmt_tz_flagpattern": False, "use_sharp_val_s5": False,
            "tree_use_innov": True,
        },
        "S4_bag4_plus_flagpat_tzfmt": {
            "use_seed_bagging": True, "gtest_mode": "none",
            "use_row_rarity_domain": False, "use_fmt_tz_flagpattern": True, "use_sharp_val_s5": False,
            "tree_use_innov": True,
        },
        "S5_bag4_surgical_combo": {
            "use_seed_bagging": True, "gtest_mode": "excess45",
            "use_row_rarity_domain": True, "use_fmt_tz_flagpattern": True, "use_sharp_val_s5": False,
            "tree_use_innov": True,
        },
        "S6_bag4_combo_plus_s5val": {
            "use_seed_bagging": True, "gtest_mode": "excess45",
            "use_row_rarity_domain": True, "use_fmt_tz_flagpattern": True, "use_sharp_val_s5": True,
            "tree_use_innov": True,
        },
    }
    for ck, cf in cand_flag_map.items():
        ok_c, _, _ = passes_gate(ck)
        if ok_c:
            valid_winners.append((summary_rows[ck]["mean_fold_auc"], ck, cf))

    # Also check modular subset of ONLY the individual passing blocks (`ok_s2`, `ok_s3`, `ok_s4`) if >1 passed!
    n_indiv = sum([ok_s2, ok_s3, ok_s4])
    if n_indiv >= 1 and not ok_s5:
        # Individual winner(s) already in `valid_winners`; pick the maximum mean_fold_auc!
        pass

    valid_winners.sort(key=lambda t: t[0], reverse=True)
    best_mean, best_key, selected_flags = valid_winners[0]
    best_folds = np.array(summary_rows[best_key]["fold_aucs"])

    report: dict[str, Any] = {
        "anchor_glm_cnt_seed0": summary_rows["B1_glm_cnt_seed0"],
        "candidates": summary_rows,
        "gate_checks": {
            "S2_gtest_ex45": {"passed_4of5": ok_s2, "gain_vs_b1": g_s2, "folds_up": u_s2},
            "S3_row_rarity_ratio": {"passed_4of5": ok_s3, "gain_vs_b1": g_s3, "folds_up": u_s3},
            "S4_flagpat_tzfmt": {"passed_4of5": ok_s4, "gain_vs_b1": g_s4, "folds_up": u_s4},
            "S5_surgical_combo": {"passed_4of5": ok_s5, "gain_vs_b1": g_s5, "folds_up": u_s5},
            "S6_combo_plus_s5val": {"passed_4of5": ok_s6, "gain_vs_b1": g_s6, "folds_up": u_s6},
        },
        "selected_flags": selected_flags,
        "winning_key": best_key,
        "winning_mean_fold_auc": best_mean,
        "lift_over_glm_cnt_seed0": best_mean - b1_mean,
        "folds_up_over_glm_cnt_seed0": int(np.sum(best_folds > b1_folds)),
        "gtest_counts_ex45": gtest_counts_ex45,
        "gtest_fold0_pairs": gtest_sample_names,
        "peak_rss_mb": round(MEM.peak_rss_mb, 2),
    }

    shutil.rmtree(ftmp, ignore_errors=True)
    log(f"Selected CV-Verified Innovation Flags ({best_key}): {json.dumps(selected_flags)}")
    (out_dir / "ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ============================================================================
# Step 3: Sovereign Model Training + 1.25x 700k Refits + Audit Saving
# ============================================================================
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save_sovereign_member(
    name: str,
    oof: np.ndarray,
    foldavg_test: np.ndarray,
    refit_test: np.ndarray,
    best_its: list[int],
    refit_it: int,
    runtime_sec: float,
    y: np.ndarray,
    fold_5: np.ndarray,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    r_fold = (rankdata(foldavg_test, method="average") - 0.5) / NTE
    r_refit = (rankdata(refit_test, method="average") - 0.5) / NTE
    test_pred = (0.5 * r_fold + 0.5 * r_refit).astype(np.float32)
    oof_f32 = oof.astype(np.float32)

    oof_path = out_dir / f"{name}_oof.npy"
    test_path = out_dir / f"{name}_test.npy"
    np.save(oof_path, oof_f32)
    np.save(test_path, test_pred)

    fold_aucs = [float(roc_auc_score(y[fold_5 == f], oof_f32[fold_5 == f])) for f in range(N_FOLDS)]
    pooled_raw = float(roc_auc_score(y, oof_f32))
    oof_rl = vs.to_oof_rank_logit(oof_f32, fold_5)
    pooled_rl = float(roc_auc_score(y, oof_rl))
    sp_fr = float(spearmanr(foldavg_test, refit_test).statistic)

    manifest = {
        "model_name": name,
        "pooled_auc_raw": round(pooled_raw, 7),
        "pooled_auc_rl": round(pooled_rl, 7),
        "mean_fold_auc": round(float(np.mean(fold_aucs)), 7),
        "fold_aucs": [round(x, 7) for x in fold_aucs],
        "best_iterations": [int(x) for x in best_its],
        "refit_iteration": int(refit_it),
        "foldavg_vs_refit_spearman": round(sp_fr, 6),
        "ks_oof_rl_vs_test_rl": round(float(ks_2samp(oof_rl, vs.to_test_rank_logit(test_pred)).statistic), 6),
        "runtime_sec": round(runtime_sec, 2),
        "peak_rss_mb": round(MEM.peak_rss_mb, 2),
        "oof_file": oof_path.name,
        "test_file": test_path.name,
        "sha256_oof": _sha256(oof_path),
        "sha256_test": _sha256(test_path),
        "oof_shape": list(oof_f32.shape),
        "test_shape": list(test_pred.shape),
    }
    (out_dir / f"manifest_{name}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(
        f"SAVED {name:26s} | Pooled Raw: {pooled_raw:.6f} | Pooled RL: {pooled_rl:.6f} | "
        f"MeanFold: {np.mean(fold_aucs):.6f} | Folds: {[round(x, 5) for x in fold_aucs]} | "
        f"Refit sp={sp_fr:.5f} (it={refit_it})"
    )
    return manifest


def prepare_fold_disk_bundle(
    f_tag: str,
    a: np.ndarray,
    b: np.ndarray,
    cache: DiskCacheView,
    flags: dict[str, Any],
    work_dir: Path,
    include_s100: bool = False,
    for_glm: bool = False,
    seeds_override: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """
    Computes and flushes every fold feature block immediately to `DiskBlockRef`s inside
    `work_dir` so active heap RAM stays `< 580 MB` even on the 700,000-row refit!
    `seeds_override=(s,)` preserves exact 1-seed inner-OOF holdout variance for residual GBDTs!
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    y = cache.y
    seeds = seeds_override if seeds_override is not None else (BAG_SEEDS if flags.get("use_seed_bagging", True) else (0,))
    bnd: dict[str, Any] = {}

    if not include_s100 or for_glm or True:
        Ea20, Eb20, Et20 = te_fold_bagged(a, b, cache.cols_std_dir, y, cache.ncat_std, smooth=20.0, seeds=seeds)
        if for_glm:
            bnd["Ze20_a"], bnd["Ze20_b"], bnd["Ze20_t"] = standardize_logit_to_disk(work_dir, "e20", Ea20, Eb20, Et20)
        else:
            bnd["Ea20"] = DiskBlockRef.from_array(work_dir / "ea20.f32", Ea20)
            bnd["Eb20"] = DiskBlockRef.from_array(work_dir / "eb20.f32", Eb20)
            bnd["Et20"] = DiskBlockRef.from_array(work_dir / "et20.f32", Et20)
            # Also save Ze20 for on-the-fly 1-seed GLM base_margin computation if requested
            bnd["Ze20_a"], bnd["Ze20_b"], bnd["Ze20_t"] = standardize_logit_to_disk(work_dir, "e20", Ea20, Eb20, Et20)
        del Ea20, Eb20, Et20
        MEM.check(f"prep_{f_tag}_ea20")

    grps, mkvs = cache.load_groups_markov()
    Ga, Gb, Gt = gen_fold_bagged(a, b, y, grps, mkvs, seeds=seeds)
    del grps, mkvs
    bnd["Zg_a"], bnd["Zg_b"], bnd["Zg_t"] = standardize_logit_to_disk(work_dir, "gen", Ga, Gb, Gt)
    del Ga, Gb, Gt

    if include_s100:
        Ea100, Eb100, Et100 = te_fold_bagged(
            a, b, cache.cols_std_dir, y, cache.ncat_std, smooth=100.0, seeds=seeds, col_indices=list(range(84))
        )
        bnd["Ea100"] = DiskBlockRef.from_array(work_dir / "ea100.f32", Ea100)
        bnd["Eb100"] = DiskBlockRef.from_array(work_dir / "eb100.f32", Eb100)
        bnd["Et100"] = DiskBlockRef.from_array(work_dir / "et100.f32", Et100)
        del Ea100, Eb100, Et100
        MEM.check(f"prep_{f_tag}_ea100")

    fmt_indices: list[int] = []
    if flags.get("use_fmt_tz_flagpattern", False) or (not for_glm and flags.get("tree_use_innov", False)):
        fmt_indices.extend([0, 7, 8, 9, 10, 11, 12] if for_glm else list(range(15)))
    elif flags.get("use_row_rarity_domain", False) and not for_glm:
        fmt_indices.extend([13, 14])

    if fmt_indices:
        Fa, Fb, Ft = te_fold_bagged(
            a, b, cache.cols_fmt_dir, y, cache.ncat_fmt, smooth=20.0, seeds=seeds, col_indices=fmt_indices
        )
        if for_glm:
            bnd["Zf_a"], bnd["Zf_b"], bnd["Zf_t"] = standardize_logit_to_disk(work_dir, "fmt", Fa, Fb, Ft)
        else:
            bnd["Fa"] = DiskBlockRef.from_array(work_dir / "fa.f32", Fa)
            bnd["Fb"] = DiskBlockRef.from_array(work_dir / "fb.f32", Fb)
            bnd["Ft"] = DiskBlockRef.from_array(work_dir / "ft.f32", Ft)
        del Fa, Fb, Ft
        bnd["fmt_indices"] = fmt_indices

    g_mode = flags.get("gtest_mode", "none")
    if g_mode == "none" and (not for_glm and flags.get("tree_use_innov", False)):
        g_mode = "excess45"
    if g_mode in ("excess45", "excess10", "all15"):
        min_ex = 45.0 if g_mode == "excess45" else (10.0 if g_mode == "excess10" else 0.0)
        max_p = 6 if g_mode == "excess45" else (10 if g_mode == "excess10" else 20)
        sm_g = 35.0 if g_mode == "excess45" else 50.0
        d_pool, f_pool = cache.load_disc_and_float_pools()
        Ja, Jb, Jt, JK, jnames = discover_fold_inside_interactions(
            a, b, y, d_pool, f_pool, cache.excluded_pairs,
            g_mult=1.5, min_excess=min_ex, max_pairs=max_p, smooth=sm_g, seeds=seeds,
        )
        del d_pool, f_pool
        if Ja.shape[1] > 0:
            if for_glm:
                bnd["Zj_a"], bnd["Zj_b"], bnd["Zj_t"] = standardize_logit_to_disk(work_dir, "gt", Ja, Jb, Jt)
            else:
                bnd["Ja"] = DiskBlockRef.from_array(work_dir / "ja.f32", Ja)
                bnd["Jb"] = DiskBlockRef.from_array(work_dir / "jb.f32", Jb)
                bnd["Jt"] = DiskBlockRef.from_array(work_dir / "jt.f32", Jt)
                bnd["JK_a"] = DiskBlockRef.from_array(work_dir / "jka.f32", JK[a])
                bnd["JK_b"] = DiskBlockRef.from_array(work_dir / "jkb.f32", JK[b] if len(b) else np.empty((0, JK.shape[1]), np.float32))
                bnd["JK_t"] = DiskBlockRef.from_array(work_dir / "jkt.f32", JK[NTR:])
        del Ja, Jb, Jt, JK
        bnd["jnames"] = jnames

    if flags.get("use_sharp_val_s5", False):
        float_v_idx = [FEATS.index(c) for c in FLOATS]
        Va5, Vb5, Vt5 = te_fold_bagged(
            a, b, cache.cols_std_dir, y, cache.ncat_std, smooth=5.0, seeds=seeds, col_indices=float_v_idx
        )
        if for_glm:
            bnd["Zv5_a"], bnd["Zv5_b"], bnd["Zv5_t"] = standardize_logit_to_disk(work_dir, "v5", Va5, Vb5, Vt5)
        else:
            bnd["Va5"] = DiskBlockRef.from_array(work_dir / "va5.f32", Va5)
            bnd["Vb5"] = DiskBlockRef.from_array(work_dir / "vb5.f32", Vb5)
            bnd["Vt5"] = DiskBlockRef.from_array(work_dir / "vt5.f32", Vt5)
        del Va5, Vb5, Vt5

    MEM.check(f"prep_{f_tag}_complete")
    return bnd


def fit_sovereign_glms_and_cache_margins(
    cache: DiskCacheView,
    flags: dict[str, Any],
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    y = cache.y
    fold_5 = cache.fold_5
    margin_dir = cache.cache_dir / "glm_margins"
    margin_dir.mkdir(parents=True, exist_ok=True)
    work_dir = cache.cache_dir / "glm_work"
    scratch_bin = cache.cache_dir / "X_glm_stream.bin"

    oof_gen = np.zeros(NTR, dtype=np.float64)
    foldavg_gen = np.zeros(NTE, dtype=np.float64)
    its_gen: list[int] = []

    oof_inn = np.zeros(NTR, dtype=np.float64)
    foldavg_inn = np.zeros(NTE, dtype=np.float64)
    its_inn: list[int] = []

    refit_gen = np.zeros(NTE, dtype=np.float64)
    refit_inn = np.zeros(NTE, dtype=np.float64)
    refit_it_gen = 200
    refit_it_inn = 200

    t_start = time.time()
    all_splits: list[tuple[str, np.ndarray, np.ndarray]] = [
        (str(f), np.flatnonzero(fold_5 != f), np.flatnonzero(fold_5 == f)) for f in range(N_FOLDS)
    ] + [("all", np.arange(NTR, dtype=np.int64), np.empty(0, dtype=np.int64))]

    log("=== TRAINING SOVEREIGN GLMs (`sov_glm_gen` & `sov_glm_innov`) + 700K REFITS ===")
    for f_tag, a, b in all_splits:
        tf = time.time()
        ya = y[a]
        shutil.rmtree(work_dir, ignore_errors=True)
        bnd = prepare_fold_disk_bundle(f_tag, a, b, cache, flags, work_dir, include_s100=False, for_glm=True)

        Ba, Bb, Bt = cache.write_cached_matrix_slices(work_dir, "base", "BASE_GLM.npy", a, b, normalize=False)

        # 1. `sov_glm_gen`
        nr_g, nc_g = write_blocks_to_binary(scratch_bin, [bnd["Ze20_a"], bnd["Zg_a"], Ba])
        clf_gen = ChunkedNewtonCholeskyGLM(C=0.3, tol=1e-7, max_iter=200).fit_from_binary(scratch_bin, nr_g, nc_g, ya)
        za_g = clf_gen.decision_function_binary(scratch_bin, nr_g, nc_g)
        zb_g = clf_gen.decision_function_blocks([bnd["Ze20_b"], bnd["Zg_b"], Bb]) if len(b) else np.empty(0, np.float64)
        zt_g = clf_gen.decision_function_blocks([bnd["Ze20_t"], bnd["Zg_t"], Bt])

        np.save(margin_dir / f"za_gen_{f_tag}.npy", za_g.astype(np.float32))
        if len(b):
            np.save(margin_dir / f"zb_gen_{f_tag}.npy", zb_g.astype(np.float32))
            oof_gen[b] = zb_g
            foldavg_gen += zt_g / N_FOLDS
            its_gen.append(clf_gen.n_iter_)
        else:
            refit_gen = zt_g
            refit_it_gen = clf_gen.n_iter_
        np.save(margin_dir / f"zt_gen_{f_tag}.npy", zt_g.astype(np.float32))
        del clf_gen, za_g, zb_g, zt_g

        # 2. `sov_glm_innov`
        LCa_std, LCb_std, LCt_std = cache.write_kcnt_or_logc_blocks(
            work_dir, "lc_std", cache.cols_std_dir, cache.ncat_std, a, b, list(range(92)), standardized_log=True
        )
        ba_inn: list[BlockLike] = [bnd["Ze20_a"], bnd["Zg_a"]]
        bb_inn: list[BlockLike] = [bnd["Ze20_b"], bnd["Zg_b"]]
        bt_inn: list[BlockLike] = [bnd["Ze20_t"], bnd["Zg_t"]]

        for k_prefix in ("Zf", "Zj", "Zv5"):
            if f"{k_prefix}_a" in bnd:
                ba_inn.append(bnd[f"{k_prefix}_a"])
                bb_inn.append(bnd[f"{k_prefix}_b"])
                bt_inn.append(bnd[f"{k_prefix}_t"])

        ba_inn.extend([Ba, LCa_std])
        bb_inn.extend([Bb, LCb_std])
        bt_inn.extend([Bt, LCt_std])

        if flags.get("use_row_rarity_domain", False):
            RIa, RIb, RIt = cache.write_cached_matrix_slices(work_dir, "ri_norm", "ROW_INNOV.npy", a, b, normalize=True)
            ba_inn.append(RIa)
            bb_inn.append(RIb)
            bt_inn.append(RIt)

        nr_i, nc_i = write_blocks_to_binary(scratch_bin, ba_inn)
        clf_inn = ChunkedNewtonCholeskyGLM(C=0.3, tol=1e-7, max_iter=200).fit_from_binary(scratch_bin, nr_i, nc_i, ya)
        za_i = clf_inn.decision_function_binary(scratch_bin, nr_i, nc_i)
        zb_i = clf_inn.decision_function_blocks(bb_inn) if len(b) else np.empty(0, np.float64)
        zt_i = clf_inn.decision_function_blocks(bt_inn)

        np.save(margin_dir / f"za_inn_{f_tag}.npy", za_i.astype(np.float32))
        if len(b):
            np.save(margin_dir / f"zb_inn_{f_tag}.npy", zb_i.astype(np.float32))
            oof_inn[b] = zb_i
            foldavg_inn += zt_i / N_FOLDS
            its_inn.append(clf_inn.n_iter_)
            log(
                f"GLM fold {f_tag} ({time.time() - tf:.1f}s, {nc_i} cols) | "
                f"sov_glm_gen={roc_auc_score(y[b], oof_gen[b]):.6f} | "
                f"sov_glm_innov={roc_auc_score(y[b], oof_inn[b]):.6f}"
            )
        else:
            refit_inn = zt_i
            refit_it_inn = clf_inn.n_iter_
            log(f"GLM 700k refit ({time.time() - tf:.1f}s, {nc_i} cols) complete.")
        np.save(margin_dir / f"zt_inn_{f_tag}.npy", zt_i.astype(np.float32))

        del bnd, clf_inn, za_i, zb_i, zt_i, Ba, Bb, Bt
        shutil.rmtree(work_dir, ignore_errors=True)
        MEM.check(f"glm_split_{f_tag}")

    if scratch_bin.is_file():
        scratch_bin.unlink()

    dt_total = time.time() - t_start
    m_gen = save_sovereign_member(
        "sov_glm_gen", oof_gen, foldavg_gen, refit_gen, its_gen, refit_it_gen, dt_total * 0.45, y, fold_5, out_dir
    )
    m_inn = save_sovereign_member(
        "sov_glm_innov", oof_inn, foldavg_inn, refit_inn, its_inn, refit_it_inn, dt_total * 0.55, y, fold_5, out_dir
    )
    return {"sov_glm_gen": m_gen, "sov_glm_innov": m_inn}


def assemble_tree_disk_blocks(
    a: np.ndarray,
    b: np.ndarray,
    bnd: dict[str, Any],
    cache: DiskCacheView,
    flags: dict[str, Any],
    work_dir: Path,
    view_kind: str,
) -> tuple[list[BlockLike], list[BlockLike], list[BlockLike]]:
    Ra, Rb, Rt = cache.write_cached_matrix_slices(work_dir, "rawv", "RAWV.npy", a, b, normalize=False)

    if view_kind == "digits_s100_only":
        Ka84, Kb84, Kt84 = cache.write_kcnt_or_logc_blocks(
            work_dir, "kc84", cache.cols_std_dir, cache.ncat_std, a, b, list(range(84)), standardized_log=False
        )
        ba: list[BlockLike] = [Ra, bnd["Ea100"], Ka84]
        bb: list[BlockLike] = [Rb, bnd["Eb100"], Kb84]
        bt: list[BlockLike] = [Rt, bnd["Et100"], Kt84]
        if flags.get("use_fmt_tz_flagpattern", False) and "fmt_indices" in bnd:
            idx13 = [i for i in bnd["fmt_indices"] if i < 13]
            if idx13:
                Fa13, Fb13, Ft13 = te_fold_bagged(
                    a, b, cache.cols_fmt_dir, cache.y, cache.ncat_fmt, smooth=100.0,
                    seeds=BAG_SEEDS if flags.get("use_seed_bagging", True) else (0,), col_indices=idx13,
                )
                r_fa13 = DiskBlockRef.from_array(work_dir / "fa13_s100.f32", Fa13)
                r_fb13 = DiskBlockRef.from_array(work_dir / "fb13_s100.f32", Fb13)
                r_ft13 = DiskBlockRef.from_array(work_dir / "ft13_s100.f32", Ft13)
                del Fa13, Fb13, Ft13
                Kf13_a, Kf13_b, Kf13_t = cache.write_kcnt_or_logc_blocks(
                    work_dir, "kcf13", cache.cols_fmt_dir, cache.ncat_fmt, a, b, idx13, standardized_log=False
                )
                ba.extend([r_fa13, Kf13_a])
                bb.extend([r_fb13, Kf13_b])
                bt.extend([r_ft13, Kf13_t])
        return ba, bb, bt

    Ka92, Kb92, Kt92 = cache.write_kcnt_or_logc_blocks(
        work_dir, "kc92", cache.cols_std_dir, cache.ncat_std, a, b, list(range(92)), standardized_log=False
    )
    ba = [Ra, bnd["Ea20"], Ka92]
    bb = [Rb, bnd["Eb20"], Kb92]
    bt = [Rt, bnd["Et20"], Kt92]

    if view_kind == "gen":
        return ba, bb, bt

    if "Fa" in bnd:
        Kf_a, Kf_b, Kf_t = cache.write_kcnt_or_logc_blocks(
            work_dir, "kcf", cache.cols_fmt_dir, cache.ncat_fmt, a, b, bnd["fmt_indices"], standardized_log=False
        )
        ba.extend([bnd["Fa"], Kf_a])
        bb.extend([bnd["Fb"], Kf_b])
        bt.extend([bnd["Ft"], Kf_t])

    if "Ja" in bnd:
        ba.extend([bnd["Ja"], bnd["JK_a"]])
        bb.extend([bnd["Jb"], bnd["JK_b"]])
        bt.extend([bnd["Jt"], bnd["JK_t"]])

    if "Va5" in bnd:
        ba.append(bnd["Va5"])
        bb.append(bnd["Vb5"])
        bt.append(bnd["Vt5"])

    if flags.get("use_row_rarity_domain", False) or flags.get("tree_use_innov", False):
        RIa, RIb, RIt = cache.write_cached_matrix_slices(work_dir, "ri_raw", "ROW_INNOV.npy", a, b, normalize=False)
        ba.append(RIa)
        bb.append(RIb)
        bt.append(RIt)

    if view_kind == "innov_s100" and "Ea100" in bnd:
        ba.append(bnd["Ea100"])
        bb.append(bnd["Eb100"])
        bt.append(bnd["Et100"])

    return ba, bb, bt


def _fit_1seed_glm_margins_from_bundle(
    bnd: dict[str, Any],
    cache: DiskCacheView,
    a: np.ndarray,
    b: np.ndarray,
    work_dir: Path,
    glm_tag: str,  # 'gen' | 'inn'
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits exact 1-seed `glm_gen` or `glm_cnt/innov` matching the 1-seed `Ea_s` in `bnd`!
    Eliminates the -0.00033 pre-averaging variance collapse on residual GBDT boosters!
    """
    ya = cache.y[a]
    Ba, Bb, Bt = cache.write_cached_matrix_slices(work_dir, "m_base", "BASE_GLM.npy", a, b, normalize=False)
    sbin = work_dir / "X_1s_glm.bin"
    if glm_tag == "gen":
        ba: list[BlockLike] = [bnd["Ze20_a"], bnd["Zg_a"], Ba]
        bb: list[BlockLike] = [bnd["Ze20_b"], bnd["Zg_b"], Bb]
        bt: list[BlockLike] = [bnd["Ze20_t"], bnd["Zg_t"], Bt]
    else:
        LCa, LCb, LCt = cache.write_kcnt_or_logc_blocks(
            work_dir, "m_lc", cache.cols_std_dir, cache.ncat_std, a, b, list(range(92)), standardized_log=True
        )
        ba = [bnd["Ze20_a"], bnd["Zg_a"], Ba, LCa]
        bb = [bnd["Ze20_b"], bnd["Zg_b"], Bb, LCb]
        bt = [bnd["Ze20_t"], bnd["Zg_t"], Bt, LCt]

    nr, nc = write_blocks_to_binary(sbin, ba)
    clf = ChunkedNewtonCholeskyGLM(C=0.3, tol=1e-7, max_iter=200).fit_from_binary(sbin, nr, nc, ya)
    za = clf.decision_function_binary(sbin, nr, nc)
    zb = clf.decision_function_blocks(bb) if len(b) else np.empty(0, dtype=np.float64)
    zt = clf.decision_function_blocks(bt)
    if sbin.is_file():
        sbin.unlink()
    return za, zb, zt


def run_lgb_member(
    name: str,
    cache: DiskCacheView,
    flags: dict[str, Any],
    view_kind: str,
    glm_tag: str | None,
    num_leaves: int,
    learning_rate: float,
    encoder_seeds: tuple[int, ...] = (0,),
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """
    Trains LightGBM member using TRUE per-seed `(Ea_s -> za_s -> Booster_s)` residual boosting!
    When `len(encoder_seeds) > 1` (e.g. `(0, 1)`), performs genuine Encoder+Model Seed Bagging
    by rank-averaging OOF (within fold), fold-avg Test, and 700k Refit Test across seeds!
    """
    t0 = time.time()
    y = cache.y
    fold_5 = cache.fold_5
    cat_idx = cache.meta["cat_idx_rawv"]
    work_dir = cache.cache_dir / "tree_work"
    bin_tr = cache.cache_dir / "X_lgb_tr.bin"
    bin_va = cache.cache_dir / "X_lgb_va.bin"
    need_s100 = view_kind in ("innov_s100", "digits_s100_only")

    seed_oofs: list[np.ndarray] = []
    seed_foldavgs: list[np.ndarray] = []
    seed_refits: list[np.ndarray] = []
    all_best_its: list[int] = []
    last_refit_it = 0

    log(
        f"=== TRAINING LightGBM `{name}` (leaves={num_leaves}, lr={learning_rate}, "
        f"view={view_kind}, base={glm_tag}, bag_seeds={encoder_seeds}) ==="
    )

    for s_enc in encoder_seeds:
        oof_s = np.zeros(NTR, dtype=np.float64)
        foldavg_s = np.zeros(NTE, dtype=np.float64)
        best_its_s: list[int] = []

        base_params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "reg_lambda": 1.0,
            "max_bin": 255,
            "verbose": -1,
            "n_jobs": N_JOBS,
            "num_threads": N_JOBS,
            "seed": 42 + int(s_enc) * 101,
        }

        for f in range(N_FOLDS):
            tf = time.time()
            a = np.flatnonzero(fold_5 != f)
            b = np.flatnonzero(fold_5 == f)
            ya = y[a].astype(np.float32)
            yb = y[b].astype(np.float32)

            shutil.rmtree(work_dir, ignore_errors=True)
            bnd = prepare_fold_disk_bundle(
                f"{f}_s{s_enc}", a, b, cache, flags, work_dir,
                include_s100=need_s100, for_glm=False, seeds_override=(int(s_enc),),
            )
            ba, bb, bt = assemble_tree_disk_blocks(a, b, bnd, cache, flags, work_dir, view_kind)

            if glm_tag is not None:
                za, zb, zt = _fit_1seed_glm_margins_from_bundle(bnd, cache, a, b, work_dir, glm_tag)
            else:
                za = zb = zt = None

            nr_a, nc_a = write_blocks_to_binary(bin_tr, ba)
            nr_b, nc_b = write_blocks_to_binary(bin_va, bb)
            del ba

            seq_tr = FastBinSequence(bin_tr, nr_a, nc_a)
            seq_va = FastBinSequence(bin_va, nr_b, nc_b)
            try:
                dtr = lgb.Dataset(
                    seq_tr, label=ya, init_score=za, categorical_feature=cat_idx, params=base_params, free_raw_data=True
                )
                dtr.construct()
                dva = lgb.Dataset(
                    seq_va, label=yb, init_score=zb, reference=dtr, categorical_feature=cat_idx, params=base_params, free_raw_data=True
                )
                dva.construct()
            finally:
                seq_tr.close()
                seq_va.close()
            MEM.check(f"{name}_s{s_enc}_f{f}_construct")

            bst = lgb.train(
                base_params,
                dtr,
                num_boost_round=20000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(300, verbose=False)],
            )
            it = int(bst.best_iteration)
            best_its_s.append(it)
            all_best_its.append(it)
            del dtr, dva
            gc.collect()

            if glm_tag is not None:
                assert zb is not None and zt is not None
                oof_s[b] = zb + predict_lgb_blocks(bst, bb, it, raw_score=True)
                foldavg_s += (zt + predict_lgb_blocks(bst, bt, it, raw_score=True)) / N_FOLDS
            else:
                oof_s[b] = predict_lgb_blocks(bst, bb, it, raw_score=False)
                foldavg_s += predict_lgb_blocks(bst, bt, it, raw_score=False) / N_FOLDS

            del bst, bb, bt, bnd
            shutil.rmtree(work_dir, ignore_errors=True)
            MEM.check(f"{name}_s{s_enc}_f{f}_done")
            log(
                f"  {name}[seed={s_enc}] fold {f} ({time.time() - tf:.1f}s, {nc_a} cols) | "
                f"AUC={roc_auc_score(y[b], oof_s[b]):.6f} ({it} trees)"
            )

        log(f"  {name}[seed={s_enc}] 5-Fold Pooled OOF AUC = {roc_auc_score(y, oof_s):.6f}")

        # 1.25x Full 700k Refit for this seed!
        refit_it = int(round(float(np.mean(best_its_s)) * 1.25))
        last_refit_it = refit_it
        tf_r = time.time()
        all_a = np.arange(NTR, dtype=np.int64)
        empty_b = np.empty(0, dtype=np.int64)
        shutil.rmtree(work_dir, ignore_errors=True)
        bnd_all = prepare_fold_disk_bundle(
            f"all_s{s_enc}", all_a, empty_b, cache, flags, work_dir,
            include_s100=need_s100, for_glm=False, seeds_override=(int(s_enc),),
        )
        ba_all, _, bt_all = assemble_tree_disk_blocks(all_a, empty_b, bnd_all, cache, flags, work_dir, view_kind)

        if glm_tag is not None:
            za_all, _, zt_all = _fit_1seed_glm_margins_from_bundle(bnd_all, cache, all_a, empty_b, work_dir, glm_tag)
        else:
            za_all = zt_all = None

        nr_all, nc_all = write_blocks_to_binary(bin_tr, ba_all)
        del ba_all

        seq_all = FastBinSequence(bin_tr, nr_all, nc_all)
        try:
            dtr_all = lgb.Dataset(
                seq_all, label=y.astype(np.float32), init_score=za_all, categorical_feature=cat_idx, params=base_params, free_raw_data=True
            )
            dtr_all.construct()
        finally:
            seq_all.close()
        MEM.check(f"{name}_s{s_enc}_refit700k_construct")

        bst_all = lgb.train(base_params, dtr_all, num_boost_round=refit_it)
        del dtr_all
        gc.collect()

        if glm_tag is not None:
            assert zt_all is not None
            refit_s = zt_all + predict_lgb_blocks(bst_all, bt_all, refit_it, raw_score=True)
        else:
            refit_s = predict_lgb_blocks(bst_all, bt_all, refit_it, raw_score=False)

        del bst_all, bt_all, bnd_all
        shutil.rmtree(work_dir, ignore_errors=True)
        for p in (bin_tr, bin_va):
            if p.is_file():
                p.unlink()
        MEM.check(f"{name}_s{s_enc}_refit700k_done")
        log(f"  {name}[seed={s_enc}] 700k refit ({time.time() - tf_r:.1f}s) finished with {refit_it} trees.")

        seed_oofs.append(oof_s)
        seed_foldavgs.append(foldavg_s)
        seed_refits.append(refit_s)

    if len(encoder_seeds) == 1:
        final_oof = seed_oofs[0]
        final_foldavg = seed_foldavgs[0]
        final_refit = seed_refits[0]
    else:
        # Within-outer-fold rank-logit average across seeds preserves calibration across folds!
        final_oof = np.mean([vs.to_oof_rank_logit(o, fold_5) for o in seed_oofs], axis=0)
        final_foldavg = np.mean([vs.to_test_rank_logit(fa) for fa in seed_foldavgs], axis=0)
        final_refit = np.mean([vs.to_test_rank_logit(rf) for rf in seed_refits], axis=0)

    return save_sovereign_member(
        name, final_oof, final_foldavg, final_refit, all_best_its, last_refit_it, time.time() - t0, y, fold_5, out_dir
    )


def run_xgb_member(
    name: str,
    cache: DiskCacheView,
    flags: dict[str, Any],
    view_kind: str,
    glm_tag: str,
    max_depth: int = 2,
    learning_rate: float = 0.02,
    encoder_seed: int = 0,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    t0 = time.time()
    y = cache.y
    fold_5 = cache.fold_5
    work_dir = cache.cache_dir / "tree_work"
    bin_tr = cache.cache_dir / "X_xgb_tr.bin"
    bin_va = cache.cache_dir / "X_xgb_va.bin"

    oof = np.zeros(NTR, dtype=np.float64)
    foldavg = np.zeros(NTE, dtype=np.float64)
    best_its: list[int] = []

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
        "subsample": 0.8,
        "colsample_bytree": 0.5,
        "min_child_weight": 5.0,
        "reg_lambda": 1.0,
        "max_bin": 256,
        "tree_method": "hist",
        "seed": 42 + int(encoder_seed) * 101,
        "nthread": N_JOBS,
    }

    log(
        f"=== TRAINING XGBoost `{name}` (max_depth={max_depth}, lr={learning_rate}, "
        f"view={view_kind}, base={glm_tag}, seed={encoder_seed}) ==="
    )
    for f in range(N_FOLDS):
        tf = time.time()
        a = np.flatnonzero(fold_5 != f)
        b = np.flatnonzero(fold_5 == f)
        ya = y[a].astype(np.float32)
        yb = y[b].astype(np.float32)

        shutil.rmtree(work_dir, ignore_errors=True)
        bnd = prepare_fold_disk_bundle(
            f"{f}_xgb_s{encoder_seed}", a, b, cache, flags, work_dir,
            include_s100=False, for_glm=False, seeds_override=(int(encoder_seed),),
        )
        ba, bb, bt = assemble_tree_disk_blocks(a, b, bnd, cache, flags, work_dir, view_kind)

        za64, zb64, zt64 = _fit_1seed_glm_margins_from_bundle(bnd, cache, a, b, work_dir, glm_tag)
        za = za64.astype(np.float32)
        zb = zb64.astype(np.float32)
        zt = zt64.astype(np.float32)
        del za64, zb64, zt64

        nr_a, nc_a = write_blocks_to_binary(bin_tr, ba)
        nr_b, nc_b = write_blocks_to_binary(bin_va, bb)
        del ba
        gc.collect()

        it_tr = FastBinDataIter(bin_tr, ya, za, nr_a, nc_a)
        it_va = FastBinDataIter(bin_va, yb, zb, nr_b, nc_b)
        try:
            dtr = xgb.QuantileDMatrix(it_tr, max_bin=256, nthread=N_JOBS)
            dva = xgb.QuantileDMatrix(it_va, ref=dtr, max_bin=256, nthread=N_JOBS)
        finally:
            it_tr.close()
            it_va.close()
        MEM.check(f"{name}_f{f}_qdm")

        bst = xgb.train(
            xgb_params,
            dtr,
            num_boost_round=20000,
            evals=[(dva, "val")],
            early_stopping_rounds=300,
            verbose_eval=False,
        )
        it = int(bst.best_iteration) + 1
        best_its.append(it)
        del dtr, dva
        gc.collect()

        oof[b] = predict_xgb_blocks(bst, bb, zb, it)
        foldavg += predict_xgb_blocks(bst, bt, zt, it) / N_FOLDS

        del bst, bb, bt, bnd
        shutil.rmtree(work_dir, ignore_errors=True)
        MEM.check(f"{name}_f{f}_done")
        log(f"  {name} fold {f} ({time.time() - tf:.1f}s, {nc_a} cols) | AUC={roc_auc_score(y[b], oof[b]):.6f} ({it} trees)")

    # 1.25x Full 700k Refit!
    refit_it = int(round(float(np.mean(best_its)) * 1.25))
    tf_r = time.time()
    all_a = np.arange(NTR, dtype=np.int64)
    empty_b = np.empty(0, dtype=np.int64)
    shutil.rmtree(work_dir, ignore_errors=True)
    bnd_all = prepare_fold_disk_bundle(
        f"all_xgb_s{encoder_seed}", all_a, empty_b, cache, flags, work_dir,
        include_s100=False, for_glm=False, seeds_override=(int(encoder_seed),),
    )
    ba_all, _, bt_all = assemble_tree_disk_blocks(all_a, empty_b, bnd_all, cache, flags, work_dir, view_kind)

    za_all64, _, zt_all64 = _fit_1seed_glm_margins_from_bundle(bnd_all, cache, all_a, empty_b, work_dir, glm_tag)
    za_all = za_all64.astype(np.float32)
    zt_all = zt_all64.astype(np.float32)
    del za_all64, zt_all64

    nr_all, nc_all = write_blocks_to_binary(bin_tr, ba_all)
    del ba_all
    gc.collect()

    it_all = FastBinDataIter(bin_tr, y.astype(np.float32), za_all, nr_all, nc_all)
    try:
        dtr_all = xgb.QuantileDMatrix(it_all, max_bin=256, nthread=N_JOBS)
    finally:
        it_all.close()
    MEM.check(f"{name}_refit700k_qdm")

    bst_all = xgb.train(xgb_params, dtr_all, num_boost_round=refit_it, verbose_eval=False)
    del dtr_all
    gc.collect()

    refit_pred = predict_xgb_blocks(bst_all, bt_all, zt_all, refit_it)
    del bst_all, bt_all, bnd_all
    shutil.rmtree(work_dir, ignore_errors=True)
    for p in (bin_tr, bin_va):
        if p.is_file():
            p.unlink()
    MEM.check(f"{name}_refit700k_done")
    log(f"  {name} 700k refit ({time.time() - tf_r:.1f}s) finished with {refit_it} trees.")

    return save_sovereign_member(name, oof, foldavg, refit_pred, best_its, refit_it, time.time() - t0, y, fold_5, out_dir)


def audit_all_sovereign_members(out_dir: Path = OUT_DIR) -> list[dict[str, Any]]:
    y, fold_5 = vs.load_ground_truth(FOLDS_PARQUET, TRAIN_PARQUET)

    ref_oof_rl = None
    ref_test_rl = None
    if REF_MLP_OOF.is_file() and REF_MLP_TEST.is_file():
        ref_oof_rl = vs.to_oof_rank_logit(np.load(REF_MLP_OOF), fold_5)
        ref_test_rl = vs.to_test_rank_logit(np.load(REF_MLP_TEST))
        log("Loaded clean Tier-1 anchor `megayak_realmlp_member` for Gate-3 Forensic OOF-vs-Test Parity.")

    oof_files = sorted(out_dir.glob("*_oof.npy"))
    if not oof_files:
        raise FileNotFoundError(f"No `*_oof.npy` files found in {out_dir}")

    reports: list[dict[str, Any]] = []
    oof_dict: dict[str, np.ndarray] = {}
    test_dict: dict[str, np.ndarray] = {}

    log("=== RUNNING validation_suite.audit_member ON ALL SOVEREIGN LOCAL PAIRS ===")
    for oof_p in oof_files:
        m_name = oof_p.name[: -len("_oof.npy")]
        test_p = out_dir / f"{m_name}_test.npy"
        oof_arr = np.load(oof_p)
        test_arr = np.load(test_p)
        res = vs.audit_member(
            name=m_name,
            oof=oof_arr,
            test=test_arr,
            y=y,
            folds=fold_5,
            ref_oof_rl=ref_oof_rl,
            ref_test_rl=ref_test_rl,
            strict_fingerprint=True,
            min_pooled_auc=0.9490,
        )
        reports.append(res)
        oof_dict[m_name] = oof_arr
        test_dict[m_name] = test_arr
        m = res["metrics"]
        log(
            f"  AUDIT {m_name:26s} | PASSED={res['passed']} | Pooled={m['pooled_auc_raw']:.6f} "
            f"(RL={m['pooled_auc_rl']:.6f}) | MeanFold={m['mean_fold_auc']:.6f} | "
            f"parity_ok={m.get('parity_ok', True)} | reasons={res['reasons']}"
        )
        if not res["passed"]:
            raise AssertionError(f"Audit FAILED for {m_name}: {res['reasons']}")

    stack_eval = vs.evaluate_nested_stack(oof_dict=oof_dict, test_dict=test_dict, y=y, outer_folds=fold_5)
    best_m = stack_eval["best_method"]
    best_info = stack_eval["methods"][best_m]
    log(
        f"SOVEREIGN LOCAL NESTED ENSEMBLE ({len(oof_dict)} models, best={best_m}) | "
        f"3-Seed Mean={best_info['mean_3seed_auc']:.6f} (Min={best_info['min_3seed_auc']:.6f}) | "
        f"Pooled={best_info['pooled_3seed_oof_auc']:.6f} | "
        f"Gain vs Best Single={best_info['mean_fold_gain_vs_best_single']:+.6f} "
        f"({best_info['folds_up_vs_best_single']}/5 folds)"
    )

    full_audit_payload = {
        "peak_rss_mb": round(MEM.peak_rss_mb, 2),
        "all_passed": all(r["passed"] for r in reports),
        "members": reports,
        "local_nested_stack": {
            "best_method": best_m,
            "best_single_member": stack_eval["best_single_member"],
            "equal_rl_baseline": stack_eval["equal_rl_baseline"],
            "winning_method_metrics": best_info,
        },
    }
    (out_dir / "sovereign_audit_report.json").write_text(json.dumps(full_audit_payload, indent=2), encoding="utf-8")
    return reports


# ============================================================================
# CLI Entrypoint
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Sovereign Local Beyond-SOTA Pipeline for S6E11")
    parser.add_argument(
        "--mode",
        choices=["build-cache", "ablate", "train-all", "audit", "full"],
        default="full",
    )
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--only-models", type=str, default="")
    args = parser.parse_args()

    avail_mb = MEM.avail_sys_mb()
    log(f"Starting Sovereign Local Pipeline (mode={args.mode}, Avail System RAM={avail_mb:.0f} MB, Max RSS Ceiling={MAX_PEAK_RSS_MB:.0f} MB)")

    if args.mode in ("build-cache", "ablate", "train-all", "full"):
        build_feature_cache(DEFAULT_CACHE_DIR, force=args.force_cache)

    if args.mode == "build-cache":
        return

    cache = DiskCacheView(DEFAULT_CACHE_DIR)
    ablation_file = OUT_DIR / "ablation_report.json"

    if args.mode in ("ablate", "full") or not ablation_file.is_file():
        ablate_res = run_ablation_study(cache, OUT_DIR)
        selected_flags = ablate_res["selected_flags"]
    else:
        ablate_res = json.loads(ablation_file.read_text(encoding="utf-8"))
        selected_flags = ablate_res["selected_flags"]
        log(f"Loaded CV-verified ablation flags from {ablation_file}: {selected_flags}")

    if args.mode == "ablate":
        return

    if args.mode in ("train-all", "full"):
        subset = {s.strip() for s in args.only_models.split(",") if s.strip()} if args.only_models else set()

        def should_run(mname: str) -> bool:
            return (not subset) or (mname in subset)

        glm_done = (OUT_DIR / "sov_glm_gen_oof.npy").is_file() and (OUT_DIR / "sov_glm_innov_oof.npy").is_file()
        if (not subset and not glm_done) or ("sov_glm_gen" in subset) or ("sov_glm_innov" in subset):
            fit_sovereign_glms_and_cache_margins(cache, selected_flags, OUT_DIR)

        if should_run("sov_lgb_glmboost_l4"):
            # Primary Beyond-SOTA LightGBM 4-leaf residual booster: 2-seed (s=0,1) true per-seed GLM-gen + Innov bag!
            run_lgb_member(
                name="sov_lgb_glmboost_l4",
                cache=cache,
                flags=selected_flags,
                view_kind="innov",
                glm_tag="gen",
                num_leaves=4,
                learning_rate=0.02,
                encoder_seeds=(0, 1),
                out_dir=OUT_DIR,
            )

        if should_run("sov_lgb_glmboost_l4_innov"):
            # Complementary LightGBM 4-leaf residual booster initialized from `sov_glm_innov` (glm_cnt residual view)!
            run_lgb_member(
                name="sov_lgb_glmboost_l4_innov",
                cache=cache,
                flags=selected_flags,
                view_kind="innov",
                glm_tag="inn",
                num_leaves=4,
                learning_rate=0.02,
                encoder_seeds=(0,),
                out_dir=OUT_DIR,
            )

        if should_run("sov_lgb_glmboost_l3"):
            # Ultra-shallow 3-leaf residual booster + smooth=100 digit TE view on orthogonal seed=2!
            run_lgb_member(
                name="sov_lgb_glmboost_l3",
                cache=cache,
                flags=selected_flags,
                view_kind="innov_s100",
                glm_tag="gen",
                num_leaves=3,
                learning_rate=0.025,
                encoder_seeds=(2,),
                out_dir=OUT_DIR,
            )

        if should_run("sov_xgb_glmboost_d2"):
            # XGBoost depth-2 hist residual booster initialized from 1-seed `glm_gen` + Sovereign innovations!
            run_xgb_member(
                name="sov_xgb_glmboost_d2",
                cache=cache,
                flags=selected_flags,
                view_kind="innov",
                glm_tag="gen",
                max_depth=2,
                learning_rate=0.02,
                encoder_seed=1,
                out_dir=OUT_DIR,
            )

        if should_run("sov_lgb_glmboost_l4_gen"):
            # Pure Generator-Token + KCNT 4-leaf residual booster (214 cols, no 2-way G-test pairs -> climbs deep on Fold 2!)
            run_lgb_member(
                name="sov_lgb_glmboost_l4_gen",
                cache=cache,
                flags=selected_flags,
                view_kind="gen",
                glm_tag="gen",
                num_leaves=4,
                learning_rate=0.02,
                encoder_seeds=(3,),
                out_dir=OUT_DIR,
            )

        if should_run("sov_lgb_digits_s100_l3"):
            # Standalone unboosted smooth=100 1D digit/value/format TE view on orthogonal seed=3!
            run_lgb_member(
                name="sov_lgb_digits_s100_l3",
                cache=cache,
                flags=selected_flags,
                view_kind="digits_s100_only",
                glm_tag=None,
                num_leaves=3,
                learning_rate=0.08,
                encoder_seeds=(3,),
                out_dir=OUT_DIR,
            )

    if args.mode in ("audit", "train-all", "full"):
        audit_all_sovereign_members(OUT_DIR)

    log(f"Pipeline `{args.mode}` completed! Global Peak RSS = {MEM.peak_rss_mb:.1f} MB (< {MAX_PEAK_RSS_MB:.0f} MB).")


if __name__ == "__main__":
    main()
