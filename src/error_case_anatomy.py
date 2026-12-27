"""
Deep Mathematical Error-Case Anatomy & Competitor CV Benchmark Auditor
for Kaggle Playground Series S6E11 (`playground-series-s6e11`, Metric: ROC-AUC).

Strict Systems & Validation Guarantees:
  1. Local Peak Working Set (`PeakRSS`) strictly `< 250 MB` (`float32` / `int16` / `int8`
     columnar buffers, streaming binary caches, `gc.collect()`, Win32 PSAPI verified).
  2. Exact Mann-Whitney U-statistic Pairwise Loss Decomposition (`1 - AUC = 0.047346`
     across all `11,689 x 688,271 = 8,045,200,719` `(pos, neg)` pairs, verified to `1e-15`
     including tie handling from both the False Negative and False Positive sides).
  3. Inter-Subgroup Calibration Bias Check & Strict 5-Fold Out-of-Fold Residual Offset /
     Stratum-Interaction Experiments (`StratifiedKFold(5, shuffle=True, random_state=42)`).
  4. Cross-Family Rescue Anatomy (`GPT-2 LM` vs `GLM-Boost GBDT`, `GPT2-WTE SetTF`,
     `RealMLP`, `TabPFN-3.5 / TabICLv2`) & Subgroup-Specific Calibrated Meta-Weights
     (tested on both 6-Family Meta-Features and the Full 174-Model Championship Bank).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import argparse
import csv
import ctypes
from ctypes import wintypes
import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import isotonic_regression, minimize
from scipy.special import expit, logit

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OOF_DIR = ROOT_DIR / "oof"
CACHE_V3_DIR = OOF_DIR / "iter_rl_cache_v3"
ANATOMY_CACHE_DIR = OOF_DIR / "error_anatomy_cache"
EDA_DIR = ROOT_DIR / "eda"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

NTR: int = 699_960
NTE: int = 299_984
N_POS: int = 11_689
N_NEG: int = NTR - N_POS  # 688,271
SEEDS: tuple[int, ...] = (7, 8, 9)

FLAGS_COLS: tuple[str, ...] = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)

CAT_COLS: tuple[str, ...] = (
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
)

FLOAT_COLS: tuple[str, ...] = (
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
)

INT_COLS: tuple[str, ...] = (
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
)


# ============================================================================
# 0. Win32 64-Bit Process Memory Monitor (< 250 MB Strict Enforcement)
# ============================================================================
class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> tuple[float, float]:
    """Returns `(current_rss_mb, peak_rss_mb)` via 64-bit Win32 `K32GetProcessMemoryInfo`."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        get_proc = k32.GetCurrentProcess
        get_proc.argtypes = []
        get_proc.restype = wintypes.HANDLE
        handle = get_proc()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            return (
                pmc.WorkingSetSize / (1024.0 * 1024.0),
                pmc.PeakWorkingSetSize / (1024.0 * 1024.0),
            )
    except Exception:
        pass
    return 0.0, 0.0


# ============================================================================
# 1. Mathematical Primitives: Mann-Whitney Decomposition & Rank-Logit Transforms
# ============================================================================
def rankdata_average_lowmem(scores: np.ndarray) -> np.ndarray:
    """Exact average-tie 1-based ranks using `<17 MB` transient RAM on 700k rows (vs ~40 MB in scipy)."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    idx = np.argsort(s, kind="mergesort")
    s_ord = s[idx]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:n] = s_ord[1:] != s_ord[:-1]
    diff[n] = True
    edges = np.flatnonzero(diff)
    del s_ord, diff
    if len(edges) == n + 1:
        out[idx] = np.arange(1, n + 1, dtype=np.float64)
    else:
        for i in range(len(edges) - 1):
            a = int(edges[i])
            b = int(edges[i + 1])
            out[idx[a:b]] = 0.5 * float(a + b + 1)
    del idx, edges
    return out


def fast_roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney ROC-AUC with average-rank tie handling in `<7 MB` transient RAM."""
    yb = np.asarray(y, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    n = len(yb)
    idx = np.argsort(s, kind="mergesort")
    s_ord = s[idx]
    y_ord = yb[idx]
    del idx
    n_pos = int(np.sum(y_ord == 1))
    n_neg = n - n_pos
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:n] = s_ord[1:] != s_ord[:-1]
    diff[n] = True
    edges = np.flatnonzero(diff)
    del s_ord, diff
    if len(edges) == n + 1:
        pos_rank_sum = float(np.sum(np.flatnonzero(y_ord == 1) + 1))
    else:
        csum = np.empty(n + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(y_ord, out=csum[1:])
        pos_in_run = csum[edges[1:]] - csum[edges[:-1]]
        avg_ranks = 0.5 * (edges[:-1].astype(np.float64) + edges[1:].astype(np.float64) + 1.0)
        pos_rank_sum = float(np.sum(pos_in_run * avg_ranks))
        del csum, pos_in_run, avg_ranks
    del y_ord, edges
    return (pos_rank_sum - 0.5 * float(n_pos) * float(n_pos + 1)) / (float(n_pos) * float(n_neg))


def to_oof_rank_logit(arr: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Within-outer-fold uniform midpoint rank-logit transform."""
    out = np.empty(len(arr), dtype=np.float64)
    for fi in np.unique(folds):
        m = folds == fi
        uv = (rankdata_average_lowmem(arr[m]) - 0.5) / float(np.sum(m))
        out[m] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12))
    return out


def apply_order_preserving_zone_floor(scores: np.ndarray, zone_mask: np.ndarray) -> np.ndarray:
    """Shifts `scores[zone_mask]` strictly below `min(scores)` preserving internal rank."""
    s = np.asarray(scores, dtype=np.float64).copy()
    z = np.asarray(zone_mask, dtype=bool)
    if np.any(z):
        s[z] -= float(s.max() - s.min()) + 1.0
    return s


def apply_z12_per_fold_rl(oof_base_rl: np.ndarray, folds: np.ndarray, mrs: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Applies canonical `Z1 | Z2` (`mrs < 13.1 | (vel <= 4.1 & mrs <= 20.0)`) per fold + rank-logit."""
    oof_post = np.asarray(oof_base_rl, dtype=np.float64).copy()
    for fi in np.unique(folds):
        m = folds == fi
        zu = (mrs[m] < 13.1) | ((vel[m] <= 4.1) & (mrs[m] <= 20.0))
        oof_post[m] = apply_order_preserving_zone_floor(oof_post[m], zu)
    return to_oof_rank_logit(oof_post, folds)


def compute_exact_mann_whitney_decomposition(
    y: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """
    Exact Mann-Whitney U-statistic decomposition of `1 - AUC`:
      - For each positive `i` (`y == 1`): `neg_above[k]` = exact # of negatives scoring higher
        than positive `i` (`+ 0.5 * tied_negatives`).
      - For each negative `j` (`y == 0`): `pos_below[m]` = exact # of positives scoring lower
        than negative `j` (`+ 0.5 * tied_positives`).
      - Guarantees exact algebraic identity:
          `sum(neg_above) == sum(pos_below) == P * N_neg * (1 - roc_auc_score(y, scores))`
        to machine precision (`~1e-15`).
    """
    yb = np.asarray(y, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    pos_mask = yb == 1
    neg_mask = ~pos_mask
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    total_pairs = float(n_pos) * float(n_neg)

    r_all = rankdata_average_lowmem(s)
    r_pos_within = rankdata_average_lowmem(s[pos_mask])
    r_neg_within = rankdata_average_lowmem(s[neg_mask])

    # For positive i: # negatives below (+0.5 ties) = r_all[i] - r_pos_within[i]
    neg_below_pos = r_all[pos_mask] - r_pos_within
    neg_above_pos = float(n_neg) - neg_below_pos

    # For negative j: # positives below (+0.5 ties) = r_all[j] - r_neg_within[j]
    pos_below_neg = r_all[neg_mask] - r_neg_within

    auc_exact = float(np.sum(neg_below_pos)) / total_pairs
    loss_exact = 1.0 - auc_exact
    loss_from_pos = float(np.sum(neg_above_pos)) / total_pairs
    loss_from_neg = float(np.sum(pos_below_neg)) / total_pairs
    sk_auc = (float(np.sum(r_all[pos_mask])) - 0.5 * float(n_pos) * float(n_pos + 1)) / total_pairs

    assert abs(auc_exact - sk_auc) < 1e-13, f"AUC mismatch: {auc_exact} vs {sk_auc}"
    assert abs(loss_from_pos - (1.0 - sk_auc)) < 1e-13, f"Pos loss mismatch: {loss_from_pos} vs {1.0 - sk_auc}"
    assert abs(loss_from_neg - (1.0 - sk_auc)) < 1e-13, f"Neg loss mismatch: {loss_from_neg} vs {1.0 - sk_auc}"

    u_pct = ((r_all - 0.5) / float(len(s))).astype(np.float32)
    del r_all, r_pos_within, r_neg_within, neg_below_pos
    return {
        "auc": sk_auc,
        "total_loss": 1.0 - sk_auc,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "total_pairs": total_pairs,
        "total_inverted_pairs": float(np.sum(neg_above_pos)),
        "pos_indices": np.flatnonzero(pos_mask).astype(np.int32),
        "neg_indices": np.flatnonzero(neg_mask).astype(np.int32),
        "neg_above_pos": neg_above_pos,
        "pos_below_neg": pos_below_neg,
        "u_pct": u_pct,
    }


_BASE_STATS_CACHE: dict[int, tuple[float, list[float]]] = {}


def paired_fold_stats(y: np.ndarray, folds: np.ndarray, base_s: np.ndarray, cand_s: np.ndarray) -> dict[str, Any]:
    """Computes pooled AUC, within-fold mean AUC, per-fold ΔAUC, paired t-stat, and folds up."""
    bid = id(base_s)
    if bid in _BASE_STATS_CACHE:
        pooled_base, f_base = _BASE_STATS_CACHE[bid]
    else:
        pooled_base = fast_roc_auc(y, base_s)
        f_base = [fast_roc_auc(y[folds == k], base_s[folds == k]) for k in range(5)]
        _BASE_STATS_CACHE.clear()
        _BASE_STATS_CACHE[bid] = (pooled_base, f_base)
    pooled_cand = fast_roc_auc(y, cand_s)
    f_cand = [fast_roc_auc(y[folds == k], cand_s[folds == k]) for k in range(5)]
    diffs = np.array([f_cand[k] - f_base[k] for k in range(5)], dtype=np.float64)
    sd = float(np.std(diffs, ddof=1))
    t_stat = float(np.mean(diffs) / (sd / math.sqrt(5.0))) if sd > 1e-15 else 0.0
    return {
        "pooled_auc": pooled_cand,
        "delta_pooled_auc": pooled_cand - pooled_base,
        "mean_fold_auc": float(np.mean(f_cand)),
        "delta_mean_fold_auc": float(np.mean(diffs)),
        "fold_aucs": [round(x, 6) for x in f_cand],
        "fold_deltas": [round(float(d), 6) for d in diffs],
        "t_stat": round(t_stat, 3),
        "folds_up": int(np.sum(diffs > 0.0)),
    }


# ============================================================================
# 2. Lean Streaming Reconstruction / Loading of Sub #6 & Family OOFs (< 220 MB)
# ============================================================================
def _stream_f32(bin_path: Path, n_rows: int, m_tot: int, cols: np.ndarray, chunk_rows: int = 8192):
    all_contig = np.array_equal(cols, np.arange(m_tot, dtype=np.int64))
    prefix_contig = np.array_equal(cols, np.arange(len(cols), dtype=np.int64))
    with bin_path.open("rb") as f:
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            nr = r1 - r0
            raw = np.fromfile(f, dtype=np.float32, count=nr * m_tot).reshape(nr, m_tot)
            if all_contig:
                yield r0, r1, raw
            elif prefix_contig:
                yield r0, r1, np.ascontiguousarray(raw[:, : len(cols)])
            else:
                yield r0, r1, np.ascontiguousarray(raw[:, cols])
            del raw


def _asym_from_rl(z32: np.ndarray, a_bot: float = 0.012, a_top: float = 8e-4) -> np.ndarray:
    u = expit(z32.astype(np.float64))
    u_s = a_bot + (1.0 - a_bot - a_top) * u
    return logit(np.clip(u_s, 1e-12, 1.0 - 1e-12)).astype(np.float32)


def _fit_15fold_oof_fast(
    oof_bin: Path,
    n_rows: int,
    m_tot: int,
    cols: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    C: float,
    nonneg: bool = False,
    use_asym: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n_seeds = inner_folds.shape[0]
    m = len(cols)
    reg = 1.0 / float(C)
    eye_m = np.eye(m, dtype=np.float64)
    bounds = [(0.0, None)] * m + [(None, None)] if nonneg else None

    theta = np.zeros((n_seeds, 5, m + 1), dtype=np.float64)
    for si in range(n_seeds):
        for fi in range(5):
            p0 = float(np.clip(y[inner_folds[si] != fi].mean(), 1e-6, 1.0 - 1e-6))
            theta[si, fi, m] = float(logit(p0))

    active = np.ones((n_seeds, 5), dtype=bool)
    for _it in range(6):
        if not np.any(active):
            break
        grads = np.zeros((n_seeds, 5, m + 1), dtype=np.float64)
        hess = np.zeros((n_seeds, 5, m + 1, m + 1), dtype=np.float64)
        for si in range(n_seeds):
            for fi in range(5):
                if active[si, fi]:
                    grads[si, fi, :m] = reg * theta[si, fi, :m]
                    hess[si, fi, :m, :m] = reg * eye_m

        for r0, r1, Xc32 in _stream_f32(oof_bin, n_rows, m_tot, cols, chunk_rows=8192):
            if use_asym:
                Xc32 = _asym_from_rl(Xc32)
            yc = y[r0:r1].astype(np.float64)
            for si in range(n_seeds):
                if not np.any(active[si]):
                    continue
                f_sl = inner_folds[si, r0:r1]
                W_s32 = theta[si, :, :m].astype(np.float32)
                b_s = theta[si, :, m]
                Z_s = np.clip((Xc32 @ W_s32.T).astype(np.float64) + b_s, -30.0, 30.0)
                P_s = expit(Z_s)
                R_s = P_s - yc[:, None]
                V_s = P_s * (1.0 - P_s)
                va_m5 = f_sl[:, None] == np.arange(5)[None, :]
                R_m = np.where(va_m5, 0.0, R_s)
                V_m = np.where(va_m5, 0.0, V_s)
                G_5 = (Xc32.T @ R_m.astype(np.float32)).astype(np.float64)
                gb_5 = np.sum(R_m, axis=0)
                Hwb_5 = (Xc32.T @ V_m.astype(np.float32)).astype(np.float64)
                hbb_5 = np.sum(V_m, axis=0)
                for fi in range(5):
                    if not active[si, fi]:
                        continue
                    grads[si, fi, :m] += G_5[:, fi]
                    grads[si, fi, m] += float(gb_5[fi])
                    Xcw = Xc32 * np.sqrt(V_m[:, fi]).astype(np.float32)[:, None]
                    hess[si, fi, :m, :m] += (Xcw.T @ Xcw).astype(np.float64)
                    hess[si, fi, :m, m] += Hwb_5[:, fi]
                    hess[si, fi, m, :m] += Hwb_5[:, fi]
                    hess[si, fi, m, m] += float(hbb_5[fi])
                    del Xcw
            del Xc32

        for si in range(n_seeds):
            for fi in range(5):
                if not active[si, fi]:
                    continue
                H_f = hess[si, fi]
                g_f = grads[si, fi]
                H_f[np.diag_indices(m + 1)] += 1e-8
                th_cur = theta[si, fi]
                if not nonneg:
                    step = -cho_solve(cho_factor(H_f, lower=True), g_f)
                else:

                    def _qp(th_cand: np.ndarray) -> tuple[float, np.ndarray]:
                        d = th_cand - th_cur
                        hd = H_f @ d
                        return float(g_f @ d) + 0.5 * float(d @ hd), g_f + hd

                    res = minimize(
                        _qp,
                        th_cur,
                        jac=True,
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 250},
                    )
                    step = res.x - th_cur
                si_inf = float(np.max(np.abs(step)))
                if si_inf > 2.5:
                    step *= 2.5 / si_inf
                    si_inf = 2.5
                theta[si, fi] = th_cur + step
                if nonneg:
                    theta[si, fi, :m] = np.maximum(theta[si, fi, :m], 0.0)
                if si_inf < 1.5e-6:
                    active[si, fi] = False
        del grads, hess
        gc.collect()

    W_15_f32 = theta[:, :, :m].astype(np.float32)
    b_15 = theta[:, :, m].astype(np.float32)
    raw_oofs = np.empty((n_seeds, n_rows), dtype=np.float32)
    for r0, r1, Xc32 in _stream_f32(oof_bin, n_rows, m_tot, cols, chunk_rows=8192):
        if use_asym:
            Xc32 = _asym_from_rl(Xc32)
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T) + b_15[si]
            raw_oofs[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32
    return raw_oofs, theta[:, :, :m].mean(axis=(0, 1)).copy()


def ensure_oof_anatomy_cache(
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    scratch_dir: Path | None = None,
    force_rebuild: bool = False,
) -> dict[str, np.ndarray]:
    """
    Loads or builds `oof/error_anatomy_cache/` containing verified `Sub #6` (`0.952654`)
    OOF rank-logits (`pure` and `z12`) plus 10 key architectural family OOFs.
    """
    ANATOMY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    req_keys = (
        "sub6_pure_rl_f32.npy",
        "sub6_z12_foldrl_f32.npy",
        "fam_A_LM_rl_f32.npy",
        "fam_B_SeqPool_rl_f32.npy",
        "fam_C_RealMLP_TabNN_rl_f32.npy",
        "fam_D1_TabPFN35_rl_f32.npy",
        "fam_D2_TabICLv2_rl_f32.npy",
        "fam_E_GLMBoost_Top_rl_f32.npy",
        "star_gpt2_lm_rl_f32.npy",
        "star_settf_rl_f32.npy",
        "star_realmlp_rl_f32.npy",
        "star_glm_raw_rl_f32.npy",
    )

    if not force_rebuild and scratch_dir is not None and scratch_dir.is_dir():
        for fn in req_keys:
            src_p = scratch_dir / fn
            dst_p = ANATOMY_CACHE_DIR / fn
            if src_p.is_file() and not dst_p.is_file():
                shutil.copy2(src_p, dst_p)

    if not force_rebuild and all((ANATOMY_CACHE_DIR / fn).is_file() for fn in req_keys):
        sub6_z12 = np.load(ANATOMY_CACHE_DIR / "sub6_z12_foldrl_f32.npy")
        sub6_pure = np.load(ANATOMY_CACHE_DIR / "sub6_pure_rl_f32.npy")
        auc_z12 = fast_roc_auc(y, sub6_z12)
        auc_pure = fast_roc_auc(y, sub6_pure)
        assert abs(auc_z12 - 0.952654392022) < 2e-6, f"Cached Sub #6 Z12 OOF AUC mismatch: {auc_z12}"
        assert abs(auc_pure - 0.952614064869) < 2e-6, f"Cached Sub #6 Pure OOF AUC mismatch: {auc_pure}"
        del sub6_z12, sub6_pure
        return {fn[: -len("_f32.npy")]: ANATOMY_CACHE_DIR / fn for fn in req_keys}

    from sklearn.model_selection import StratifiedKFold
    print("[OOF Cache] Reconstructing Sub #6 (0.952654) & Family OOFs from iter_rl_cache_v3...")
    meta = json.loads((CACHE_V3_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    models = meta["models"]
    m_tot = meta["n_models"]
    name_to_idx = {m["name"]: int(m["idx"]) for m in models}

    inner_folds = np.empty((len(SEEDS), len(y)), dtype=np.int8)
    for si, s in enumerate(SEEDS):
        for fi, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y), dtype=np.int8), y)):
            inner_folds[si, va] = fi

    xiffly2 = [name_to_idx["xiffly_10_xgb_freq_block"], name_to_idx["xiffly_01_xgb_token_plan_v0"]]
    wave5_nondup4 = [
        name_to_idx["sov_compact_lm_poe"],
        name_to_idx["tabpfn35_350k"],
        name_to_idx["tabiclv2_strat_ens"],
        name_to_idx["tabiclv2_100k_s0"],
    ]
    wave5_all8 = [
        name_to_idx[n]
        for n in (
            "sov_compact_lm_poe",
            "sov_compact_lm",
            "sov_compact_lm_lse",
            "tabpfn35_350k",
            "tabiclv2_strat_ens",
            "tabiclv2_100k_s0",
            "tabiclv2_strat_fe",
            "tabiclv2_strat_raw",
        )
    ]
    cols_174 = np.array(sorted(list(range(164)) + wave5_all8 + xiffly2), dtype=np.int64)

    def _hedged_rl(raw_lr: np.ndarray, raw_nn: np.ndarray, gamma: float = 0.06) -> np.ndarray:
        rl_h = np.empty_like(raw_lr)
        for si in range(len(SEEDS)):
            raw_s = (1.0 - gamma) * raw_lr[si].astype(np.float64) + gamma * raw_nn[si].astype(np.float64)
            for fi in range(5):
                vm = inner_folds[si] == fi
                uv = (rankdata_average_lowmem(raw_s[vm]) - 0.5) / float(np.sum(vm))
                rl_h[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del raw_s
        return rl_h

    oof_s1e3 = CACHE_V3_DIR / "oof_soft1e3_f32.bin"
    oof_rl = CACHE_V3_DIR / "oof_rl_f32.bin"

    nn_raw, _ = _fit_15fold_oof_fast(oof_s1e3, len(y), m_tot, cols_174, y, inner_folds, C=0.01, nonneg=True)
    lr_raw, _ = _fit_15fold_oof_fast(oof_s1e3, len(y), m_tot, cols_174, y, inner_folds, C=0.02, nonneg=False)
    u_rl_buf = 0.45 * _hedged_rl(lr_raw, nn_raw, gamma=0.06)
    del lr_raw
    gc.collect()

    asym_raw, _ = _fit_15fold_oof_fast(oof_rl, len(y), m_tot, cols_174, y, inner_folds, C=0.02, nonneg=False, use_asym=True)
    u_rl_buf += 0.35 * _hedged_rl(asym_raw, nn_raw, gamma=0.06)
    del asym_raw
    gc.collect()

    stride = 16
    n_sub = (len(y) + stride - 1) // stride
    sig = np.empty((n_sub, len(cols_174)), dtype=np.float32)
    pos = 0
    for _r0, _r1, Xc32 in _stream_f32(oof_s1e3, len(y), m_tot, cols_174, chunk_rows=16384):
        sl = Xc32[::stride]
        sig[pos : pos + len(sl)] = sl
        pos += len(sl)
        del Xc32
    sig = sig[:pos]
    for j in range(len(cols_174)):
        v = sig[:, j].astype(np.float64)
        v -= v.mean()
        sig[:, j] = (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)
    corr_mat = (sig.T @ sig).astype(np.float64)
    del sig
    gc.collect()

    must_keep = set(wave5_nondup4 + xiffly2)
    order = sorted(
        range(len(cols_174)),
        key=lambda li: (0 if int(cols_174[li]) in must_keep else 1, -float(models[int(cols_174[li])]["pooled_auc_rl"])),
    )
    kept_loc: list[int] = []
    for li in order:
        if int(cols_174[li]) in must_keep or all(abs(corr_mat[li, kl]) < 0.998 for kl in kept_loc):
            kept_loc.append(li)
    cols_pr = np.array(sorted(int(cols_174[kl]) for kl in kept_loc), dtype=np.int64)
    del corr_mat

    pr_raw, _ = _fit_15fold_oof_fast(oof_s1e3, len(y), m_tot, cols_pr, y, inner_folds, C=0.02, nonneg=False)
    u_rl_buf += 0.20 * _hedged_rl(pr_raw, nn_raw, gamma=0.06)
    del pr_raw, nn_raw
    gc.collect()

    avg_oof = np.zeros(len(y), dtype=np.float64)
    for si in range(len(SEEDS)):
        avg_oof += to_oof_rank_logit(u_rl_buf[si].astype(np.float64), folds) / len(SEEDS)
    del u_rl_buf
    gc.collect()

    sub6_pure_rl = to_oof_rank_logit(avg_oof, folds).astype(np.float32)
    sub6_z12_rl = apply_z12_per_fold_rl(sub6_pure_rl, folds, mrs, vel).astype(np.float32)
    np.save(ANATOMY_CACHE_DIR / "sub6_pure_rl_f32.npy", sub6_pure_rl)
    np.save(ANATOMY_CACHE_DIR / "sub6_z12_foldrl_f32.npy", sub6_z12_rl)

    fam_groups = {
        "fam_A_LM": [m["idx"] for m in models if m["family"] == "Family_A_LM" and m["pooled_auc_rl"] >= 0.947],
        "fam_B_SeqPool": [m["idx"] for m in models if m["family"] == "Family_B_SeqPool" and m["pooled_auc_rl"] >= 0.949],
        "fam_C_RealMLP_TabNN": [m["idx"] for m in models if m["family"] == "Family_C_TabNN" and m["pooled_auc_rl"] >= 0.9495],
        "fam_D1_TabPFN35": [m["idx"] for m in models if m["subfamily"] == "D1_TabPFN35"],
        "fam_D2_TabICLv2": [m["idx"] for m in models if m["subfamily"] == "D2_TabICLv2"],
        "fam_E_GLMBoost_Top": [
            name_to_idx[n]
            for n in (
                "bank_gb_bag5",
                "bank_gb_bag10",
                "sov9515_sov15_lgb_l4_bag6",
                "bank_gbx_bag5",
                "sov9515_sov15_xgb_d2_bag6",
                "bank_gbc_bag3",
                "sov_lgb_glmboost_l4_gen",
                "xiffly_10_xgb_freq_block",
                "xiffly_01_xgb_token_plan_v0",
            )
        ],
        "star_gpt2_lm": [
            name_to_idx["megayak_compact_gpt2_lm"],
            name_to_idx["goodpjw_gpt2_seed2026"],
            name_to_idx["masaya_gpt2_target_first"],
        ],
        "star_settf": [name_to_idx["gpt2wte_settf"], name_to_idx["queyrusi_poolgen"]],
        "star_realmlp": [name_to_idx["megayak_realmlp_2ep_8seed"], name_to_idx["yekenot_realmlp_ptk"]],
        "star_glm_raw": [
            name_to_idx["sov9515_sov15_glm_cnt"],
            name_to_idx["glm_cnt"],
            name_to_idx["loc_sov_glm_innov"],
        ],
    }

    fam_arrs = {k: np.zeros(len(y), dtype=np.float32) for k in fam_groups}
    all_needed = np.array(sorted({idx for lst in fam_groups.values() for idx in lst}), dtype=np.int64)
    idx_map = {int(g): loc for loc, g in enumerate(all_needed)}
    for r0, r1, Xc32 in _stream_f32(oof_rl, len(y), m_tot, all_needed, chunk_rows=16384):
        for k, lst in fam_groups.items():
            locs = [idx_map[g] for g in lst]
            fam_arrs[k][r0:r1] = Xc32[:, locs].mean(axis=1)
        del Xc32

    for k, arr in fam_arrs.items():
        rl_arr = to_oof_rank_logit(arr.astype(np.float64), folds).astype(np.float32)
        np.save(ANATOMY_CACHE_DIR / f"{k}_rl_f32.npy", rl_arr)

    return ensure_oof_anatomy_cache(y, folds, mrs, vel, scratch_dir=None, force_rebuild=False)


# ============================================================================
# 3. Compact Tabular, KCNT Rarity & Raw CSV Trailing-Zero Loader (< 80 MB)
# ============================================================================
def load_compact_tabular_and_forensic_features(
    train_parquet: Path = DATA_DIR / "train.parquet",
    test_parquet: Path = DATA_DIR / "test.parquet",
    train_csv: Path = DATA_DIR / "train.csv",
    folds_parquet: Path = DATA_DIR / "folds.parquet",
) -> dict[str, Any]:
    """
    Loads all 24 features in compact integer/float32 representations (`~55 MB` total),
    computes exact `train+test` (`999,944`-row) `KCNT` rarity counts for the 6 float
    columns, and streams `train.csv` line-by-line to capture exact raw string trailing-zero
    generator artifacts (`0.80` vs `0.8`, `.00`, `.0`), while strictly keeping Peak RSS `< 200 MB`.
    """
    ANATOMY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tab_cache = ANATOMY_CACHE_DIR / "compact_tabular_v1.npz"
    tab_cols_dir = ANATOMY_CACHE_DIR / "tab_cols_v1"
    cats_meta_cache = ANATOMY_CACHE_DIR / "compact_cats_meta.json"
    tz_cache = ANATOMY_CACHE_DIR / "trailing_zeros_u8.npz"

    if not (tab_cols_dir.is_dir() and (tab_cols_dir / "y.npy").is_file() and cats_meta_cache.is_file()):
        tab_cols_dir.mkdir(parents=True, exist_ok=True)
        if tab_cache.is_file() and cats_meta_cache.is_file():
            t_npz = np.load(tab_cache)
            for k in t_npz.files:
                arr = t_npz[k]
                np.save(tab_cols_dir / f"{k}.npy", arr)
                del arr
            del t_npz
            gc.collect()
        else:
            import pyarrow as pa
            import pyarrow.compute as pc
            import pyarrow.parquet as pq

            y_b = pq.read_table(train_parquet, columns=["is_fraud"])["is_fraud"].to_numpy().astype(np.int8)
            folds_b = pq.read_table(folds_parquet, columns=["fold_5"])["fold_5"].to_numpy().astype(np.int8)
            np.save(tab_cols_dir / "y.npy", y_b)
            np.save(tab_cols_dir / "folds.npy", folds_b)
            n_len = len(y_b)
            del y_b, folds_b
            pa.default_memory_pool().release_unused()

            for c in FLOAT_COLS:
                tr_v = pq.read_table(train_parquet, columns=[c])[c].to_numpy()
                te_v = pq.read_table(test_parquet, columns=[c])[c].to_numpy()
                pa.default_memory_pool().release_unused()
                both = np.concatenate([tr_v, te_v])
                _, inv, cnts = np.unique(both, return_inverse=True, return_counts=True)
                np.save(tab_cols_dir / f"kc_{c}.npy", cnts[inv[:n_len]].astype(np.int32))
                np.save(tab_cols_dir / f"fl_{c}.npy", tr_v.astype(np.float32))
                del tr_v, te_v, both, inv, cnts
                gc.collect()

            for c in INT_COLS:
                iv = pq.read_table(train_parquet, columns=[c])[c].to_numpy().astype(np.int16)
                np.save(tab_cols_dir / f"it_{c}.npy", iv)
                del iv
            pa.default_memory_pool().release_unused()

            fp_pat = np.zeros(n_len, dtype=np.int8)
            nf_cnt = np.zeros(n_len, dtype=np.int8)
            for b_idx, c in enumerate(FLAGS_COLS):
                fv = pq.read_table(train_parquet, columns=[c])[c].to_numpy().astype(np.int8)
                np.save(tab_cols_dir / f"fg_{c}.npy", fv)
                nf_cnt += fv
                fp_pat |= (fv << b_idx).astype(np.int8)
                del fv
            np.save(tab_cols_dir / "n_flags.npy", nf_cnt)
            np.save(tab_cols_dir / "flag_pattern.npy", fp_pat)
            del nf_cnt, fp_pat
            pa.default_memory_pool().release_unused()

            cats_names_b: dict[str, list[str]] = {}
            for c in CAT_COLS:
                col = pq.read_table(train_parquet, columns=[c])[c].combine_chunks()
                de = pc.dictionary_encode(col)
                raw_dict = [str(u) for u in de.dictionary.to_pylist()]
                order = np.argsort(raw_dict)
                remap = np.empty(len(raw_dict), dtype=np.int8)
                remap[order] = np.arange(len(raw_dict), dtype=np.int8)
                raw_idx = de.indices.to_numpy(zero_copy_only=False)
                np.save(tab_cols_dir / f"cc_{c}.npy", remap[raw_idx])
                cats_names_b[c] = [raw_dict[i] for i in order]
                del col, de, raw_idx
                pa.default_memory_pool().release_unused()
            cats_meta_cache.write_text(json.dumps(cats_names_b), encoding="utf-8")
            gc.collect()

    y = np.load(tab_cols_dir / "y.npy")
    folds = np.load(tab_cols_dir / "folds.npy")
    mrs = np.load(tab_cols_dir / "fl_merchant_risk_score.npy")
    vel = np.load(tab_cols_dir / "fl_velocity_score.npy")
    cvv = np.load(tab_cols_dir / "it_cvv_retry_count.npy")
    disp = np.load(tab_cols_dir / "it_prior_disputes.npy")
    n_flags = np.load(tab_cols_dir / "n_flags.npy")
    flag_pattern = np.load(tab_cols_dir / "flag_pattern.npy")
    cats_names = json.loads(cats_meta_cache.read_text(encoding="utf-8"))

    clean_mask = (cvv == 0) & (disp == 0) & (n_flags == 0)
    z1_mask = mrs < 13.1
    z2_mask = (vel <= 4.1) & (mrs <= 20.0)
    z12_mask = z1_mask | z2_mask

    tz_cols_dir = ANATOMY_CACHE_DIR / "tz_cols_v1"
    if not (tz_cols_dir.is_dir() and (tz_cols_dir / "tz_amount_usd.npy").is_file()):
        tz_cols_dir.mkdir(parents=True, exist_ok=True)
        if tz_cache.is_file():
            z_npz = np.load(tz_cache)
            for k in z_npz.files:
                np.save(tz_cols_dir / f"{k}.npy", z_npz[k])
            del z_npz
        else:
            tz_tmp = {f"tz_{c}": np.zeros(len(y), dtype=np.uint8) for c in FLOAT_COLS}
            tz_tmp["amt_exact_int_00"] = np.zeros(len(y), dtype=np.uint8)
            tz_tmp["bal_exact_int_00"] = np.zeros(len(y), dtype=np.uint8)
            with train_csv.open("rb") as f:
                hdr = f.readline().rstrip(b"\r\n").decode("utf-8").split(",")
                c_idx = {c: hdr.index(c) for c in FLOAT_COLS}
                ia, ib = c_idx["amount_usd"], c_idx["account_balance_usd"]
                idx_pairs = [(f"tz_{c}", c_idx[c]) for c in FLOAT_COLS]
                for row_i, raw_line in enumerate(f):
                    row = raw_line.rstrip(b"\r\n").split(b",")
                    for tk, ci in idx_pairs:
                        s = row[ci]
                        if b"." in s and s[-1:] == b"0":
                            tz_tmp[tk][row_i] = 1
                    sa = row[ia]
                    if sa.endswith(b".00") or sa.endswith(b".0") or (b"." not in sa):
                        tz_tmp["amt_exact_int_00"][row_i] = 1
                    sb = row[ib]
                    if sb.endswith(b".00") or sb.endswith(b".0") or (b"." not in sb):
                        tz_tmp["bal_exact_int_00"][row_i] = 1
            for k, v in tz_tmp.items():
                np.save(tz_cols_dir / f"{k}.npy", v)
            del tz_tmp

    # Geometric mean log-KCNT rarity index across the 6 float columns (streamed 1 col at a time!)
    log_kcnt_mean = np.zeros(len(y), dtype=np.float32)
    n_singleton_floats = np.zeros(len(y), dtype=np.int8)
    for c in FLOAT_COLS:
        kc_v = np.load(tab_cols_dir / f"kc_{c}.npy")
        log_kcnt_mean += np.log1p(kc_v.astype(np.float32)) / float(len(FLOAT_COLS))
        n_singleton_floats += (kc_v == 1).astype(np.int8)
        del kc_v

    return {
        "y": y,
        "folds": folds,
        "mrs": mrs,
        "vel": vel,
        "cvv": cvv,
        "disp": disp,
        "log_kcnt_mean": log_kcnt_mean,
        "n_singleton_floats": n_singleton_floats,
        "n_flags": n_flags,
        "flag_pattern": flag_pattern,
        "cats_names": cats_names,
        "clean_mask": clean_mask,
        "z1_mask": z1_mask,
        "z2_mask": z2_mask,
        "z12_mask": z12_mask,
        "tab_cols_dir": tab_cols_dir,
        "tz_cols_dir": tz_cols_dir,
    }


# ============================================================================
# 4. Calibration Spline Basis, Subgroup Offset Estimator & 5-Fold Offset CV
# ============================================================================
def build_logit_spline_basis(z: np.ndarray, dtype: Any = np.float32) -> np.ndarray:
    """7-column monotone-capable piecewise linear hinge basis on rank-logit `z`."""
    zf = np.asarray(z, dtype=dtype)
    z0 = dtype(0.0)
    return np.column_stack(
        [
            zf,
            np.maximum(z0, zf + dtype(2.0)),
            np.maximum(z0, zf),
            np.maximum(z0, zf - dtype(1.5)),
            np.maximum(z0, zf - dtype(2.8)),
            np.maximum(z0, zf - dtype(4.0)),
            np.maximum(z0, zf - dtype(5.2)),
        ]
    )


def fit_newton_logreg_dense(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 1.0,
    max_iter: int = 9,
    chunk_rows: int = 65536,
) -> tuple[np.ndarray, float]:
    """
    Exact chunked L2-regularized Bernoulli Newton-Cholesky solver (unpenalized intercept),
    matching `sklearn.linear_model.LogisticRegression(C=C, solver='newton-cholesky')` to <1e-8
    while operating in small `float32`/`float64` chunks (<5 MB transient RAM).
    """
    n, m = X.shape
    reg = 1.0 / float(C)
    eye_m = np.eye(m, dtype=np.float64)
    theta = np.zeros(m + 1, dtype=np.float64)
    p0 = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    theta[m] = float(logit(p0))

    for _it in range(max_iter):
        grad = np.zeros(m + 1, dtype=np.float64)
        hess = np.zeros((m + 1, m + 1), dtype=np.float64)
        grad[:m] = reg * theta[:m]
        hess[:m, :m] = reg * eye_m
        w = theta[:m]
        b = float(theta[m])

        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            Xc = np.asarray(X[r0:r1], dtype=np.float64)
            yc = y[r0:r1].astype(np.float64)
            z = np.clip(Xc @ w + b, -30.0, 30.0)
            p = expit(z)
            r = p - yc
            v = p * (1.0 - p)
            grad[:m] += Xc.T @ r
            grad[m] += float(np.sum(r))
            Xcw = Xc * np.sqrt(v)[:, None]
            hess[:m, :m] += Xcw.T @ Xcw
            hwb = Xc.T @ v
            hess[:m, m] += hwb
            hess[m, :m] += hwb
            hess[m, m] += float(np.sum(v))

        hess[np.diag_indices(m + 1)] += 1e-9
        step = -cho_solve(cho_factor(hess, lower=True), grad)
        s_inf = float(np.max(np.abs(step)))
        if s_inf > 2.5:
            step *= 2.5 / s_inf
            s_inf = 2.5
        theta += step
        if s_inf < 1e-7:
            break

    return theta[:m].copy(), float(theta[m])


def decision_newton_logreg(X: np.ndarray, w: np.ndarray, b: float, chunk_rows: int = 65536) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float64)
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        out[r0:r1] = np.asarray(X[r0:r1], dtype=np.float64) @ w + b
    return out


def fit_cv_calibrated_offset_chunked(
    build_chunk_fn: Any,
    n_features: int,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    c_list: tuple[float, ...],
    apply_z12: bool = True,
    chunk_rows: int = 32768,
) -> dict[float, np.ndarray]:
    """
    Simultaneously solves all `len(c_list) * 5` outer-fold Newton-Cholesky logistic regression
    models in `chunk_rows` `float32` blocks (<10 MB transient RAM, zero full-matrix allocation!).
    """
    n = len(y)
    nc = len(c_list)
    m = int(n_features)
    regs = np.array([1.0 / float(c) for c in c_list], dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)

    theta = np.zeros((nc, 5, m + 1), dtype=np.float64)
    for fi in range(5):
        p0 = float(np.clip(y[folds != fi].mean(), 1e-6, 1.0 - 1e-6))
        theta[:, fi, m] = float(logit(p0))

    active = np.ones((nc, 5), dtype=bool)
    for _it in range(6):
        if not np.any(active):
            break
        grads = np.zeros((nc, 5, m + 1), dtype=np.float64)
        hess = np.zeros((nc, 5, m + 1, m + 1), dtype=np.float64)
        for ci in range(nc):
            for fi in range(5):
                if active[ci, fi]:
                    grads[ci, fi, :m] = regs[ci] * theta[ci, fi, :m]
                    hess[ci, fi, :m, :m] = regs[ci] * eye_m

        for r0 in range(0, n, chunk_rows):
            r1 = min(r0 + chunk_rows, n)
            Xc32 = np.asarray(build_chunk_fn(r0, r1), dtype=np.float32)
            yc = y[r0:r1].astype(np.float64)
            f_sl = folds[r0:r1]
            tr_m5 = f_sl[:, None] != np.arange(5)[None, :]
            for ci in range(nc):
                if not np.any(active[ci]):
                    continue
                W_32 = theta[ci, :, :m].astype(np.float32)
                b_64 = theta[ci, :, m]
                Z_s = np.clip((Xc32 @ W_32.T).astype(np.float64) + b_64, -30.0, 30.0)
                P_s = expit(Z_s)
                R_m = np.where(tr_m5, P_s - yc[:, None], 0.0)
                V_m = np.where(tr_m5, P_s * (1.0 - P_s), 0.0)
                G_5 = (Xc32.T @ R_m.astype(np.float32)).astype(np.float64)
                gb_5 = np.sum(R_m, axis=0)
                Hwb_5 = (Xc32.T @ V_m.astype(np.float32)).astype(np.float64)
                hbb_5 = np.sum(V_m, axis=0)
                for fi in range(5):
                    if not active[ci, fi]:
                        continue
                    grads[ci, fi, :m] += G_5[:, fi]
                    grads[ci, fi, m] += float(gb_5[fi])
                    Xcw = Xc32 * np.sqrt(V_m[:, fi]).astype(np.float32)[:, None]
                    hess[ci, fi, :m, :m] += (Xcw.T @ Xcw).astype(np.float64)
                    hess[ci, fi, :m, m] += Hwb_5[:, fi]
                    hess[ci, fi, m, :m] += Hwb_5[:, fi]
                    hess[ci, fi, m, m] += float(hbb_5[fi])
                    del Xcw
            del Xc32

        for ci in range(nc):
            for fi in range(5):
                if not active[ci, fi]:
                    continue
                H_f = hess[ci, fi]
                H_f[np.diag_indices(m + 1)] += 1e-8
                step = -cho_solve(cho_factor(H_f, lower=True), grads[ci, fi])
                s_inf = float(np.max(np.abs(step)))
                if s_inf > 2.5:
                    step *= 2.5 / s_inf
                    s_inf = 2.5
                theta[ci, fi] += step
                if s_inf < 2e-6:
                    active[ci, fi] = False
        del grads, hess

    z12 = (mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0)) if apply_z12 else None
    oofs_by_c = {c: np.empty(n, dtype=np.float64) for c in c_list}
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        Xc32 = np.asarray(build_chunk_fn(r0, r1), dtype=np.float32)
        f_sl = folds[r0:r1]
        ar = np.arange(r1 - r0)
        for ci, c_val in enumerate(c_list):
            Z_all = (Xc32 @ theta[ci, :, :m].astype(np.float32).T).astype(np.float64) + theta[ci, :, m]
            oofs_by_c[c_val][r0:r1] = Z_all[ar, f_sl]
        del Xc32

    if apply_z12 and z12 is not None:
        for c_val in c_list:
            oofs_by_c[c_val] = apply_order_preserving_zone_floor(oofs_by_c[c_val], z12)
    return oofs_by_c


def compute_subgroup_calibration_table(
    y: np.ndarray,
    p_cal: np.ndarray,
    group_codes: np.ndarray,
    group_labels: list[str],
    reg_prior: float = 5.0,
) -> list[dict[str, Any]]:
    """
    Computes exact first-order Fisher-scoring / Newton logit calibration offset per stratum:
      `delta_logit_g = sum_{i in g} (y_i - p_i) / (sum_{i in g} p_i*(1 - p_i) + reg_prior)`
    and exact residual z-score `z_g = (O_g - E_g) / sqrt(sum p_i*(1 - p_i))`.
    """
    yf = np.asarray(y, dtype=np.float64)
    pf = np.asarray(p_cal, dtype=np.float64)
    vf = pf * (1.0 - pf)
    k_max = len(group_labels)
    cnt = np.bincount(group_codes, minlength=k_max)
    obs = np.bincount(group_codes, weights=yf, minlength=k_max)
    exp_f = np.bincount(group_codes, weights=pf, minlength=k_max)
    info = np.bincount(group_codes, weights=vf, minlength=k_max)

    rows: list[dict[str, Any]] = []
    for g in range(k_max):
        if cnt[g] == 0:
            continue
        diff = float(obs[g] - exp_f[g])
        inf_g = float(info[g])
        delta_logit = diff / (inf_g + reg_prior)
        z_score = diff / math.sqrt(max(inf_g, 1e-12))
        rows.append(
            {
                "stratum": group_labels[g],
                "n_rows": int(cnt[g]),
                "obs_frauds": int(round(float(obs[g]))),
                "exp_frauds": round(float(exp_f[g]), 2),
                "obs_minus_exp": round(diff, 2),
                "obs_over_exp": round(float(obs[g]) / max(float(exp_f[g]), 1e-9), 4),
                "fraud_rate_pct": round(100.0 * float(obs[g]) / float(cnt[g]), 4),
                "logit_offset_hat": round(delta_logit, 5),
                "z_stat": round(z_score, 3),
            }
        )
    return rows


def fit_cv_calibrated_offset_model(
    X_design: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    C: float = 0.2,
    apply_z12: bool = True,
) -> np.ndarray:
    """
    Strictly out-of-fold 5-fold Newton-Cholesky LogisticRegression on `X_design`,
    returning global calibrated log-odds (with optional per-fold `Z1|Z2` floor).
    Note: does NOT re-rank per fold before pooled AUC so inter-subgroup global calibration
    shifts are faithfully preserved across the full 699,960-row ranking!
    """
    return fit_cv_calibrated_offset_chunked(
        lambda r0, r1: X_design[r0:r1],
        X_design.shape[1],
        y,
        folds,
        mrs,
        vel,
        (float(C),),
        apply_z12=apply_z12,
    )[float(C)]


# ============================================================================
# 5. Subgroup-Specific Calibrated Meta-Weights (6-Family & 174-Model Bank)
# ============================================================================
def run_subgroup_meta_weights_cv(
    F_mat: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    regime_id: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    C: float = 0.1,
    shrink_lam: float = 1.0,
    calib_method: str = "platt_hinge",
) -> np.ndarray:
    """
    Fits a global regularized LogReg meta-stacker AND separate subgroup-specific
    regularized LogReg meta-stackers strictly inside each outer training split `folds != k`,
    calibrates each subgroup's linear score to exact posterior log-odds `logit P(y=1 | x, g)`
    on the inner training split (`platt_hinge` or `isotonic`) so subgroup probabilities are
    globally commensurate before ranking across all 699,960 rows, and applies `Z1 | Z2`.
    """
    oof_cal_logodds = np.empty(len(y), dtype=np.float64)
    regimes = np.unique(regime_id)

    for k in range(5):
        tr = folds != k
        va = folds == k
        # 1. Global meta-model on outer training rows
        w_glob, b_glob = fit_newton_logreg_dense(F_mat[tr], y[tr], C=C)
        z_glob_tr = decision_newton_logreg(F_mat[tr], w_glob, b_glob)
        z_glob_va = decision_newton_logreg(F_mat[va], w_glob, b_glob)

        for g in regimes:
            tr_g = tr & (regime_id == g)
            va_g = va & (regime_id == g)
            if not np.any(va_g):
                continue
            if shrink_lam > 0.0:
                w_g, b_g = fit_newton_logreg_dense(F_mat[tr_g], y[tr_g], C=C)
                z_g_tr = (1.0 - shrink_lam) * z_glob_tr[regime_id[tr] == g] + shrink_lam * decision_newton_logreg(F_mat[tr_g], w_g, b_g)
                z_g_va = (1.0 - shrink_lam) * z_glob_va[regime_id[va] == g] + shrink_lam * decision_newton_logreg(F_mat[va_g], w_g, b_g)
            else:
                z_g_tr = z_glob_tr[regime_id[tr] == g]
                z_g_va = z_glob_va[regime_id[va] == g]

            yg_tr = y[tr_g]
            if calib_method == "isotonic":
                ord_i = np.argsort(z_g_tr, kind="mergesort")
                z_s = z_g_tr[ord_i]
                y_s = yg_tr[ord_i].astype(np.float64)
                uniq_z, idx_st, cnts = np.unique(z_s, return_index=True, return_counts=True)
                y_mean = np.add.reduceat(y_s, idx_st) / cnts.astype(np.float64)
                p_uniq = isotonic_regression(y_mean, weights=cnts.astype(np.float64)).x
                p_va = np.interp(z_g_va, uniq_z, np.clip(p_uniq, 1e-6, 1.0 - 1e-6))
                oof_cal_logodds[va_g] = logit(np.clip(p_va, 1e-6, 1.0 - 1e-6))
                del ord_i, z_s, y_s, uniq_z, idx_st, cnts, y_mean, p_uniq, p_va
            elif calib_method == "platt_hinge":
                B_tr = np.column_stack([z_g_tr, np.maximum(0.0, z_g_tr + 2.0), np.maximum(0.0, z_g_tr + 0.5)]).astype(np.float32)
                B_va = np.column_stack([z_g_va, np.maximum(0.0, z_g_va + 2.0), np.maximum(0.0, z_g_va + 0.5)]).astype(np.float32)
                w_c, b_c = fit_newton_logreg_dense(B_tr, yg_tr, C=1.0)
                oof_cal_logodds[va_g] = decision_newton_logreg(B_va, w_c, b_c)
            else:
                oof_cal_logodds[va_g] = z_g_va

    z12 = (mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0))
    return apply_order_preserving_zone_floor(oof_cal_logodds, z12)


def run_bank174_clean_vs_flagged_nested_experiment(
    y: np.ndarray,
    folds: np.ndarray,
    clean_mask: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    C: float = 0.02,
) -> dict[str, Any]:
    """
    Gold-standard test on the Full 174-Model Championship Bank (`oof_soft1e3_f32.bin`)
    strictly inside canonical 5-fold CV (`StratifiedKFold(5, shuffle=True, random_state=42)`):
      - Fits global `174`-model `LogReg(C=0.02)` vs separate `CLEAN` (`408k` rows) and
        `NON-CLEAN` (`291k` rows) `174`-model `LogReg(C=0.02)` weights in `< 230 MB` RAM!
      - Evaluates shrinkage blends `(1 - lam) * z_global + lam * z_subgroup` (`lam in {0.15, 0.30, 0.50, 1.00}`),
        calibrated to global posterior log-odds via inner-fold Platt-Hinge scaling before global ranking + `Z1|Z2`.
    """
    meta = json.loads((CACHE_V3_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    models = meta["models"]
    m_tot = meta["n_models"]
    name_to_idx = {m["name"]: int(m["idx"]) for m in models}
    xiffly2 = [name_to_idx["xiffly_10_xgb_freq_block"], name_to_idx["xiffly_01_xgb_token_plan_v0"]]
    wave5_all8 = [
        name_to_idx[n]
        for n in (
            "sov_compact_lm_poe",
            "sov_compact_lm",
            "sov_compact_lm_lse",
            "tabpfn35_350k",
            "tabiclv2_strat_ens",
            "tabiclv2_100k_s0",
            "tabiclv2_strat_fe",
            "tabiclv2_strat_raw",
        )
    ]
    cols_174 = np.array(sorted(list(range(164)) + wave5_all8 + xiffly2), dtype=np.int64)
    m = len(cols_174)
    oof_s1e3 = CACHE_V3_DIR / "oof_soft1e3_f32.bin"

    # Simultaneously solve 3 systems x 5 outer folds = 15 Newton-Cholesky systems:
    # sys 0 = Global, sys 1 = CLEAN only, sys 2 = NON-CLEAN only!
    reg_vec = np.array([1.0 / C, 1.0 / (C * 0.75), 1.0 / (C * 0.75)], dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)
    theta = np.zeros((3, 5, m + 1), dtype=np.float64)
    for fi in range(5):
        tr = folds != fi
        theta[0, fi, m] = float(logit(np.clip(y[tr].mean(), 1e-6, 1.0 - 1e-6)))
        theta[1, fi, m] = float(logit(np.clip(y[tr & clean_mask].mean(), 1e-6, 1.0 - 1e-6)))
        theta[2, fi, m] = float(logit(np.clip(y[tr & ~clean_mask].mean(), 1e-6, 1.0 - 1e-6)))

    active = np.ones((3, 5), dtype=bool)
    for _it in range(6):
        if not np.any(active):
            break
        grads = np.zeros((3, 5, m + 1), dtype=np.float64)
        hess = np.zeros((3, 5, m + 1, m + 1), dtype=np.float64)
        for si in range(3):
            for fi in range(5):
                if active[si, fi]:
                    grads[si, fi, :m] = reg_vec[si] * theta[si, fi, :m]
                    hess[si, fi, :m, :m] = reg_vec[si] * eye_m

        for r0, r1, Xc32 in _stream_f32(oof_s1e3, len(y), m_tot, cols_174, chunk_rows=16384):
            yc = y[r0:r1].astype(np.float64)
            f_sl = folds[r0:r1]
            cl_sl = clean_mask[r0:r1]
            sys_masks = (np.ones(r1 - r0, dtype=bool), cl_sl, ~cl_sl)
            for si in range(3):
                if not np.any(active[si]):
                    continue
                sm = sys_masks[si]
                W_s32 = theta[si, :, :m].astype(np.float32)
                b_s = theta[si, :, m]
                Z_s = np.clip((Xc32 @ W_s32.T).astype(np.float64) + b_s, -30.0, 30.0)
                P_s = expit(Z_s)
                R_s = P_s - yc[:, None]
                V_s = P_s * (1.0 - P_s)
                use_5 = (f_sl[:, None] != np.arange(5)[None, :]) & sm[:, None]
                R_m = np.where(use_5, R_s, 0.0)
                V_m = np.where(use_5, V_s, 0.0)
                G_5 = (Xc32.T @ R_m.astype(np.float32)).astype(np.float64)
                gb_5 = np.sum(R_m, axis=0)
                Hwb_5 = (Xc32.T @ V_m.astype(np.float32)).astype(np.float64)
                hbb_5 = np.sum(V_m, axis=0)
                for fi in range(5):
                    if not active[si, fi]:
                        continue
                    grads[si, fi, :m] += G_5[:, fi]
                    grads[si, fi, m] += float(gb_5[fi])
                    Xcw = Xc32 * np.sqrt(V_m[:, fi]).astype(np.float32)[:, None]
                    hess[si, fi, :m, :m] += (Xcw.T @ Xcw).astype(np.float64)
                    hess[si, fi, :m, m] += Hwb_5[:, fi]
                    hess[si, fi, m, :m] += Hwb_5[:, fi]
                    hess[si, fi, m, m] += float(hbb_5[fi])
                    del Xcw
            del Xc32

        for si in range(3):
            for fi in range(5):
                if not active[si, fi]:
                    continue
                H_f = hess[si, fi]
                H_f[np.diag_indices(m + 1)] += 1e-8
                step = -cho_solve(cho_factor(H_f, lower=True), grads[si, fi])
                si_inf = float(np.max(np.abs(step)))
                if si_inf > 2.5:
                    step *= 2.5 / si_inf
                    si_inf = 2.5
                theta[si, fi] += step
                if si_inf < 1.5e-6:
                    active[si, fi] = False
        del grads, hess
        gc.collect()

    # Collect OOF raw logits for Global vs Stratum-Specific on all rows
    z_glob_oof = np.empty(len(y), dtype=np.float64)
    z_strat_oof = np.empty(len(y), dtype=np.float64)
    # Also compute training-fold scores on a 25% subsample to fit exact inner Platt-Hinge calibrators!
    W_32 = theta[:, :, :m].astype(np.float32)
    b_64 = theta[:, :, m]

    # Stream once to populate OOFs and fold-wise calibration design matrices on stride=4
    cal_idx = np.arange(0, len(y), 4, dtype=np.int32)
    Z_glob_all5 = np.empty((len(cal_idx), 5), dtype=np.float32)
    Z_strat_all5 = np.empty((len(cal_idx), 5), dtype=np.float32)
    pos_c = 0
    for r0, r1, Xc32 in _stream_f32(oof_s1e3, len(y), m_tot, cols_174, chunk_rows=16384):
        f_sl = folds[r0:r1]
        cl_sl = clean_mask[r0:r1]
        Zg = (Xc32 @ W_32[0].T).astype(np.float64) + b_64[0]
        Zc = (Xc32 @ W_32[1].T).astype(np.float64) + b_64[1]
        Zn = (Xc32 @ W_32[2].T).astype(np.float64) + b_64[2]
        Zs = np.where(cl_sl[:, None], Zc, Zn)
        rows_ar = np.arange(r1 - r0)
        z_glob_oof[r0:r1] = Zg[rows_ar, f_sl]
        z_strat_oof[r0:r1] = Zs[rows_ar, f_sl]

        # Stride-4 slice for calibration fit
        s_off = (4 - (r0 % 4)) % 4
        Zg_s = Zg[s_off::4]
        Zs_s = Zs[s_off::4]
        nc = len(Zg_s)
        Z_glob_all5[pos_c : pos_c + nc] = Zg_s.astype(np.float32)
        Z_strat_all5[pos_c : pos_c + nc] = Zs_s.astype(np.float32)
        pos_c += nc
        del Xc32, Zg, Zc, Zn, Zs

    z12 = (mrs < 13.1) | ((vel <= 4.1) & (mrs <= 20.0))
    base_z12 = apply_z12_per_fold_rl(z_glob_oof, folds, mrs, vel)

    # Family signed weight shift between CLEAN (sys 1) and NON-CLEAN (sys 2)
    w_glob_mean = theta[0, :, :m].mean(axis=0)
    w_clean_mean = theta[1, :, :m].mean(axis=0)
    w_nonclean_mean = theta[2, :, :m].mean(axis=0)
    fam_weights_by_regime: dict[str, dict[str, float]] = {}
    for loc_i, g_idx in enumerate(cols_174):
        mm = models[int(g_idx)]
        fk = f"{mm['family']} ({mm['subfamily']})" if mm["family"] == "Family_D_TabPFN" else mm["family"]
        d = fam_weights_by_regime.setdefault(fk, {"global": 0.0, "clean": 0.0, "non_clean": 0.0})
        d["global"] += float(w_glob_mean[loc_i])
        d["clean"] += float(w_clean_mean[loc_i])
        d["non_clean"] += float(w_nonclean_mean[loc_i])

    y_sub = y[cal_idx]
    f_sub = folds[cal_idx]
    cl_sub = clean_mask[cal_idx]

    blend_results: dict[str, Any] = {
        "Global174_LogReg_C0.02_Z12_Baseline": {
            "pooled_auc": fast_roc_auc(y, base_z12),
            "fold_aucs": [round(fast_roc_auc(y[folds == k], base_z12[folds == k]), 6) for k in range(5)],
        }
    }
    for lam in (0.15, 0.30, 0.50, 1.00):
        # 1. Direct Newton-Cholesky log-odds shrinkage (already Bernoulli MLE calibrated!)
        z_mix_raw = (1.0 - lam) * z_glob_oof + lam * z_strat_oof
        s_raw_z12 = apply_z12_per_fold_rl(z_mix_raw, folds, mrs, vel)
        blend_results[f"Bank174_CleanSplit_RawMLE_lam{lam:.2f}_Z12"] = paired_fold_stats(y, folds, base_z12, s_raw_z12)

        # 2. Explicit inner-fold Platt-Hinge recalibrated posterior per regime before global ranking
        z_cal_oof = np.empty(len(y), dtype=np.float64)
        for fi in range(5):
            for is_cl in (True, False):
                m_fit = (f_sub != fi) & (cl_sub == is_cl)
                m_va = (folds == fi) & (clean_mask == is_cl)
                zm_tr = (1.0 - lam) * Z_glob_all5[m_fit, fi].astype(np.float64) + lam * Z_strat_all5[m_fit, fi].astype(np.float64)
                zm_va = z_mix_raw[m_va]
                B_tr = np.column_stack([zm_tr, np.maximum(0.0, zm_tr + 2.0), np.maximum(0.0, zm_tr + 0.5)]).astype(np.float32)
                B_va = np.column_stack([zm_va, np.maximum(0.0, zm_va + 2.0), np.maximum(0.0, zm_va + 0.5)]).astype(np.float32)
                w_c, b_c = fit_newton_logreg_dense(B_tr, y_sub[m_fit], C=1.0)
                z_cal_oof[m_va] = decision_newton_logreg(B_va, w_c, b_c)
        s_cal_z12 = apply_z12_per_fold_rl(z_cal_oof, folds, mrs, vel)
        blend_results[f"Bank174_CleanSplit_PlattHingeCal_lam{lam:.2f}_Z12"] = paired_fold_stats(y, folds, base_z12, s_cal_z12)

    del Z_glob_all5, Z_strat_all5
    gc.collect()
    return {
        "family_signed_weights_by_regime": {
            k: {rk: round(rv, 5) for rk, rv in v.items()} for k, v in sorted(fam_weights_by_regime.items())
        },
        "eval_table": blend_results,
    }


# ============================================================================
# 6. Complete Forensic Anatomy Pipeline
# ============================================================================
def profile_subset(
    mask: np.ndarray,
    tab: dict[str, Any],
    u_champ: np.ndarray,
) -> dict[str, Any]:
    """Computes comprehensive tabular, rarity, and trailing-zero statistics on `mask` (<3 MB RAM!)."""
    idx = np.flatnonzero(mask)
    n = len(idx)
    if n == 0:
        return {"n": 0}
    tdir: Path = tab["tab_cols_dir"]
    tzdir: Path = tab["tz_cols_dir"]

    def _tc(name: str) -> np.ndarray:
        arr = np.load(tdir / f"{name}.npy")
        sub = arr[idx].copy()
        del arr
        return sub

    def _tzc(name: str) -> np.ndarray:
        arr = np.load(tzdir / f"{name}.npy")
        sub = arr[idx].copy()
        del arr
        return sub

    cat_top: dict[str, list[tuple[str, float]]] = {}
    for c in CAT_COLS:
        codes = _tc(f"cc_{c}")
        names = tab["cats_names"][c]
        bc = np.bincount(codes, minlength=len(names))
        order = np.argsort(-bc)
        cat_top[c] = [(names[i], round(100.0 * float(bc[i]) / n, 2)) for i in order[:5]]

    flag_rates = {c: round(100.0 * float(np.mean(_tc(f"fg_{c}"))), 2) for c in FLAGS_COLS}
    fg_for = _tc("fg_is_foreign_transaction")
    fg_ipm = _tc("fg_ip_country_mismatch")
    mrs_s = tab["mrs"][idx]
    vel_s = tab["vel"][idx]
    amt_s = _tc("fl_amount_usd")
    bal_s = _tc("fl_account_balance_usd")
    dist_s = _tc("fl_distance_from_home_km")
    hrs_s = _tc("fl_hours_since_last_txn")
    txn_s = _tc("it_txn_count_last_24h")
    age_s = _tc("it_customer_age")
    cvv_s = tab["cvv"][idx]
    disp_s = tab["disp"][idx]
    kc_amt = _tc("kc_amount_usd")
    kc_bal = _tc("kc_account_balance_usd")
    kc_mrs = _tc("kc_merchant_risk_score")
    kc_vel = _tc("kc_velocity_score")

    return {
        "n": n,
        "mean_u": round(float(np.mean(u_champ[idx])), 5),
        "median_u": round(float(np.median(u_champ[idx])), 5),
        "pct_clean": round(100.0 * float(np.mean(tab["clean_mask"][idx])), 2),
        "pct_cvv_eq_0": round(100.0 * float(np.mean(cvv_s == 0)), 2),
        "pct_cvv_ge_2": round(100.0 * float(np.mean(cvv_s >= 2)), 2),
        "pct_disputes_eq_0": round(100.0 * float(np.mean(disp_s == 0)), 2),
        "pct_disputes_ge_1": round(100.0 * float(np.mean(disp_s >= 1)), 2),
        "mean_n_flags": round(float(np.mean(tab["n_flags"][idx])), 3),
        "pct_ge_2_flags": round(100.0 * float(np.mean(tab["n_flags"][idx] >= 2)), 2),
        "pct_foreign_and_ip_mismatch": round(100.0 * float(np.mean((fg_for == 1) & (fg_ipm == 1))), 2),
        "mrs_median": round(float(np.median(mrs_s)), 2),
        "mrs_mean": round(float(np.mean(mrs_s)), 2),
        "mrs_p10_p90": [round(float(np.quantile(mrs_s, 0.10)), 2), round(float(np.quantile(mrs_s, 0.90)), 2)],
        "vel_median": round(float(np.median(vel_s)), 2),
        "vel_mean": round(float(np.mean(vel_s)), 2),
        "amt_median": round(float(np.median(amt_s)), 2),
        "amt_mean": round(float(np.mean(amt_s)), 2),
        "bal_median": round(float(np.median(bal_s)), 2),
        "dist_median": round(float(np.median(dist_s)), 2),
        "hours_median": round(float(np.median(hrs_s)), 2),
        "txn24h_mean": round(float(np.mean(txn_s)), 2),
        "age_median": round(float(np.median(age_s)), 1),
        "kcnt_amt_median": round(float(np.median(kc_amt)), 1),
        "kcnt_bal_median": round(float(np.median(kc_bal)), 1),
        "kcnt_mrs_median": round(float(np.median(kc_mrs)), 1),
        "kcnt_vel_median": round(float(np.median(kc_vel)), 1),
        "pct_amt_singleton_kcnt1": round(100.0 * float(np.mean(kc_amt == 1)), 2),
        "pct_bal_singleton_kcnt1": round(100.0 * float(np.mean(kc_bal == 1)), 2),
        "mean_log_kcnt_6floats": round(float(np.mean(tab["log_kcnt_mean"][idx])), 3),
        "tz_amount_pct": round(100.0 * float(np.mean(_tzc("tz_amount_usd"))), 2),
        "tz_balance_pct": round(100.0 * float(np.mean(_tzc("tz_account_balance_usd"))), 2),
        "tz_mrs_dot0_pct": round(100.0 * float(np.mean(_tzc("tz_merchant_risk_score"))), 2),
        "tz_vel_dot0_pct": round(100.0 * float(np.mean(_tzc("tz_velocity_score"))), 2),
        "amt_exact_int_00_pct": round(100.0 * float(np.mean(_tzc("amt_exact_int_00"))), 2),
        "flag_rates_pct": flag_rates,
        "cat_top5_pct": cat_top,
    }


def run_full_error_case_anatomy(
    scratch_dir: Path | None = None,
    out_json_path: Path = SUBMISSIONS_DIR / "oof_error_case_anatomy_results.json",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tab = load_compact_tabular_and_forensic_features()
    y = tab["y"]
    folds = tab["folds"]
    mrs = tab["mrs"]
    vel = tab["vel"]
    clean = tab["clean_mask"]
    tdir: Path = tab["tab_cols_dir"]
    tzdir: Path = tab["tz_cols_dir"]

    oof_paths = ensure_oof_anatomy_cache(y, folds, mrs, vel, scratch_dir=scratch_dir)
    z_champ = np.load(oof_paths["sub6_z12_foldrl"])
    z_pure = np.load(oof_paths["sub6_pure_rl"])

    cur_mb, peak_mb = get_memory_mb()
    print(f"[Init] Loaded compact features + Sub #6 OOF (AUC={fast_roc_auc(y, z_champ):.6f}) | RSS={cur_mb:.1f}MB, Peak={peak_mb:.1f}MB")

    # =========================================================================
    # SECTION 1: EXACT MANN-WHITNEY PAIRWISE LOSS ATTRIBUTION (0.047346 LOSS)
    # =========================================================================
    mw = compute_exact_mann_whitney_decomposition(y, z_champ)
    mw_auc = mw["auc"]
    mw_loss = mw["total_loss"]
    pos_idx = mw["pos_indices"]
    neg_idx = mw["neg_indices"]
    neg_above = mw["neg_above_pos"]
    pos_below = mw["pos_below_neg"]
    u_champ = mw["u_pct"]
    tot_pairs = mw["total_pairs"]
    tot_inv = mw["total_inverted_pairs"]
    del mw
    gc.collect()

    # 1A. Stealth Frauds (CLEAN) vs Disputed/CVV vs Flagged Frauds
    cvv_p = tab["cvv"][pos_idx]
    disp_p = tab["disp"][pos_idx]
    nf_p = tab["n_flags"][pos_idx]
    cl_p = clean[pos_idx]

    strata_defs = [
        ("ALL_FRAUDS (Total)", np.ones(len(pos_idx), dtype=bool), np.ones(len(y), dtype=bool)),
        ("1. STEALTH_CLEAN (cvv=0 & disp=0 & 0 flags)", cl_p, clean),
        ("2. NON_CLEAN (Any risk signal: cvv>0 | disp>0 | >=1 flag)", ~cl_p, ~clean),
        ("  2a. CVV/Dispute ONLY (0 bool flags, cvv>0 or disp>0)", (nf_p == 0) & ~cl_p, (tab["n_flags"] == 0) & ~clean),
        ("  2b. Exactly 1 Bool Flag (any cvv/disp)", nf_p == 1, tab["n_flags"] == 1),
        ("  2c. >= 2 Bool Flags (multi-flag stack)", nf_p >= 2, tab["n_flags"] >= 2),
        ("By Risk Signal Count = 1 (exactly 1 of 8 signals)", (nf_p + (cvv_p > 0) + (disp_p > 0)) == 1, (tab["n_flags"] + (tab["cvv"] > 0) + (tab["disp"] > 0)) == 1),
        ("By Risk Signal Count = 2", (nf_p + (cvv_p > 0) + (disp_p > 0)) == 2, (tab["n_flags"] + (tab["cvv"] > 0) + (tab["disp"] > 0)) == 2),
        ("By Risk Signal Count >= 3", (nf_p + (cvv_p > 0) + (disp_p > 0)) >= 3, (tab["n_flags"] + (tab["cvv"] > 0) + (tab["disp"] > 0)) >= 3),
        ("Low-MRS Stealth (CLEAN & mrs < 40)", cl_p & (mrs[pos_idx] < 40.0), clean & (mrs < 40.0)),
        ("Mid/High-MRS Stealth (CLEAN & mrs >= 40)", cl_p & (mrs[pos_idx] >= 40.0), clean & (mrs >= 40.0)),
    ]

    loss_by_stratum: list[dict[str, Any]] = []
    for sname, pm, all_m in strata_defs:
        inv_s = float(np.sum(neg_above[pm]))
        n_p_s = int(np.sum(pm))
        n_all_s = int(np.sum(all_m))
        loss_by_stratum.append(
            {
                "stratum": sname,
                "total_rows": n_all_s,
                "pct_all_rows": round(100.0 * n_all_s / len(y), 2),
                "frauds": n_p_s,
                "fraud_rate_pct": round(100.0 * n_p_s / max(n_all_s, 1), 3),
                "pct_of_frauds": round(100.0 * n_p_s / len(pos_idx), 2),
                "mean_rank_u": round(float(np.mean(u_champ[pos_idx[pm]])), 5) if n_p_s else 0.0,
                "median_rank_u": round(float(np.median(u_champ[pos_idx[pm]])), 5) if n_p_s else 0.0,
                "inverted_pairs": round(inv_s, 1),
                "auc_loss_contrib": round(inv_s / tot_pairs, 6),
                "pct_of_total_auc_loss": round(100.0 * inv_s / tot_inv, 2),
                "mean_neg_above_per_fraud": round(inv_s / max(n_p_s, 1), 1),
                "per_fraud_miss_rate_pct": round(100.0 * (inv_s / max(n_p_s, 1)) / float(N_NEG), 2),
            }
        )

    # 1B. Cumulative False Negative Concentration & Tiered FN Profiles
    fn_order = np.argsort(-neg_above)  # worst FN first (lowest predicted score)
    fn_conc: list[dict[str, Any]] = []
    for k_top in (100, 250, 500, 1000, 1500, 2000, 3000, 5000, len(pos_idx)):
        sel = fn_order[:k_top]
        inv_k = float(np.sum(neg_above[sel]))
        u_max_k = float(np.max(u_champ[pos_idx[sel]]))
        cl_share = 100.0 * float(np.mean(cl_p[sel]))
        fn_conc.append(
            {
                "worst_k_frauds": int(k_top),
                "pct_of_frauds": round(100.0 * k_top / len(pos_idx), 2),
                "max_rank_u_in_tier": round(u_max_k, 5),
                "pct_stealth_clean": round(cl_share, 2),
                "auc_loss_contrib": round(inv_k / tot_pairs, 6),
                "pct_of_total_auc_loss": round(100.0 * inv_k / tot_inv, 2),
            }
        )

    # Also exact rank-threshold tiers on positives (`u < 0.50`, `u < 0.70`, `u < 0.80`, `u < 0.90`, `u >= 0.90`)
    u_pos = u_champ[pos_idx]
    fn_u_tiers: list[dict[str, Any]] = []
    for t_label, t_m in (
        ("Extreme FN (u < 0.50)", u_pos < 0.50),
        ("Severe FN (u < 0.70)", u_pos < 0.70),
        ("Moderate FN (0.70 <= u < 0.85)", (u_pos >= 0.70) & (u_pos < 0.85)),
        ("Borderline FN (0.85 <= u < 0.95)", (u_pos >= 0.85) & (u_pos < 0.95)),
        ("Caught Tail Frauds (u >= 0.95)", u_pos >= 0.95),
    ):
        inv_t = float(np.sum(neg_above[t_m]))
        cnt_t = int(np.sum(t_m))
        fn_u_tiers.append(
            {
                "tier": t_label,
                "frauds": cnt_t,
                "pct_of_frauds": round(100.0 * cnt_t / len(pos_idx), 2),
                "pct_stealth_clean": round(100.0 * float(np.mean(cl_p[t_m])), 2) if cnt_t else 0.0,
                "auc_loss_contrib": round(inv_t / tot_pairs, 6),
                "pct_of_total_auc_loss": round(100.0 * inv_t / tot_inv, 2),
            }
        )

    # 1C. Cumulative Hard False Positive (`y=0`) Concentration
    fp_order = np.argsort(-pos_below)  # worst FP first (highest predicted score among y=0)
    fp_conc: list[dict[str, Any]] = []
    u_neg = u_champ[neg_idx]
    for label_fp, sel_fp in (
        ("Worst 500 Hard FPs", fp_order[:500]),
        ("Worst 1,000 Hard FPs", fp_order[:1000]),
        ("Worst 2,000 Hard FPs", fp_order[:2000]),
        ("Worst 5,000 Hard FPs", fp_order[:5000]),
        ("Hard FPs with u > 0.985 (~p > 0.15)", np.flatnonzero(u_neg > 0.985)),
        ("Hard FPs with u > 0.950 (Top 5% Legit)", np.flatnonzero(u_neg > 0.950)),
        ("Top 10% Legit (u > 0.900)", np.flatnonzero(u_neg > 0.900)),
    ):
        inv_fp = float(np.sum(pos_below[sel_fp]))
        n_fp = len(sel_fp)
        fp_conc.append(
            {
                "fp_tier": label_fp,
                "n_neg_rows": int(n_fp),
                "pct_of_negatives": round(100.0 * n_fp / float(N_NEG), 3),
                "min_rank_u": round(float(np.min(u_neg[sel_fp])), 5) if n_fp else 0.0,
                "mean_pos_beaten": round(inv_fp / max(n_fp, 1), 1),
                "auc_loss_contrib": round(inv_fp / tot_pairs, 6),
                "pct_of_total_auc_loss": round(100.0 * inv_fp / tot_inv, 2),
            }
        )

    # Detailed Forensic Feature Profiles for Worst 500/1000/2000/u<0.70 FNs & Worst 2000 / u>0.985 FPs
    def _idx_to_mask(indices: np.ndarray) -> np.ndarray:
        m = np.zeros(len(y), dtype=bool)
        m[indices] = True
        return m

    profiles = {
        "FN_Worst_500": profile_subset(_idx_to_mask(pos_idx[fn_order[:500]]), tab, u_champ),
        "FN_Worst_1000": profile_subset(_idx_to_mask(pos_idx[fn_order[:1000]]), tab, u_champ),
        "FN_Worst_2000": profile_subset(_idx_to_mask(pos_idx[fn_order[:2000]]), tab, u_champ),
        "FN_Rank_u_lt_0.70": profile_subset((y == 1) & (u_champ < 0.70), tab, u_champ),
        "TP_Caught_u_ge_0.95": profile_subset((y == 1) & (u_champ >= 0.95), tab, u_champ),
        "FP_Worst_2000": profile_subset(_idx_to_mask(neg_idx[fp_order[:2000]]), tab, u_champ),
        "FP_Hard_u_gt_0.985": profile_subset((y == 0) & (u_champ > 0.985), tab, u_champ),
        "TN_All_Legit_Baseline": profile_subset(y == 0, tab, u_champ),
    }

    # Check how many of Worst 2,000 Hard FPs fool ALL 5 families simultaneously (`min_u > 0.95` / `> 0.97`)
    fam_keys_5 = ("fam_A_LM_rl", "fam_B_SeqPool_rl", "fam_C_RealMLP_TabNN_rl", "fam_D1_TabPFN35_rl", "fam_E_GLMBoost_Top_rl")
    fp2000_global_idx = neg_idx[fp_order[:2000]].copy()
    del neg_idx, neg_above, pos_below, fp_order, fn_order, u_neg
    gc.collect()

    u_fams_fp2000 = np.empty((2000, len(fam_keys_5)), dtype=np.float64)
    for fk_i, fk in enumerate(fam_keys_5):
        arr_f = np.load(oof_paths[fk])
        rk_f = rankdata_average_lowmem(arr_f)
        u_fams_fp2000[:, fk_i] = (rk_f[fp2000_global_idx] - 0.5) / float(len(y))
        del arr_f, rk_f
    unanimous_97 = float(np.mean(np.min(u_fams_fp2000, axis=1) > 0.97))
    unanimous_95 = float(np.mean(np.min(u_fams_fp2000, axis=1) > 0.95))
    del u_fams_fp2000

    # Top exact risk-archetype combinations inside Worst 2,000 Hard FPs (and true empirical fraud rate in those exact cells!)
    auth_names = tab["cats_names"]["auth_method"]
    auth_c = np.load(tdir / "cc_auth_method.npy")
    cvv_b = np.minimum(tab["cvv"], 3)
    disp_b = np.minimum(tab["disp"], 2)
    fp_sig = (
        tab["flag_pattern"].astype(np.int32)
        + 64 * cvv_b.astype(np.int32)
        + 256 * disp_b.astype(np.int32)
        + 1024 * auth_c.astype(np.int32)
    )
    del auth_c
    max_sig = int(np.max(fp_sig)) + 1
    fp2k_mask = _idx_to_mask(fp2000_global_idx)
    fp2k_counts = np.bincount(fp_sig[fp2k_mask], minlength=max_sig)
    tot_sig_counts = np.bincount(fp_sig, minlength=max_sig)
    pos_sig_counts = np.bincount(fp_sig[y == 1], minlength=max_sig)
    top_fp_archetypes: list[dict[str, Any]] = []
    for raw_code in np.argsort(-fp2k_counts)[:12]:
        raw_code = int(raw_code)
        if fp2k_counts[raw_code] == 0:
            continue
        f_pat = raw_code & 63
        cvv_v = (raw_code >> 6) & 3
        disp_v = (raw_code >> 8) & 3
        au_v = raw_code >> 10
        active_fl = [FLAGS_COLS[b] for b in range(6) if (f_pat >> b) & 1]
        top_fp_archetypes.append(
            {
                "flags": "+".join(active_fl) if active_fl else "NONE",
                "cvv_retries": f"{cvv_v}+" if cvv_v == 3 else str(cvv_v),
                "prior_disputes": f"{disp_v}+" if disp_v == 2 else str(disp_v),
                "auth_method": auth_names[au_v],
                "count_in_worst2000_fp": int(fp2k_counts[raw_code]),
                "total_train_rows_in_cell": int(tot_sig_counts[raw_code]),
                "true_frauds_in_cell": int(pos_sig_counts[raw_code]),
                "cell_true_fraud_rate_pct": round(100.0 * float(pos_sig_counts[raw_code]) / float(tot_sig_counts[raw_code]), 2),
            }
        )
    del fp_sig, fp2k_mask, fp2k_counts, tot_sig_counts, pos_sig_counts
    gc.collect()

    # =========================================================================
    # SECTION 2: INTER-SUBGROUP CALIBRATION BIAS CHECK & 5-FOLD OFFSET MODELS
    # =========================================================================
    print("[Section 2] Running Inter-Subgroup Calibration Bias Check & 5-Fold Offset CV...")
    oof_cal_dict = fit_cv_calibrated_offset_chunked(
        lambda r0, r1: build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32),
        7,
        y,
        folds,
        mrs,
        vel,
        (1.0,),
        apply_z12=False,
    )
    oof_p_cal = expit(np.clip(oof_cal_dict[1.0], -25.0, 25.0))
    del oof_cal_dict

    cc_au = np.load(tdir / "cc_auth_method.npy")
    cc_mc = np.load(tdir / "cc_merchant_category.npy")
    cc_ch = np.load(tdir / "cc_channel.npy")
    cc_dv = np.load(tdir / "cc_device_type.npy")

    calib_tables: dict[str, list[dict[str, Any]]] = {
        "CLEAN_vs_NON_CLEAN": compute_subgroup_calibration_table(
            y, oof_p_cal, (~clean).astype(np.int32), ["CLEAN (0 signals)", "NON-CLEAN (>=1 signal)"]
        ),
        "cvv_retry_count": compute_subgroup_calibration_table(
            y, oof_p_cal, np.minimum(tab["cvv"], 3).astype(np.int32), ["0", "1", "2", "3+"]
        ),
        "prior_disputes": compute_subgroup_calibration_table(
            y, oof_p_cal, np.minimum(tab["disp"], 3).astype(np.int32), ["0", "1", "2", "3+"]
        ),
        "auth_method": compute_subgroup_calibration_table(
            y, oof_p_cal, cc_au.astype(np.int32), tab["cats_names"]["auth_method"]
        ),
        "merchant_category": compute_subgroup_calibration_table(
            y, oof_p_cal, cc_mc.astype(np.int32), tab["cats_names"]["merchant_category"]
        ),
        "channel": compute_subgroup_calibration_table(
            y, oof_p_cal, cc_ch.astype(np.int32), tab["cats_names"]["channel"]
        ),
        "n_boolean_flags": compute_subgroup_calibration_table(
            y, oof_p_cal, np.minimum(tab["n_flags"], 3).astype(np.int32), ["0 flags", "1 flag", "2 flags", "3+ flags"]
        ),
    }
    del oof_p_cal
    gc.collect()

    # Precompute compact uint8 one-hot offset matrix ONCE (~24 MB) for 50x faster chunking!
    def _oh_u8(codes_all: np.ndarray, n_cats: int) -> np.ndarray:
        oh = np.zeros((len(codes_all), n_cats - 1), dtype=np.uint8)
        for c_i in range(1, n_cats):
            oh[:, c_i - 1] = (codes_all == c_i).astype(np.uint8)
        return oh

    fp_cnt = np.bincount(tab["flag_pattern"].astype(np.int32), minlength=64)
    common_fp = [i for i in range(1, 64) if fp_cnt[i] >= 250]
    n_au = len(tab["cats_names"]["auth_method"])
    n_mc = len(tab["cats_names"]["merchant_category"])
    n_ch = len(tab["cats_names"]["channel"])
    n_dv = len(tab["cats_names"]["device_type"])

    X_sub_u8 = np.column_stack(
        [
            clean.astype(np.uint8),
            _oh_u8(np.minimum(tab["cvv"], 3), 4),
            _oh_u8(np.minimum(tab["disp"], 3), 4),
            _oh_u8(cc_au, n_au),
            _oh_u8(cc_mc, n_mc),
            _oh_u8(cc_ch, n_ch),
            _oh_u8(cc_dv, n_dv),
            np.column_stack([(tab["flag_pattern"] == i).astype(np.uint8) for i in common_fp]),
        ]
    )
    del cc_au, cc_mc, cc_ch, cc_dv
    n_sub_cols = X_sub_u8.shape[1]

    kcnt_mean_val = float(np.mean(tab["log_kcnt_mean"]))
    kcnt_std_val = float(np.std(tab["log_kcnt_mean"]))
    mrs_mean_val = float(np.mean(mrs))
    mrs_std_val = float(np.std(mrs))

    def _chunk_sub_offsets(r0: int, r1: int) -> np.ndarray:
        return X_sub_u8[r0:r1].astype(np.float32)

    tz_amt_u8 = np.load(tzdir / "tz_amount_usd.npy")
    tz_bal_u8 = np.load(tzdir / "tz_account_balance_usd.npy")
    tz_mrs_u8 = np.load(tzdir / "tz_merchant_risk_score.npy")
    tz_vel_u8 = np.load(tzdir / "tz_velocity_score.npy")

    def _chunk_rarity_tz(r0: int, r1: int) -> np.ndarray:
        return np.column_stack(
            [
                (tab["log_kcnt_mean"][r0:r1] - np.float32(kcnt_mean_val)).astype(np.float32),
                tab["n_singleton_floats"][r0:r1].astype(np.float32),
                tz_amt_u8[r0:r1].astype(np.float32),
                tz_bal_u8[r0:r1].astype(np.float32),
                tz_mrs_u8[r0:r1].astype(np.float32),
                tz_vel_u8[r0:r1].astype(np.float32),
            ]
        )

    z_lm = np.load(oof_paths["fam_A_LM_rl"])
    z_seq = np.load(oof_paths["fam_B_SeqPool_rl"])
    z_nn = np.load(oof_paths["fam_C_RealMLP_TabNN_rl"])
    z_pfn = np.load(oof_paths["fam_D1_TabPFN35_rl"])
    z_icl = np.load(oof_paths["fam_D2_TabICLv2_rl"])
    z_tree = np.load(oof_paths["fam_E_GLMBoost_Top_rl"])

    def _chunk_dfams(r0: int, r1: int) -> np.ndarray:
        zt = z_tree[r0:r1].astype(np.float32)
        return np.column_stack(
            [
                z_lm[r0:r1].astype(np.float32) - zt,
                z_seq[r0:r1].astype(np.float32) - zt,
                z_nn[r0:r1].astype(np.float32) - zt,
                z_pfn[r0:r1].astype(np.float32) - zt,
                z_icl[r0:r1].astype(np.float32) - zt,
            ]
        )

    cv_offset_experiments: dict[str, Any] = {}
    chunk_specs = [
        (
            "M0_SplineCalib_Only",
            7,
            lambda r0, r1: build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32),
            (0.2,),
        ),
        (
            "M1_Spline_Plus_SubgroupOffsets",
            7 + n_sub_cols,
            lambda r0, r1: np.column_stack([build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32), _chunk_sub_offsets(r0, r1)]),
            (0.02, 0.1, 0.5),
        ),
        (
            "M2_Spline_Plus_Offsets_Rarity_TrailingZeros",
            7 + n_sub_cols + 6,
            lambda r0, r1: np.column_stack(
                [build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32), _chunk_sub_offsets(r0, r1), _chunk_rarity_tz(r0, r1)]
            ),
            (0.02, 0.1),
        ),
        (
            "M3_Spline_Plus_6Family_MainResiduals",
            7 + 5,
            lambda r0, r1: np.column_stack([build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32), _chunk_dfams(r0, r1)]),
            (0.05, 0.2),
        ),
        (
            "M4_Spline_Plus_CLEAN_x_FamilyWeights",
            7 + 1 + 5 + 5,
            lambda r0, r1: (
                lambda b_s, cl_s, df_s: np.column_stack([b_s, cl_s, df_s, cl_s * df_s])
            )(
                build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32),
                clean[r0:r1].astype(np.float32)[:, None],
                _chunk_dfams(r0, r1),
            ),
            (0.02, 0.1, 0.5),
        ),
        (
            "M5_Spline_Plus_FullContext_x_FamilyDiffs",
            7 + n_sub_cols + 6 + 5 + 5 + 5 + 5,
            lambda r0, r1: (
                lambda b_s, sub_s, rtz_s, df_s, cl_s, mrs_s, kc_s: np.column_stack(
                    [b_s, sub_s, rtz_s, df_s, cl_s * df_s, mrs_s * df_s, kc_s * df_s]
                )
            )(
                build_logit_spline_basis(z_champ[r0:r1], dtype=np.float32),
                _chunk_sub_offsets(r0, r1),
                _chunk_rarity_tz(r0, r1),
                _chunk_dfams(r0, r1),
                clean[r0:r1].astype(np.float32)[:, None],
                ((mrs[r0:r1] - np.float32(mrs_mean_val)) / np.float32(mrs_std_val)).astype(np.float32)[:, None],
                ((tab["log_kcnt_mean"][r0:r1] - np.float32(kcnt_mean_val)) / np.float32(kcnt_std_val)).astype(np.float32)[:, None],
            ),
            (0.01, 0.05, 0.2),
        ),
    ]
    for m_name, n_feat, fn_chunk, c_list in chunk_specs:
        oof_map = fit_cv_calibrated_offset_chunked(fn_chunk, n_feat, y, folds, mrs, vel, c_list, apply_z12=True, chunk_rows=16384)
        for c_val in c_list:
            cv_offset_experiments[f"{m_name}_C{c_val:g}"] = paired_fold_stats(y, folds, z_champ, oof_map[c_val])
        del oof_map
        gc.collect()
    del X_sub_u8, tz_bal_u8, tz_mrs_u8, tz_vel_u8
    gc.collect()
    cur_mb, peak_mb = get_memory_mb()
    print(f"[Section 2 Done] Offset/Interaction CV complete | RSS={cur_mb:.1f}MB, Peak={peak_mb:.1f}MB")

    # =========================================================================
    # SECTION 3: CROSS-FAMILY RESCUE ANATOMY & SUBGROUP-SPECIFIC META-WEIGHTS
    # =========================================================================
    print("[Section 3] Running Cross-Family Rescue Analysis & Subgroup-Specific Meta-Weights...")
    u_lm = ((rankdata_average_lowmem(z_lm) - 0.5) / len(y)).astype(np.float32)
    u_tree = ((rankdata_average_lowmem(z_tree) - 0.5) / len(y)).astype(np.float32)
    arr_st = np.load(oof_paths["star_settf_rl"])
    u_settf = ((rankdata_average_lowmem(arr_st) - 0.5) / len(y)).astype(np.float32)
    del arr_st
    arr_rm = np.load(oof_paths["star_realmlp_rl"])
    u_rmlp = ((rankdata_average_lowmem(arr_rm) - 0.5) / len(y)).astype(np.float32)
    del arr_rm
    u_pfn = ((rankdata_average_lowmem(z_pfn) - 0.5) / len(y)).astype(np.float32)

    du_lm_tree_pos = (u_lm[pos_idx] - u_tree[pos_idx]).astype(np.float64)
    lm_rescue_10 = du_lm_tree_pos > 0.10
    tree_rescue_10 = du_lm_tree_pos < -0.10
    lm_rescue_05 = du_lm_tree_pos > 0.05
    tree_rescue_05 = du_lm_tree_pos < -0.05

    rescue_summary = {
        "n_pos_total": int(len(pos_idx)),
        "lm_beats_tree_gt_0.10": int(np.sum(lm_rescue_10)),
        "lm_beats_tree_gt_0.10_pct": round(100.0 * float(np.mean(lm_rescue_10)), 2),
        "tree_beats_lm_gt_0.10": int(np.sum(tree_rescue_10)),
        "tree_beats_lm_gt_0.10_pct": round(100.0 * float(np.mean(tree_rescue_10)), 2),
        "lm_beats_tree_gt_0.05": int(np.sum(lm_rescue_05)),
        "tree_beats_lm_gt_0.05": int(np.sum(tree_rescue_05)),
        "settf_beats_tree_gt_0.10": int(np.sum((u_settf[pos_idx] - u_tree[pos_idx]) > 0.10)),
        "realmlp_beats_tree_gt_0.10": int(np.sum((u_rmlp[pos_idx] - u_tree[pos_idx]) > 0.10)),
        "tabpfn_beats_tree_gt_0.10": int(np.sum((u_pfn[pos_idx] - u_tree[pos_idx]) > 0.10)),
        "profile_LM_Rescues_gt_0.10": profile_subset(_idx_to_mask(pos_idx[lm_rescue_10]), tab, u_champ),
        "profile_Tree_Rescues_gt_0.10": profile_subset(_idx_to_mask(pos_idx[tree_rescue_10]), tab, u_champ),
    }

    # Stratum-by-stratum LM vs Tree Rescue breakdown on true frauds
    kcnt_med = float(np.median(tab["log_kcnt_mean"][pos_idx]))
    kc_amt_p = np.load(tdir / "kc_amount_usd.npy")[pos_idx].copy()
    tz_amt_p = tz_amt_u8[pos_idx].copy()
    del tz_amt_u8
    rescue_strata_defs = [
        ("CLEAN (Stealth Frauds)", cl_p),
        ("NON-CLEAN (Flagged/Disputed Frauds)", ~cl_p),
        ("Rare Exact Values (log_KCNT < median)", tab["log_kcnt_mean"][pos_idx] < kcnt_med),
        ("Frequent Exact Values (log_KCNT >= median)", tab["log_kcnt_mean"][pos_idx] >= kcnt_med),
        ("Singleton Amount (KCNT_amount == 1)", kc_amt_p == 1),
        ("Repeated Amount (KCNT_amount >= 10)", kc_amt_p >= 10),
        ("Trailing Zero in Amount (.X0 / .00)", tz_amt_p == 1),
        ("No Trailing Zero in Amount", tz_amt_p == 0),
        ("Low Merchant Risk (mrs < 35)", mrs[pos_idx] < 35.0),
        ("High Merchant Risk (mrs >= 60)", mrs[pos_idx] >= 60.0),
        ("Champ Severe FN Tier (u_champ < 0.70)", u_pos < 0.70),
        ("Champ Moderate FN Tier (0.70 <= u_champ < 0.90)", (u_pos >= 0.70) & (u_pos < 0.90)),
    ]
    rescue_by_stratum: list[dict[str, Any]] = []
    for r_name, rm in rescue_strata_defs:
        nr = int(np.sum(rm))
        if nr == 0:
            continue
        rescue_by_stratum.append(
            {
                "stratum": r_name,
                "n_frauds": nr,
                "lm_rescue_gt10_cnt": int(np.sum(lm_rescue_10 & rm)),
                "lm_rescue_gt10_pct": round(100.0 * float(np.mean(lm_rescue_10[rm])), 2),
                "tree_rescue_gt10_cnt": int(np.sum(tree_rescue_10 & rm)),
                "tree_rescue_gt10_pct": round(100.0 * float(np.mean(tree_rescue_10[rm])), 2),
                "mean_u_LM_minus_u_Tree": round(float(np.mean(du_lm_tree_pos[rm])), 5),
            }
        )

    # 3B. Subgroup-Specific Calibrated Meta-Weights on 6-Family Meta-Features
    F_6fam = np.column_stack(
        [
            z_lm.astype(np.float32),
            z_seq.astype(np.float32),
            z_nn.astype(np.float32),
            z_pfn.astype(np.float32),
            z_icl.astype(np.float32),
            z_tree.astype(np.float32),
        ]
    )
    F_meta7 = np.column_stack([z_pure.astype(np.float32), F_6fam])
    base_6fam = run_subgroup_meta_weights_cv(
        F_6fam, y, folds, np.zeros(len(y), dtype=np.int8), mrs, vel, C=0.2, shrink_lam=0.0, calib_method="mle"
    )
    base_meta7 = run_subgroup_meta_weights_cv(
        F_meta7, y, folds, np.zeros(len(y), dtype=np.int8), mrs, vel, C=0.2, shrink_lam=0.0, calib_method="mle"
    )
    reg_2_clean = (~clean).astype(np.int8)
    reg_3_clean_mrs = np.where(~clean, 2, np.where(mrs < 40.0, 0, 1)).astype(np.int8)
    reg_2_kcnt = (tab["log_kcnt_mean"] >= float(np.median(tab["log_kcnt_mean"]))).astype(np.int8)

    meta_subgroup_exps: dict[str, Any] = {
        "6Fam_Global_ConstantWeights_Baseline_Z12": {
            "pooled_auc": fast_roc_auc(y, base_6fam),
            "fold_aucs": [round(fast_roc_auc(y[folds == k], base_6fam[folds == k]), 6) for k in range(5)],
        },
        "6Fam_CleanSplit_MLE_lam1.0_Z12": paired_fold_stats(
            y, folds, base_6fam, run_subgroup_meta_weights_cv(F_6fam, y, folds, reg_2_clean, mrs, vel, C=0.2, shrink_lam=1.0, calib_method="mle")
        ),
        "6Fam_CleanSplit_PlattHinge_lam1.0_Z12": paired_fold_stats(
            y, folds, base_6fam, run_subgroup_meta_weights_cv(F_6fam, y, folds, reg_2_clean, mrs, vel, C=0.2, shrink_lam=1.0, calib_method="platt_hinge")
        ),
        "6Fam_CleanSplit_Isotonic_lam1.0_Z12": paired_fold_stats(
            y, folds, base_6fam, run_subgroup_meta_weights_cv(F_6fam, y, folds, reg_2_clean, mrs, vel, C=0.2, shrink_lam=1.0, calib_method="isotonic")
        ),
        "6Fam_3Regime_CleanMrs_PlattHinge_Z12": paired_fold_stats(
            y, folds, base_6fam, run_subgroup_meta_weights_cv(F_6fam, y, folds, reg_3_clean_mrs, mrs, vel, C=0.2, shrink_lam=1.0, calib_method="platt_hinge")
        ),
        "6Fam_RaritySplit_PlattHinge_Z12": paired_fold_stats(
            y, folds, base_6fam, run_subgroup_meta_weights_cv(F_6fam, y, folds, reg_2_kcnt, mrs, vel, C=0.2, shrink_lam=1.0, calib_method="platt_hinge")
        ),
        "ChampPlus6Fam_Global_Constant_Z12": paired_fold_stats(y, folds, z_champ, base_meta7),
        "ChampPlus6Fam_CleanSplit_PlattHinge_lam0.5_Z12": paired_fold_stats(
            y, folds, z_champ, run_subgroup_meta_weights_cv(F_meta7, y, folds, reg_2_clean, mrs, vel, C=0.1, shrink_lam=0.5, calib_method="platt_hinge")
        ),
        "ChampPlus6Fam_CleanSplit_PlattHinge_lam1.0_Z12": paired_fold_stats(
            y, folds, z_champ, run_subgroup_meta_weights_cv(F_meta7, y, folds, reg_2_clean, mrs, vel, C=0.1, shrink_lam=1.0, calib_method="platt_hinge")
        ),
        "ChampPlus6Fam_CleanSplit_Isotonic_lam1.0_Z12": paired_fold_stats(
            y, folds, z_champ, run_subgroup_meta_weights_cv(F_meta7, y, folds, reg_2_clean, mrs, vel, C=0.1, shrink_lam=1.0, calib_method="isotonic")
        ),
    }

    sub6_pure_auc_val = fast_roc_auc(y, z_pure)
    del F_meta7, F_6fam, u_lm, u_tree, u_settf, u_rmlp, u_pfn, z_lm, z_seq, z_nn, z_pfn, z_icl, z_tree, z_champ, z_pure, u_champ, tab
    gc.collect()
    cur_mb, peak_mb = get_memory_mb()
    print(f"[Section 3B Done] 6-Family Subgroup CV complete | RSS={cur_mb:.1f}MB, Peak={peak_mb:.1f}MB")

    # 3C. Full 174-Model Championship Bank CLEAN vs NON-CLEAN Separate Meta-Weights Test
    print("[Section 3C] Testing Full 174-Model Bank Separate CLEAN vs NON-CLEAN Meta-Weights...")
    bank174_split_res = run_bank174_clean_vs_flagged_nested_experiment(y, folds, clean, mrs, vel, C=0.02)

    cur_mb, peak_mb = get_memory_mb()
    results = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "current_rss_mb": round(cur_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
        "peak_under_250mb": peak_mb < 250.0,
        "champion_oof_summary": {
            "sub6_pure_auc": round(sub6_pure_auc_val, 6),
            "sub6_z12_auc": round(mw_auc, 6),
            "remaining_auc_loss": round(mw_loss, 6),
            "n_train": NTR,
            "n_pos": N_POS,
            "n_neg": N_NEG,
            "total_pos_neg_pairs": int(tot_pairs),
            "total_inverted_pairs": round(tot_inv, 1),
            "worst2000_fp_unanimous_all5fam_u97_pct": round(100.0 * unanimous_97, 2),
            "worst2000_fp_unanimous_all5fam_u95_pct": round(100.0 * unanimous_95, 2),
        },
        "section1_mann_whitney_loss_by_stratum": loss_by_stratum,
        "section1_fn_concentration_curve": fn_conc,
        "section1_fn_rank_tiers": fn_u_tiers,
        "section1_fp_concentration_curve": fp_conc,
        "section1_forensic_profiles": profiles,
        "section1_top_fp2000_risk_archetypes": top_fp_archetypes,
        "section2_subgroup_calibration_tables": calib_tables,
        "section2_cv_offset_and_interaction_experiments": cv_offset_experiments,
        "section3_cross_family_rescue_summary": rescue_summary,
        "section3_rescue_by_stratum": rescue_by_stratum,
        "section3_6fam_subgroup_meta_weights_cv": meta_subgroup_exps,
        "section3_bank174_clean_vs_flagged_cv": bank174_split_res,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    assert peak_mb < 250.0, f"Peak RSS {peak_mb:.2f} MB exceeded strict 250 MB limit!"
    print(
        f"\n[COMPLETE] Error-Case Anatomy finished in {results['runtime_seconds']}s | "
        f"Current RSS = {cur_mb:.2f} MB | Peak RSS = {peak_mb:.2f} MB (< 250 MB: {peak_mb < 250.0})"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="S6E11 Champion OOF Error-Case Forensic Anatomist")
    parser.add_argument("--scratch-dir", type=str, default="", help="Optional scratch dir with prebuilt OOF .npy files")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild OOF cache from iter_rl_cache_v3")
    args = parser.parse_args()

    sc_dir = Path(args.scratch_dir) if args.scratch_dir else None
    if args.rebuild_cache:
        import pyarrow.parquet as pq

        y = pq.read_table(DATA_DIR / "train.parquet", columns=["is_fraud"])["is_fraud"].to_numpy().astype(np.int8)
        mrs = pq.read_table(DATA_DIR / "train.parquet", columns=["merchant_risk_score"])["merchant_risk_score"].to_numpy().astype(np.float32)
        vel = pq.read_table(DATA_DIR / "train.parquet", columns=["velocity_score"])["velocity_score"].to_numpy().astype(np.float32)
        folds = pq.read_table(DATA_DIR / "folds.parquet", columns=["fold_5"])["fold_5"].to_numpy().astype(np.int8)
        ensure_oof_anatomy_cache(y, folds, mrs, vel, scratch_dir=None, force_rebuild=True)
        del y, mrs, vel, folds
        gc.collect()

    run_full_error_case_anatomy(scratch_dir=sc_dir)


if __name__ == "__main__":
    main()
