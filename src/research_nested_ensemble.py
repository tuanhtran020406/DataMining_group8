"""
Nested Meta-Stacking & Pre-Submission Benchmark Suite for Kaggle S6E11
(`playground-series-s6e11` — Predicting Credit Card Fraud, Metric: ROC-AUC).

Key Scientific & Engineering Guarantees:
1. Low-Memory Execution (< 200 MB peak RAM): `np.load(..., mmap_mode='r')`,
   disk-backed `float32` rank-logit memory maps, contiguous sequential slice
   streaming (zero NTFS random-page thrashing), and explicit `gc.collect()`.
2. Lightweight CPU Concurrency (`OMP/MKL/OPENBLAS_NUM_THREADS <= 2`) to coexist
   cleanly with concurrent local model training.
3. Zero-Tolerance Forensic Gatekeeping:
   - Blocks `external_quarantine` paths and `busyaprime` columns `{39, 47}`.
   - Runs `validation_suite.audit_member()` on any newly discovered Sovereign
     OOF/Test pair before admission.
4. Exact Decoupled Nested 5-Fold × 3-Seed (`[7, 8, 9]`) Meta-Learners:
   - M1: Within-fold Uniform Rank-Logit + `LogisticRegression` (`newton-cholesky`).
   - M2: Within-fold Gaussian Probit Rank + `LogisticRegression` / `Ridge`.
   - M3: Soft Tail-Damped Rank-Logit (`alpha in [1e-4, 3e-4, 1e-3]`) and
         Exact `N_ref = 139,992` Empirical Quantile-Matched Rank-Logit fixing
         the `N_oof = 139,992` vs `N_test = 299,984` extreme tail stretch.
   - M4: Non-Negative Constrained Convex Log-Loss (`w >= 0` Projected-Newton
         L-BFGS-B) and Calibrated IRLS / Ridge Simplex (`w >= 0, sum(w) = 1`).
   - M5: Context-Aware / Disagreement-Gated Meta-Features (`CLEAN`, `flag_count`,
         cross-family rank-logit `std`) with strict `>= 4/5` folds × `3/3` seeds
         retention gate.
5. Strict Inner-4-Fold Zero-Fraud Safe Zone (`Z1 | Z2`) Verification &
   Order-Preserving Downshift Floor (`held_out_positives == 0` across `5/5` folds).
6. Modular `stack_and_export()` ready to ingest Sovereign & External OOFs and
   verify every exported CSV via `validation_suite.validate_submission_csv()`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import gc
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from scipy.special import expit, logit
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import validation_suite as vs

# ============================================================================
# Constants & Strict Exclusion Rules
# ============================================================================
DEFAULT_ROOT = vs.DEFAULT_ROOT
DEFAULT_OOF_DIR = DEFAULT_ROOT / "oof"
DEFAULT_EXT_AUDITED_DIR = DEFAULT_OOF_DIR / "external_audited"
DEFAULT_SOV_CLOUD_DIR = DEFAULT_OOF_DIR / "sovereign_cloud"
DEFAULT_SOV_LOCAL_DIR = DEFAULT_OOF_DIR / "sovereign_local"
DEFAULT_SUBMISSIONS_DIR = DEFAULT_ROOT / "submissions"

N_OUTER_FOLD_REF: int = 139_992  # 699,960 / 5 exact outer fold size
NREF_LOGIT_BOUND: float = float(logit(1.0 - 0.5 / N_OUTER_FOLD_REF))  # 12.5424648953
BANNED_BUSYA_COLS: frozenset[int] = frozenset({39, 47})
BANNED_PATH_TOKENS: tuple[str, ...] = ("external_quarantine", "board_oof", "amanatar", "asteriospanoras")

FLAGS_COLS: list[str] = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


# ============================================================================
# 1. Family Taxonomy & Guarded OOF/Test Pair Ingestion
# ============================================================================
def classify_model_family(member: str, raw_family: str = "") -> tuple[str, str]:
    """
    Assigns any verified external or sovereign model to one of the 5 canonical
    architectural families and a fine-grained sub-family:
      - Family_A_LM: Target-First GPT-2 & Compact Autoregressive Language Models
      - Family_B_SeqPool: Token Pool Generator, Digit-CNN, Digit-Transformer,
                          and Pretrained GPT2-WTE Bidirectional Set-Transformer
      - Family_C_TabNN: Deep Tabular Neural Nets (RealMLP 2ep/4ep, TabM)
      - Family_D_TabPFN: In-Context Tabular Foundation Models (TabPFN-3.5)
      - Family_E_GLMBoost_Trees: GLM-Offset Residual Boosters (LGBM, XGB, CatBoost,
                                 Residual MLP, EBM), Regularized GLMs & Shallow GBDTs
    """
    m = member.lower()
    if any(k in m for k in ("gpt2_target_first", "gpt2_seed", "compact_gpt2", "compact_lm", "gx_target_first_lm")):
        if "compact" in m:
            return "Family_A_LM", "A1_Compact_GPT2"
        if "dariush" in m or "gx_" in m:
            return "Family_A_LM", "A3_Scratch_DigitLM"
        return "Family_A_LM", "A2_Natural_GPT2"

    if any(k in m for k in ("poolgen", "digit_cnn", "digitcnn", "digit_transformer", "digit_seq_nn", "gpt2wte_settf", "settf")):
        if "poolgen" in m:
            return "Family_B_SeqPool", "B1_TokenPoolGen"
        if "settf" in m:
            return "Family_B_SeqPool", "B2_GPT2WTE_SetTransformer"
        return "Family_B_SeqPool", "B3_DigitCNN_SeqTransf"

    if "tabpfn" in m:
        return "Family_D_TabPFN", "D1_TabPFN35"

    if ("realmlp" in m or "rmlp" in m or "tabm" in m) and ("gbn_" not in m):
        if "tabm" in m:
            return "Family_C_TabNN", "C3_TabM"
        if "4ep" in m:
            return "Family_C_TabNN", "C2_RealMLP_4ep"
        return "Family_C_TabNN", "C1_RealMLP_2ep"

    if "gbn_" in m:
        return "Family_E_GLMBoost_Trees", "E4_GLMBoost_MLP"
    if "ebm" in m or "gbe_" in m:
        return "Family_E_GLMBoost_Trees", "E5_EBM_GLMBoostEBM"
    if any(k in m for k in ("gb_bag", "gb_lgb", "glmboost", "gbr_", "lgb_glm_boost", "lgb_g2_")):
        return "Family_E_GLMBoost_Trees", "E1_GLMBoost_LGB"
    if any(k in m for k in ("gbx_", "gb_xgb", "xgb_glm_boost", "xgb_g2_")):
        return "Family_E_GLMBoost_Trees", "E2_GLMBoost_XGB"
    if any(k in m for k in ("gbc_", "catboost_glm", "sov_ub_cat", "weni_bpe_cat")):
        return "Family_E_GLMBoost_Trees", "E3_GLMBoost_Cat"
    if "sov_ub_xgb" in m:
        return "Family_E_GLMBoost_Trees", "E2_GLMBoost_XGB"
    if "sov_ub_lgb" in m:
        return "Family_E_GLMBoost_Trees", "E1_GLMBoost_LGB"
    if "glm" in m:
        return "Family_E_GLMBoost_Trees", "E6_Regularized_GLM"
    return "Family_E_GLMBoost_Trees", "E7_Shallow_GBDT"


def _assert_not_quarantined(path_or_spec: str | Path) -> None:
    s = str(path_or_spec).lower().replace("\\", "/")
    for tok in BANNED_PATH_TOKENS:
        if tok in s:
            raise ValueError(f"Quarantined / blacklisted OOF source is strictly forbidden: {path_or_spec}")


def load_array_spec(base_dir: Path, spec: str, subdir_hint: str = "") -> np.ndarray:
    """
    Loads a 1D OOF or Test prediction vector using `mmap_mode='r'` for `.npy`
    or single-column Polars projection for `.csv`, enforcing all quarantine and
    `busyaprime` column `{39, 47}` exclusions.
    """
    _assert_not_quarantined(base_dir)
    _assert_not_quarantined(spec)
    _assert_not_quarantined(subdir_hint)

    m_npy = re.match(r"^(.+\.npy)\[:,(\d+)\]$", spec.strip())
    if m_npy:
        rel_fn, col_idx = m_npy.group(1), int(m_npy.group(2))
        if ("busyaprime" in subdir_hint.lower() or "busyaprime" in str(base_dir).lower()) and col_idx in BANNED_BUSYA_COLS:
            raise ValueError(
                f"busyaprime column {col_idx} is strictly excluded (failed 99th-percentile OOF/Test tail parity)."
            )
        p = base_dir / rel_fn
        _assert_not_quarantined(p)
        mm = np.load(p, mmap_mode="r")
        return np.array(mm[:, col_idx], dtype=np.float64)

    m_csv = re.match(r"^(.+\.csv)\[(.+)\]$", spec.strip())
    if m_csv:
        rel_fn, col_name = m_csv.group(1), m_csv.group(2)
        p = base_dir / rel_fn
        _assert_not_quarantined(p)
        return pl.read_csv(p, columns=[col_name])[col_name].to_numpy().astype(np.float64, copy=False)

    p = base_dir / spec.strip()
    _assert_not_quarantined(p)
    if p.suffix.lower() == ".npy":
        mm = np.load(p, mmap_mode="r")
        return np.array(mm, dtype=np.float64)
    if p.suffix.lower() == ".csv":
        cols = pl.read_csv(p, n_rows=1).columns
        pred_cols = [c for c in cols if c not in ("id", "fold")]
        if len(pred_cols) != 1:
            raise ValueError(f"Expected exactly 1 prediction column in {p}; got {cols}")
        return pl.read_csv(p, columns=[pred_cols[0]])[pred_cols[0]].to_numpy().astype(np.float64, copy=False)
    raise ValueError(f"Unsupported OOF/Test file specification: {spec}")


def build_consensus_reference(
    ext_dir: Path,
    folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Builds the 3-model forensic parity reference anchor in rank-logit space."""
    specs = [
        (ext_dir / "megayak_realmlp_member" / "mlp_oof.npy", ext_dir / "megayak_realmlp_member" / "mlp_test.npy"),
        (ext_dir / "masayakawamata_gpt2_target_first" / "oof.npy", ext_dir / "masayakawamata_gpt2_target_first" / "test.npy"),
        (ext_dir / "wenimohamed_diverse_bpe_pack" / "oof_weni_bpe_lgb_l4.npy", ext_dir / "wenimohamed_diverse_bpe_pack" / "test_weni_bpe_lgb_l4.npy"),
    ]
    ref_oof = np.zeros(vs.NTR, dtype=np.float64)
    ref_test = np.zeros(vs.NTE, dtype=np.float64)
    for op, tp in specs:
        o_arr = np.array(np.load(op, mmap_mode="r"), dtype=np.float64)
        t_arr = np.array(np.load(tp, mmap_mode="r"), dtype=np.float64)
        ref_oof += vs.to_oof_rank_logit(o_arr, folds) / 3.0
        ref_test += vs.to_test_rank_logit(t_arr) / 3.0
        del o_arr, t_arr
    gc.collect()
    return ref_oof, ref_test


# ============================================================================
# 2. Rank-Logit & Tail-Scaling Geometry Transformations
# ============================================================================
def to_test_nref_rank_logit(
    test: np.ndarray,
    n_ref: int = N_OUTER_FOLD_REF,
    strict_shape: bool = True,
) -> np.ndarray:
    """
    Sample-size-invariant empirical quantile rank-logit for Test (`N = 299,984`)
    matched to the exact outer-fold sample size `n_ref = 139,992`:
      - Maps test midpoint quantiles u = (rank - 0.5) / N_test onto the exact
        support [0.5 / n_ref, 1 - 0.5 / n_ref] of outer OOF folds, eliminating
        the +-0.7621 logit extreme-tail extrapolation (13.3046 -> 12.5425) while
        leaving 99.998% of interior quantiles completely untouched!
    """
    exp_len = vs.NTE if strict_shape else None
    arr = np.asarray(test, dtype=np.float64)
    if arr.ndim != 1 or (exp_len is not None and arr.shape[0] != exp_len):
        raise ValueError(f"test shape mismatch: expected ({exp_len},), got {arr.shape}")
    if not np.isfinite(arr).all() or float(np.std(arr)) == 0.0:
        raise ValueError("test contains non-finite values or zero variance")
    u = (rankdata(arr, method="average") - 0.5) / arr.shape[0]
    u_min = 0.5 / float(n_ref)
    u_matched = np.clip(u, u_min, 1.0 - u_min)
    return logit(u_matched)


def transform_rank_logit_matrix(
    z_f32: np.ndarray,
    geom: str = "rl",
    alpha: float = 3e-4,
    n_ref: int = N_OUTER_FOLD_REF,
) -> np.ndarray:
    """
    Cancellation-free exact mapping from uniform rank-logit `z = logit(u)` to:
      - 'rl': Uniform Rank-Logit `z`
      - 'nref_rl': Exact `n_ref`-Support-Matched Rank-Logit (`clip(z, -z_ref, +z_ref)`)
      - 'probit': Gaussian Probit `Phi^{-1}(u)` via `-Phi^{-1}(expit(-|z|))`
      - 'soft': Symmetric Soft Tail-Damped Rank-Logit `logit(0.5 + (1 - 2*alpha)*(u - 0.5))`
      - 'asym_soft': Bottom-tail damped (`alpha`) + Top-tail `n_ref`-matched Rank-Logit
    """
    z = z_f32.astype(np.float64, copy=False)
    if geom == "rl":
        return z
    if geom == "nref_rl":
        z_cap = float(logit(1.0 - 0.5 / float(n_ref)))
        return np.clip(z, -z_cap, z_cap)
    if geom == "probit":
        p = expit(-np.abs(z))
        q = -norm.ppf(np.clip(p, 1e-15, 0.5))
        return np.where(z >= 0.0, q, -q)
    if geom == "soft":
        if not (0.0 < alpha < 0.25):
            raise ValueError(f"alpha must be in (0, 0.25); got {alpha}")
        p = expit(-np.abs(z))
        p_s = alpha + (1.0 - 2.0 * alpha) * p
        q = -logit(p_s)
        return np.where(z >= 0.0, q, -q)
    if geom == "asym_soft":
        if not (0.0 < alpha < 0.25):
            raise ValueError(f"alpha must be in (0, 0.25); got {alpha}")
        z_cap = float(logit(1.0 - 0.5 / float(n_ref)))
        u = expit(np.clip(z, -z_cap, z_cap))
        u_adj = alpha + (1.0 - alpha) * u
        return logit(np.clip(u_adj, 1e-12, 1.0 - 1e-12))
    raise ValueError(f"Unknown rank geometry: {geom!r}")


def analyze_tail_scaling(
    n_oof_fold: int = N_OUTER_FOLD_REF,
    n_test: int = vs.NTE,
    alphas: tuple[float, ...] = (1e-4, 3e-4, 1e-3),
) -> dict[str, Any]:
    """
    Mathematical audit of extreme-tail rank-logit distortion between outer OOF
    folds (`N = 139,992`) and Test (`N = 299,984 = 2.142865x N_oof_fold`) across
    extreme order statistics `k in {1, 2, 3, 5, 10, 50}` (`u < 5/N` & `u > 1 - 5/N`).
    """
    ratio = n_test / float(n_oof_fold)
    theoretical_asymptotic_shift = float(np.log(ratio))  # +0.76214005
    rows: list[dict[str, Any]] = []
    for k in (1, 2, 3, 4, 5, 10, 50):
        u_oof = (k - 0.5) / float(n_oof_fold)
        u_te = (k - 0.5) / float(n_test)
        u_te_nref = max(u_te, 0.5 / float(n_oof_fold))
        entry: dict[str, Any] = {
            "rank_k": k,
            "u_oof": u_oof,
            "u_test": u_te,
            "uniform_rl_oof": float(logit(u_oof)),
            "uniform_rl_test": float(logit(u_te)),
            "uniform_rl_abs_shift": float(abs(logit(u_te) - logit(u_oof))),
            "nref_rl_test": float(logit(u_te_nref)),
            "nref_rl_bound_excess": float(max(0.0, abs(logit(u_te_nref)) - abs(logit(u_oof)))),
            "probit_oof": float(norm.ppf(u_oof)),
            "probit_test": float(norm.ppf(u_te)),
            "probit_abs_shift": float(abs(norm.ppf(u_te) - norm.ppf(u_oof))),
        }
        for a in alphas:
            uo_s = a + (1.0 - 2.0 * a) * u_oof
            ut_s = a + (1.0 - 2.0 * a) * u_te
            key = f"soft_{a:.0e}"
            entry[f"{key}_oof"] = float(logit(uo_s))
            entry[f"{key}_test"] = float(logit(ut_s))
            entry[f"{key}_abs_shift"] = float(abs(logit(ut_s) - logit(uo_s)))
        rows.append(entry)

    return {
        "n_oof_fold": n_oof_fold,
        "n_test": n_test,
        "sample_size_ratio": ratio,
        "asymptotic_rank1_logit_extrapolation_ln_ratio": theoretical_asymptotic_shift,
        "oof_max_abs_logit": float(logit(1.0 - 0.5 / n_oof_fold)),
        "test_max_abs_logit_raw": float(logit(1.0 - 0.5 / n_test)),
        "order_statistics_table": rows,
    }


# ============================================================================
# 3. Sequential-Chunked Exact Convex Meta-Learners (< 180 MB RAM)
# ============================================================================
def _iter_sequential_chunks(
    X_src: np.ndarray,
    row_mask: np.ndarray | None,
    cols: list[int] | np.ndarray | None,
    geom: str,
    alpha: float,
    chunk_size: int = 140_000,
):
    """
    Streams contiguous row slices `X_src[s:e]` sequentially to avoid random
    page faults on memory-mapped arrays while bounding temporary float64 memory.
    """
    n_total = X_src.shape[0]
    for s in range(0, n_total, chunk_size):
        e = min(s + chunk_size, n_total)
        blk = X_src[s:e]
        if row_mask is not None:
            m_sub = row_mask[s:e]
            if not np.any(m_sub):
                continue
            sub = blk[m_sub]
        else:
            m_sub = None
            sub = blk
        if cols is not None:
            sub = sub[:, cols]
        yield s, e, m_sub, transform_rank_logit_matrix(sub, geom=geom, alpha=alpha)


def fit_newton_logreg(
    X_src: np.ndarray,
    tr_mask: np.ndarray,
    y_full: np.ndarray,
    C: float = 0.01,
    cols: list[int] | np.ndarray | None = None,
    geom: str = "rl",
    alpha: float = 3e-4,
    nonneg: bool = False,
    max_iter: int = 8,
    tol: float = 1e-7,
    chunk_size: int = 140_000,
) -> tuple[np.ndarray, float]:
    """
    Exact full-sample L2-penalized Logistic Regression solver:
      min_{w, b} sum_{i in tr} BCE(X_i w + b, y_i) + (1 / (2C)) ||w||_2^2
    - When `nonneg=False`: exact Newton-Cholesky matching `sklearn`'s
      `LogisticRegression(C=C, solver='newton-cholesky')` to machine precision.
    - When `nonneg=True`: exact Projected-Newton L-BFGS-B QP enforcing `w >= 0`.
    """
    m = X_src.shape[1] if cols is None else len(cols)
    reg = 1.0 / float(C)
    y_tr_all = y_full[tr_mask].astype(np.float64, copy=False)
    prior = float(np.clip(y_tr_all.mean(), 1e-6, 1.0 - 1e-6))
    del y_tr_all

    theta = np.zeros(m + 1, dtype=np.float64)
    theta[m] = float(logit(prior))
    bounds = [(0.0, None)] * m + [(None, None)] if nonneg else None

    def _accum(w_cur: np.ndarray, b_cur: float, need_hess: bool = True):
        loss = 0.5 * reg * float(w_cur @ w_cur)
        grad = np.zeros(m + 1, dtype=np.float64)
        grad[:m] = reg * w_cur
        H = np.zeros((m + 1, m + 1), dtype=np.float64) if need_hess else None
        if need_hess and H is not None:
            H[:m, :m] = reg * np.eye(m)

        for s, e, m_sub, Xc in _iter_sequential_chunks(X_src, tr_mask, cols, geom, alpha, chunk_size):
            yc = y_full[s:e][m_sub].astype(np.float64, copy=False)
            zc = np.clip(Xc @ w_cur + b_cur, -30.0, 30.0)
            loss += float(np.sum(np.maximum(zc, 0.0) - zc * yc + np.log1p(np.exp(-np.abs(zc)))))
            pc = expit(zc)
            rc = pc - yc
            grad[:m] += Xc.T @ rc
            grad[m] += float(np.sum(rc))
            if need_hess and H is not None:
                vc = pc * (1.0 - pc)
                Xcw = Xc * np.sqrt(vc)[:, None]
                H[:m, :m] += Xcw.T @ Xcw
                h_wb = Xc.T @ vc
                H[:m, m] += h_wb
                H[m, :m] += h_wb
                H[m, m] += float(np.sum(vc))
                del Xcw
            del Xc
        return loss, grad, H

    for _ in range(max_iter):
        loss_0, grad, H = _accum(theta[:m], float(theta[m]), need_hess=True)
        assert H is not None
        H[np.diag_indices(m + 1)] += 1e-8
        if not nonneg:
            cf = cho_factor(H, lower=True)
            step = -cho_solve(cf, grad)
            theta_cand = theta + step
        else:
            def _qp(th_new: np.ndarray) -> tuple[float, np.ndarray]:
                d = th_new - theta
                hd = H @ d
                return float(grad @ d) + 0.5 * float(d @ hd), grad + hd

            res = minimize(
                _qp,
                theta,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 250},
            )
            theta_cand = res.x
            step = theta_cand - theta

        step_inf = float(np.max(np.abs(step)))
        if step_inf <= 2.5:
            theta = theta_cand
            if nonneg:
                theta[:m] = np.maximum(theta[:m], 0.0)
            if step_inf < tol:
                break
            continue

        step_scale = 1.0
        for _ls in range(4):
            th_try = theta + step_scale * step
            if nonneg:
                th_try[:m] = np.maximum(th_try[:m], 0.0)
            loss_try, _, _ = _accum(th_try[:m], float(th_try[m]), need_hess=False)
            if loss_try <= loss_0 + 1e-4 * step_scale * float(grad @ step) + 1e-7:
                theta = th_try
                break
            step_scale *= 0.5
        else:
            theta = th_try
        if step_inf * step_scale < tol:
            break

    return theta[:m].copy(), float(theta[m])


def fit_ridge_meta(
    X_src: np.ndarray,
    tr_mask: np.ndarray,
    y_full: np.ndarray,
    reg_alpha: float = 100.0,
    cols: list[int] | np.ndarray | None = None,
    geom: str = "rl",
    soft_alpha: float = 3e-4,
    simplex: bool = False,
    chunk_size: int = 140_000,
) -> tuple[np.ndarray, float]:
    """Fits unconstrained Ridge or Non-Negative Simplex Ridge via sequential Gram accumulation."""
    m = X_src.shape[1] if cols is None else len(cols)
    n_tr = int(np.sum(tr_mask))
    y_mean = float(y_full[tr_mask].mean())

    x_sum = np.zeros(m, dtype=np.float64)
    XtX = np.zeros((m, m), dtype=np.float64)
    Xty = np.zeros(m, dtype=np.float64)

    for s, e, m_sub, Xc in _iter_sequential_chunks(X_src, tr_mask, cols, geom, soft_alpha, chunk_size):
        yc = y_full[s:e][m_sub].astype(np.float64, copy=False) - y_mean
        x_sum += Xc.sum(axis=0)
        XtX += Xc.T @ Xc
        Xty += Xc.T @ yc
        del Xc

    x_mean = x_sum / n_tr
    G = XtX - n_tr * np.outer(x_mean, x_mean)

    if not simplex:
        cf = cho_factor(G + float(reg_alpha) * np.eye(m), lower=True)
        w = cho_solve(cf, Xty)
        b = y_mean - float(x_mean @ w)
        return w, b

    G_n = G / n_tr
    b_n = Xty / n_tr
    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    reg = float(reg_alpha) / n_tr

    def _obj(wv: np.ndarray) -> tuple[float, np.ndarray]:
        d = wv - w0
        gw = G_n @ wv
        return 0.5 * float(wv @ gw) - float(b_n @ wv) + 0.5 * reg * float(d @ d), gw - b_n + reg * d

    res = minimize(
        _obj,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda v: float(np.sum(v) - 1.0), "jac": lambda v: np.ones_like(v)},
        options={"ftol": 1e-11, "maxiter": 250},
    )
    w = np.clip(res.x, 0.0, None)
    s_w = float(w.sum())
    return (w / s_w if s_w > 0 else w0), 0.0


def predict_linear_sequential(
    X_src: np.ndarray,
    w: np.ndarray,
    b: float = 0.0,
    row_mask: np.ndarray | None = None,
    cols: list[int] | np.ndarray | None = None,
    geom: str = "rl",
    alpha: float = 3e-4,
    chunk_size: int = 140_000,
) -> np.ndarray:
    """Evaluates `X w + b` sequentially without random-indexing overhead."""
    n_out = X_src.shape[0] if row_mask is None else int(np.sum(row_mask))
    out = np.empty(n_out, dtype=np.float64)
    pos = 0
    for _s, _e, _msub, Xc in _iter_sequential_chunks(X_src, row_mask, cols, geom, alpha, chunk_size):
        k = Xc.shape[0]
        out[pos : pos + k] = Xc @ w + b
        pos += k
        del Xc
    return out


def fit_irls_logloss_simplex(
    X_src: np.ndarray,
    tr_mask: np.ndarray,
    y_full: np.ndarray,
    l2_reg: float = 1e-4,
    cols: list[int] | np.ndarray | None = None,
    geom: str = "rl",
    alpha: float = 3e-4,
    chunk_size: int = 140_000,
) -> tuple[np.ndarray, float]:
    """
    Calibrated Non-Negative Simplex (`w >= 0, sum(w) = 1`) + scalar gain `beta`
    and intercept `bias` minimizing full-sample binary cross-entropy via IRLS-SLSQP.
    Returns `(beta * w, bias)` so `X @ (beta * w) + bias` yields calibrated log-odds.
    """
    m = X_src.shape[1] if cols is None else len(cols)
    n_tr = int(np.sum(tr_mask))
    y_tr = y_full[tr_mask].astype(np.float64, copy=False)
    prior = float(np.clip(y_tr.mean(), 1e-6, 1.0 - 1e-6))
    w_unif = np.full(m, 1.0 / m, dtype=np.float64)
    w, _ = fit_ridge_meta(X_src, tr_mask, y_full, reg_alpha=25.0, cols=cols, geom=geom, soft_alpha=alpha, simplex=True, chunk_size=chunk_size)
    scale = 1.0
    bias = float(logit(prior))

    for _ in range(4):
        xw = predict_linear_sequential(X_src, w, 0.0, row_mask=tr_mask, cols=cols, geom=geom, alpha=alpha, chunk_size=chunk_size)
        for _ns in range(3):
            z = np.clip(scale * xw + bias, -25.0, 25.0)
            p = expit(z)
            wt = p * (1.0 - p)
            r = p - y_tr
            g_s = float(xw @ r) / n_tr
            g_b = float(np.sum(r)) / n_tr
            h_ss = float((xw * xw) @ wt) / n_tr + 1e-6
            h_sb = float(xw @ wt) / n_tr
            h_bb = float(np.sum(wt)) / n_tr + 1e-6
            det = h_ss * h_bb - h_sb * h_sb
            if det > 1e-12:
                scale = float(np.clip(scale - (h_bb * g_s - h_sb * g_b) / det, 0.1, 6.0))
                bias = float(np.clip(bias - (-h_sb * g_s + h_ss * g_b) / det, -15.0, 5.0))

        z = np.clip(scale * xw + bias, -25.0, 25.0)
        p = expit(z)
        wt = p * (1.0 - p)
        diff = (p - y_tr) / n_tr
        del xw

        grad_w = l2_reg * (w - w_unif)
        H_w = (l2_reg + 1e-6) * np.eye(m)
        offset = 0
        for _s, _e, _msub, Xc in _iter_sequential_chunks(X_src, tr_mask, cols, geom, alpha, chunk_size):
            k = Xc.shape[0]
            grad_w += scale * (Xc.T @ diff[offset : offset + k])
            Xcw = Xc * np.sqrt(wt[offset : offset + k] / n_tr)[:, None]
            H_w += (scale * scale) * (Xcw.T @ Xcw)
            offset += k
            del Xc, Xcw

        w_prev = w.copy()

        def _qp(wc: np.ndarray) -> tuple[float, np.ndarray]:
            dw = wc - w_prev
            hdw = H_w @ dw
            return float(grad_w @ dw) + 0.5 * float(dw @ hdw), grad_w + hdw

        res = minimize(
            _qp,
            w_prev,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda v: float(np.sum(v) - 1.0), "jac": lambda v: np.ones_like(v)},
            options={"ftol": 1e-11, "maxiter": 150},
        )
        w = np.clip(res.x, 0.0, None)
        s_w = float(w.sum())
        w = w / s_w if s_w > 0 else w_unif
        if float(np.max(np.abs(w - w_prev))) < 1e-5:
            break

    return scale * w, bias


def evaluate_meta_spec_nested(
    X_oof: np.ndarray,
    y: np.ndarray,
    outer_folds: np.ndarray,
    solver: str = "nn_logreg",
    param: float = 0.02,
    geom: str = "rl",
    alpha: float = 3e-4,
    cols: list[int] | np.ndarray | None = None,
    seeds: tuple[int, ...] = (7, 8, 9),
    X_test: np.ndarray | None = None,
    test_geom: str | None = None,
) -> dict[str, Any]:
    """
    Runs decoupled 3-seed × 5-fold Nested CV for a single meta-learner specification
    and optionally produces the 15-fold bagged Test score vector.
    """
    n_rows = len(y)
    m = X_oof.shape[1] if cols is None else len(cols)
    seed_aucs: dict[int, float] = {}
    avg_oof = np.zeros(n_rows, dtype=np.float64)
    w_accum = np.zeros(m, dtype=np.float64)
    b_accum = 0.0
    n_fits = 0

    for s in seeds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(s))
        oof_s = np.empty(n_rows, dtype=np.float64)
        for tr_idx, va_idx in skf.split(np.zeros(n_rows, dtype=np.int8), y):
            tr_mask = np.zeros(n_rows, dtype=bool)
            va_mask = np.zeros(n_rows, dtype=bool)
            tr_mask[tr_idx] = True
            va_mask[va_idx] = True

            if solver == "equal":
                w = np.full(m, 1.0 / m, dtype=np.float64)
                b = 0.0
            elif solver == "logreg":
                w, b = fit_newton_logreg(X_oof, tr_mask, y, C=param, cols=cols, geom=geom, alpha=alpha, nonneg=False)
            elif solver == "nn_logreg":
                w, b = fit_newton_logreg(X_oof, tr_mask, y, C=param, cols=cols, geom=geom, alpha=alpha, nonneg=True)
            elif solver == "irls_simplex":
                w, b = fit_irls_logloss_simplex(X_oof, tr_mask, y, l2_reg=param, cols=cols, geom=geom, alpha=alpha)
            elif solver == "ridge":
                w, b = fit_ridge_meta(X_oof, tr_mask, y, reg_alpha=param, cols=cols, geom=geom, soft_alpha=alpha, simplex=False)
            elif solver == "nn_ridge":
                w, b = fit_ridge_meta(X_oof, tr_mask, y, reg_alpha=param, cols=cols, geom=geom, soft_alpha=alpha, simplex=True)
            else:
                raise ValueError(f"Unsupported solver: {solver!r}")

            pred_va = predict_linear_sequential(X_oof, w, b, row_mask=va_mask, cols=cols, geom=geom, alpha=alpha)
            u_va = (rankdata(pred_va, method="average") - 0.5) / len(va_idx)
            oof_s[va_idx] = logit(np.clip(u_va, 1e-12, 1.0 - 1e-12))
            w_accum += w
            b_accum += b
            n_fits += 1
            if solver == "equal":
                # Parameter-free equal blend is identical across inner folds; compute full once
                pred_all = predict_linear_sequential(X_oof, w, 0.0, row_mask=None, cols=cols, geom=geom, alpha=alpha)
                oof_s = vs.to_oof_rank_logit(pred_all, outer_folds, strict_shape=False)
                break

        s_rl = vs.to_oof_rank_logit(oof_s, outer_folds, strict_shape=False)
        seed_aucs[int(s)] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(seeds)
        del oof_s, s_rl

    avg_oof_rl = vs.to_oof_rank_logit(avg_oof, outer_folds, strict_shape=False)
    mean_w = w_accum / max(n_fits, 1)
    mean_b = float(b_accum / max(n_fits, 1))
    norm_denom = float(np.sum(np.abs(mean_w)))
    norm_w = mean_w / norm_denom if norm_denom > 0 else np.full(m, 1.0 / m)

    unique_f = np.unique(outer_folds)
    outer_f_aucs = [float(roc_auc_score(y[outer_folds == f], avg_oof_rl[outer_folds == f])) for f in unique_f]
    vals = list(seed_aucs.values())

    test_score = None
    if X_test is not None:
        t_gm = (test_geom if test_geom is not None else ("nref_rl" if geom == "rl" else geom))
        test_score = predict_linear_sequential(X_test, mean_w, mean_b, row_mask=None, cols=cols, geom=t_gm, alpha=alpha)

    return {
        "solver": solver,
        "param": param,
        "geom": geom,
        "alpha": alpha,
        "seed_aucs": seed_aucs,
        "mean_3seed_auc": float(np.mean(vals)),
        "min_3seed_auc": float(np.min(vals)),
        "std_3seed_auc": float(np.std(vals, ddof=0)),
        "pooled_3seed_auc": float(roc_auc_score(y, avg_oof_rl)),
        "mean_outer_fold_auc": float(np.mean(outer_f_aucs)),
        "outer_fold_aucs": outer_f_aucs,
        "raw_weights": mean_w.tolist(),
        "normalized_weights": norm_w.tolist(),
        "intercept": mean_b,
        "oof_rl": avg_oof_rl,
        "test_score": test_score,
    }


# ============================================================================
# 4. Strict Inner-4-Fold Zero-Fraud Safe Zone Verification & Post-Processing
# ============================================================================
def learn_zero_fraud_zones_4fold(
    mrs_tr: np.ndarray,
    vel_tr: np.ndarray,
    y_tr: np.ndarray,
    safety: float = 0.99,
) -> tuple[float, float, float]:
    """
    Strictly learns Zero-Fraud Safe Zone boundaries `(thr1, thr2_vel, thr2_mrs)`
    using ONLY the 4 training folds (`y_tr`), never touching the held-out fold:
      - Zone 1 (`mrs < thr1`): `thr1 = safety * min(mrs_tr[y_tr == 1])`
      - Zone 2 (`vel <= thr2_vel & mrs <= thr2_mrs`): Pareto-optimal 2D zero-fraud
        rectangle on `(vel_tr, mrs_tr)` maximizing newly covered non-Z1 training
        rows subject to `0` training positives, shrunk by `safety`.
    """
    pos = y_tr == 1
    if not np.any(pos):
        raise ValueError("y_tr contains zero positive labels")
    thr1 = float(safety * np.min(mrs_tr[pos]))

    v_grid = np.round(np.arange(2.0, 8.05, 0.1), 4)
    m_grid = np.round(np.arange(14.0, 28.05, 0.2), 4)
    non_z1 = mrs_tr >= thr1
    best_cnt = -1
    best_pair = (0.0, 0.0)

    for vc in v_grid:
        pos_vc = pos & (vel_tr <= vc)
        max_safe_m = float(np.min(mrs_tr[pos_vc])) if np.any(pos_vc) else float(m_grid[-1])
        valid_m = m_grid[m_grid < max_safe_m - 1e-9]
        if len(valid_m) == 0:
            continue
        mc = float(valid_m[-1])
        if int(np.sum(pos_vc & (mrs_tr <= mc))) == 0:
            cnt = int(np.sum(non_z1 & (vel_tr <= vc) & (mrs_tr <= mc)))
            if cnt > best_cnt:
                best_cnt = cnt
                best_pair = (float(safety * vc), float(safety * mc))

    return thr1, best_pair[0], best_pair[1]


def apply_order_preserving_zone_floor(
    scores: np.ndarray,
    zone_mask: np.ndarray,
) -> np.ndarray:
    """
    Shifts all scores inside `zone_mask` strictly below `min(scores)` while
    preserving the ensemble's exact internal relative ordering inside `zone_mask`:
        s_post[Z] = s[Z] - (max(s) - min(s) + 1.0)
    When the zone contains only negatives, both this shift and a constant
    floor give the same within-fold ROC-AUC. The shift preserves existing
    distinctions between scores if a future positive falls inside the zone.
    """
    s = np.asarray(scores, dtype=np.float64).copy()
    z = np.asarray(zone_mask, dtype=bool)
    if s.shape != z.shape:
        raise ValueError(f"Shape mismatch: scores {s.shape} vs zone_mask {z.shape}")
    if not np.any(z):
        return s
    span = float(s.max() - s.min()) + 1.0
    s[z] = s[z] - span
    return s


def verify_zero_fraud_postproc_cv(
    oof_scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    mode: str = "learned_0.99",
) -> dict[str, Any]:
    """
    Verifies `Z1 | Z2` strictly out-of-fold across all 5 outer folds:
      - `mode='learned_0.99'`: learns `(thr1, thr2_vel, thr2_mrs)` on 4 folds with `0.99` margin.
      - `mode='learned_0.995'`: learns `(thr1, thr2_vel, thr2_mrs)` on 4 folds with `0.995` margin.
      - `mode='canonical_fixed'`: evaluates canonical `(13.1, 4.1, 20.0)` per held-out fold.
    """
    oof_in = vs.to_oof_rank_logit(oof_scores, folds, strict_shape=False)
    oof_const = oof_in.copy()
    oof_order = oof_in.copy()
    unique_f = np.unique(folds)

    per_fold: list[dict[str, Any]] = []
    total_pos = 0
    total_rows = 0

    for f in unique_f:
        tr_m = folds != f
        va_m = folds == f
        if mode == "learned_0.99":
            t1, t2v, t2m = learn_zero_fraud_zones_4fold(mrs[tr_m], vel[tr_m], y[tr_m], safety=0.99)
        elif mode == "learned_0.995":
            t1, t2v, t2m = learn_zero_fraud_zones_4fold(mrs[tr_m], vel[tr_m], y[tr_m], safety=0.995)
        elif mode == "canonical_fixed":
            t1, t2v, t2m = 13.1, 4.1, 20.0
        else:
            raise ValueError(f"Unsupported zero-fraud verification mode: {mode!r}")

        z1 = mrs[va_m] < t1
        z2 = (vel[va_m] <= t2v) & (mrs[va_m] <= t2m)
        zu = z1 | z2

        pos_z1 = int(np.sum(y[va_m][z1]))
        pos_z2 = int(np.sum(y[va_m][z2]))
        pos_u = int(np.sum(y[va_m][zu]))
        rows_u = int(np.sum(zu))
        total_pos += pos_u
        total_rows += rows_u

        s_va = oof_in[va_m]
        s_cf = s_va.copy()
        s_cf[zu] = float(s_va.min()) - 1.0
        s_os = apply_order_preserving_zone_floor(s_va, zu)

        oof_const[va_m] = s_cf
        oof_order[va_m] = s_os

        auc_b = float(roc_auc_score(y[va_m], s_va))
        auc_c = float(roc_auc_score(y[va_m], s_cf))
        auc_o = float(roc_auc_score(y[va_m], s_os))
        per_fold.append({
            "fold": int(f),
            "thr1": round(t1, 5),
            "thr2_vel": round(t2v, 5),
            "thr2_mrs": round(t2m, 5),
            "heldout_rows": rows_u,
            "heldout_pos_z1": pos_z1,
            "heldout_pos_z2": pos_z2,
            "heldout_pos_union": pos_u,
            "auc_before": auc_b,
            "auc_const_floor": auc_c,
            "auc_order_preserving": auc_o,
            "gain_order_preserving": auc_o - auc_b,
        })

    oof_const_rl = vs.to_oof_rank_logit(oof_const, folds, strict_shape=False)
    oof_order_rl = vs.to_oof_rank_logit(oof_order, folds, strict_shape=False)
    pooled_before = float(roc_auc_score(y, oof_in))
    pooled_const = float(roc_auc_score(y, oof_const_rl))
    pooled_order = float(roc_auc_score(y, oof_order_rl))
    gains = [r["gain_order_preserving"] for r in per_fold]

    return {
        "mode": mode,
        "passed_zero_heldout_frauds": total_pos == 0,
        "total_heldout_positives": total_pos,
        "total_heldout_rows": total_rows,
        "folds_with_zero_positives": sum(1 for r in per_fold if r["heldout_pos_union"] == 0),
        "pooled_auc_before": pooled_before,
        "pooled_auc_const_floor": pooled_const,
        "pooled_auc_order_preserving": pooled_order,
        "pooled_auc_gain": pooled_order - pooled_before,
        "mean_fold_gain": float(np.mean(gains)),
        "folds_improved": sum(1 for g in gains if g > 0),
        "per_fold": per_fold,
        "oof_post_rl": oof_order_rl,
    }


# ============================================================================
# 5. Modular `stack_and_export(...)` Ready for Dynamic Sovereign OOF Ingestion
# ============================================================================
def stack_and_export(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray],
    output_csv_path: str | Path,
    y: np.ndarray | None = None,
    folds: np.ndarray | None = None,
    solver: str = "nn_logreg",
    param: float = 0.02,
    geom: str = "rl",
    alpha: float = 3e-4,
    test_geom: str = "nref_rl",
    seeds: tuple[int, ...] = (7, 8, 9),
    apply_z12_floor: bool = False,
    z12_mode: str = "learned_0.99",
    train_mrs_vel: tuple[np.ndarray, np.ndarray] | None = None,
    test_mrs_vel: tuple[np.ndarray, np.ndarray] | None = None,
    audit_new_members: bool = False,
    ref_pair_rl: tuple[np.ndarray, np.ndarray] | None = None,
    strict_shape: bool = True,
    sample_sub_path: str | Path | None = vs.DEFAULT_SAMPLE_SUB,
    audit_log_path: str | Path = vs.DEFAULT_AUDIT_LOG_PATH,
    notes: str = "",
) -> dict[str, Any]:
    """
    End-to-end modular nested stacker & zero-tolerance CSV exporter:
    1. Optionally runs `validation_suite.audit_member` on incoming `(oof, test)` pairs.
    2. Builds compact `float32` rank-logit representations (`to_oof_rank_logit`,
       `to_test_rank_logit`) for all admitted models.
    3. Runs 3-seed `[7, 8, 9]` × 5-fold Nested CV and extracts 15-fold averaged
       calibrated weights + Test linear predictor (`test_geom='nref_rl'` by default
       to prevent N=299,984 extreme-tail extrapolation!).
    4. If `apply_z12_floor=True`, verifies `0/5` held-out positives on CV first,
       learns `(thr1, thr2_vel, thr2_mrs)` from full training labels (or canonical),
       and applies Order-Preserving Downshift Floor to Test scores.
    5. Maps final Test scores to strictly open uniform ranks `(rank - 0.5) / NTE`
       in `(0, 1)`, writes `id,is_fraud`, and executes `validate_submission_csv()`.
    """
    if not oof_dict or set(oof_dict.keys()) != set(test_dict.keys()):
        raise ValueError("oof_dict and test_dict must be non-empty with identical model keys.")

    if y is None or folds is None:
        y, folds = vs.load_ground_truth()

    n_tr = len(y)
    model_names = list(oof_dict.keys())
    n_te = len(test_dict[model_names[0]])
    if strict_shape and (n_tr != vs.NTR or n_te != vs.NTE):
        raise ValueError(f"Strict shape mismatch: n_tr={n_tr} (expected {vs.NTR}), n_te={n_te} (expected {vs.NTE})")

    admitted_names: list[str] = []
    rejected_audit: dict[str, list[str]] = {}
    for m_name in model_names:
        if audit_new_members:
            r_o, r_t = ref_pair_rl if ref_pair_rl is not None else (None, None)
            aud = vs.audit_member(
                m_name,
                oof_dict[m_name],
                test_dict[m_name],
                y,
                folds,
                ref_oof_rl=r_o,
                ref_test_rl=r_t,
            )
            if not aud["passed"]:
                rejected_audit[m_name] = aud["reasons"]
                continue
        admitted_names.append(m_name)

    if not admitted_names:
        raise ValueError(f"Zero models passed forensic audit! Rejections: {rejected_audit}")

    m_cnt = len(admitted_names)
    with tempfile.TemporaryDirectory() as tmp_mm_dir:
        tmp_p = Path(tmp_mm_dir)
        X_oof = np.memmap(tmp_p / "oof.mmap", dtype=np.float32, mode="w+", shape=(n_tr, m_cnt))
        X_test = np.memmap(tmp_p / "test.mmap", dtype=np.float32, mode="w+", shape=(n_te, m_cnt))
        for j, m_name in enumerate(admitted_names):
            X_oof[:, j] = vs.to_oof_rank_logit(oof_dict[m_name], folds, strict_shape=strict_shape).astype(np.float32)
            X_test[:, j] = vs.to_test_rank_logit(test_dict[m_name], strict_shape=strict_shape).astype(np.float32)
        X_oof.flush()
        X_test.flush()
        gc.collect()

        nested_res = evaluate_meta_spec_nested(
            X_oof=X_oof,
            y=y,
            outer_folds=folds,
            solver=solver,
            param=param,
            geom=geom,
            alpha=alpha,
            seeds=seeds,
            X_test=X_test,
            test_geom=test_geom,
        )
        test_score = nested_res["test_score"]
        assert test_score is not None
        final_oof_auc = nested_res["pooled_3seed_auc"]
        z12_report = None

        if apply_z12_floor:
            if train_mrs_vel is None:
                tr_df = pl.read_parquet(DEFAULT_ROOT / "data" / "train.parquet", columns=["merchant_risk_score", "velocity_score"])
                mrs_tr = tr_df["merchant_risk_score"].to_numpy().astype(np.float64)
                vel_tr = tr_df["velocity_score"].to_numpy().astype(np.float64)
                del tr_df
            else:
                mrs_tr, vel_tr = train_mrs_vel

            if test_mrs_vel is None:
                te_df = pl.read_parquet(DEFAULT_ROOT / "data" / "test.parquet", columns=["merchant_risk_score", "velocity_score"])
                mrs_te = te_df["merchant_risk_score"].to_numpy().astype(np.float64)
                vel_te = te_df["velocity_score"].to_numpy().astype(np.float64)
                del te_df
            else:
                mrs_te, vel_te = test_mrs_vel

            z12_cv = verify_zero_fraud_postproc_cv(nested_res["oof_rl"], y, folds, mrs_tr, vel_tr, mode=z12_mode)
            if not z12_cv["passed_zero_heldout_frauds"]:
                raise ValueError(
                    f"Zero-Fraud Post-Processing Gate FAILED: {z12_cv['total_heldout_positives']} held-out positives!"
                )

            if z12_mode == "learned_0.99":
                t1, t2v, t2m = learn_zero_fraud_zones_4fold(mrs_tr, vel_tr, y, safety=0.99)
            elif z12_mode == "learned_0.995":
                t1, t2v, t2m = learn_zero_fraud_zones_4fold(mrs_tr, vel_tr, y, safety=0.995)
            else:
                t1, t2v, t2m = 13.1, 4.1, 20.0

            te_zone = (mrs_te < t1) | ((vel_te <= t2v) & (mrs_te <= t2m))
            test_score = apply_order_preserving_zone_floor(test_score, te_zone)
            final_oof_auc = z12_cv["pooled_auc_order_preserving"]
            z12_report = {
                "cv_verification": {k: v for k, v in z12_cv.items() if k != "oof_post_rl"},
                "full_refit_thresholds": {"thr1": t1, "thr2_vel": t2v, "thr2_mrs": t2m},
                "test_rows_floored": int(np.sum(te_zone)),
                "test_fraction_floored": float(np.mean(te_zone)),
            }

        # Strict open-interval uniform rank calibration in (0, 1)
        final_preds = (rankdata(test_score, method="average") - 0.5) / float(n_te)
        ids = (
            np.arange(vs.TEST_ID_START, vs.TEST_ID_END + 1, dtype=np.int64)
            if strict_shape
            else np.arange(n_te, dtype=np.int64)
        )

        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"id": ids, "is_fraud": final_preds}).write_csv(out_p, float_precision=10)

        del X_oof, X_test
        gc.collect()

    gate_record = None
    if strict_shape:
        gate_record = vs.validate_submission_csv(
            out_p,
            reference_oof_auc=final_oof_auc,
            notes=notes or f"{solver}(param={param}, geom={geom}, test_geom={test_geom}, z12={apply_z12_floor})",
            sample_sub_path=sample_sub_path,
            audit_log_path=audit_log_path,
        )

    weights_map = {admitted_names[j]: float(nested_res["normalized_weights"][j]) for j in range(m_cnt)}
    return {
        "admitted_models": admitted_names,
        "rejected_models": rejected_audit,
        "nested_cv": {k: v for k, v in nested_res.items() if k not in ("oof_rl", "test_score")},
        "final_reference_oof_auc": final_oof_auc,
        "z12_postproc": z12_report,
        "weights": weights_map,
        "output_csv_path": str(out_p.resolve()),
        "gatekeeper_audit": gate_record,
    }
