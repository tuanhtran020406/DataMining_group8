"""
Zero-Tolerance Cross-Validation, Forensic OOF Parity & Submission Gatekeeper
for Kaggle Playground Series S6E11 (Predicting Credit Card Fraud).

Validation steps:
- Low-memory execution (< 150 MB peak RAM; Polars column projection + explicit GC).
- Canonical fold verification against StratifiedKFold(5, shuffle=True, random_state=42).
- Strictly within-outer-fold uniform rank-logit and soft rank-logit transformations.
- Forensic OOF-vs-Test parity auditing (catches fold-0 leaks, row misalignment,
  HeteroForecast / Public-LB-probed test perturbations, and test-only zone hacks).
- Decoupled Nested 5-Fold Level-2 Stacking across 3 independent seeds [7, 8, 9].
- Zero-tolerance submission CSV gatekeeper + automated Markdown audit logging.
"""

from __future__ import annotations

import gc
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import ks_2samp, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ============================================================================
# Ground-Truth Competition Constants & Workspace Paths
# ============================================================================
NTR: int = 699_960
NTE: int = 299_984
N_POSITIVES: int = 11_689
TRAIN_PRIOR: float = N_POSITIVES / NTR  # 0.01670009714840848
TEST_ID_START: int = 699_960
TEST_ID_END: int = 999_943  # 699_960 + 299_984 - 1
N_OUTER_FOLDS: int = 5
CANONICAL_SEED: int = 42

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = DEFAULT_ROOT / "data"
DEFAULT_FOLDS_PATH = DEFAULT_DATA_DIR / "folds.parquet"
DEFAULT_TRAIN_PARQUET = DEFAULT_DATA_DIR / "train.parquet"
DEFAULT_TRAIN_CSV = DEFAULT_DATA_DIR / "train.csv"
DEFAULT_SAMPLE_SUB = DEFAULT_DATA_DIR / "sample_submission.csv"
DEFAULT_AUDIT_LOG_PATH = DEFAULT_ROOT / "submissions" / "SUBMISSION_AUDIT_LOG.md"

# Theoretical std of logit(Uniform(0, 1)) = pi / sqrt(3)
LOGIT_UNIFORM_STD: float = float(np.pi / np.sqrt(3.0))


# ============================================================================
# 1. Canonical Fold Verification & Lean Ground-Truth Loader
# ============================================================================
def load_ground_truth(
    folds_path: str | Path = DEFAULT_FOLDS_PATH,
    train_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads (y, fold_5) using minimal column projection (< 5 MB peak RAM).
    Returns y as int8 (699,960,) and fold_5 as int8 (699,960,).
    """
    folds_p = Path(folds_path)
    if not folds_p.is_file():
        raise FileNotFoundError(f"Master folds file not found: {folds_p}")

    if train_path is None:
        train_p = DEFAULT_TRAIN_PARQUET if DEFAULT_TRAIN_PARQUET.is_file() else DEFAULT_TRAIN_CSV
    else:
        train_p = Path(train_path)
    if not train_p.is_file():
        raise FileNotFoundError(f"Training ground-truth file not found: {train_p}")

    folds_df = pl.read_parquet(folds_p, columns=["fold_5"])
    fold_5 = folds_df["fold_5"].to_numpy().astype(np.int8, copy=False)
    del folds_df

    if train_p.suffix.lower() == ".parquet":
        tr_df = pl.read_parquet(train_p, columns=["is_fraud"])
    else:
        tr_df = pl.read_csv(train_p, columns=["is_fraud"])
    y = tr_df["is_fraud"].to_numpy().astype(np.int8, copy=False)
    del tr_df
    gc.collect()
    return y, fold_5


def verify_folds(
    folds_path: str | Path = DEFAULT_FOLDS_PATH,
    train_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Confirms folds.parquet['fold_5'] matches
    StratifiedKFold(n_splits=5, shuffle=True, random_state=42) row-for-row
    on natural train.csv order (699,960 rows, 11,689 positives).

    Raises ValueError if ANY contractual invariant is violated.
    """
    folds_p = Path(folds_path)
    if not folds_p.is_file():
        raise FileNotFoundError(f"Master folds file not found: {folds_p}")

    if train_path is None:
        train_p = DEFAULT_TRAIN_PARQUET if DEFAULT_TRAIN_PARQUET.is_file() else DEFAULT_TRAIN_CSV
    else:
        train_p = Path(train_path)
    if not train_p.is_file():
        raise FileNotFoundError(f"Training file not found: {train_p}")

    folds_df = pl.read_parquet(folds_p)
    if "id" not in folds_df.columns or "fold_5" not in folds_df.columns:
        raise ValueError(f"folds.parquet missing required columns ['id', 'fold_5']; got {folds_df.columns}")

    if len(folds_df) != NTR:
        raise ValueError(f"folds.parquet row count mismatch: expected {NTR}, got {len(folds_df)}")

    fold_ids = folds_df["id"].to_numpy()
    fold_5 = folds_df["fold_5"].to_numpy().astype(np.int32, copy=False)
    has_fold_10 = "fold_10" in folds_df.columns
    del folds_df

    if train_p.suffix.lower() == ".parquet":
        tr_df = pl.read_parquet(train_p, columns=["id", "is_fraud"])
    else:
        tr_df = pl.read_csv(train_p, columns=["id", "is_fraud"])

    if len(tr_df) != NTR:
        raise ValueError(f"train row count mismatch: expected {NTR}, got {len(tr_df)}")

    tr_ids = tr_df["id"].to_numpy()
    y = tr_df["is_fraud"].to_numpy().astype(np.int32, copy=False)
    del tr_df

    expected_ids = np.arange(NTR, dtype=fold_ids.dtype)
    if not np.array_equal(fold_ids, expected_ids):
        raise ValueError("folds.parquet['id'] does not match 0..699959 row-for-row.")
    if not np.array_equal(tr_ids, expected_ids):
        raise ValueError("train['id'] does not match 0..699959 row-for-row.")

    unique_y = np.unique(y)
    if not np.array_equal(unique_y, np.array([0, 1], dtype=y.dtype)):
        raise ValueError(f"Target y must be strictly binary {{0, 1}}; got unique values {unique_y.tolist()}")

    n_pos = int(y.sum())
    if n_pos != N_POSITIVES:
        raise ValueError(f"Positive count mismatch: expected {N_POSITIVES}, got {n_pos}")

    skf = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SEED)
    expected_fold_5 = np.full(NTR, -1, dtype=np.int32)
    for f_idx, (_, val_idx) in enumerate(skf.split(np.zeros(NTR, dtype=np.int8), y)):
        expected_fold_5[val_idx] = f_idx

    if not np.array_equal(fold_5, expected_fold_5):
        mismatches = int(np.sum(fold_5 != expected_fold_5))
        raise ValueError(
            f"folds.parquet['fold_5'] diverges from StratifiedKFold(5, shuffle=True, random_state=42) "
            f"on {mismatches} rows!"
        )

    fold_sizes = [int(np.sum(fold_5 == f)) for f in range(N_OUTER_FOLDS)]
    fold_positives = [int(np.sum(y[fold_5 == f])) for f in range(N_OUTER_FOLDS)]

    del fold_ids, tr_ids, expected_ids, expected_fold_5, fold_5, y
    gc.collect()

    return {
        "valid": True,
        "n_rows": NTR,
        "n_positives": N_POSITIVES,
        "prior": N_POSITIVES / NTR,
        "has_fold_10": has_fold_10,
        "fold_sizes": fold_sizes,
        "fold_positives": fold_positives,
        "exact_skf42_match": True,
    }


# ============================================================================
# 2. Rank-Logit & Soft Rank-Logit Transformations
# ============================================================================
def _validate_1d_finite(arr: np.ndarray, name: str, expected_len: int | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1D; got shape {a.shape}")
    if expected_len is not None and a.shape[0] != expected_len:
        raise ValueError(f"{name} length mismatch: expected ({expected_len},), got {a.shape}")
    if a.shape[0] == 0:
        raise ValueError(f"{name} cannot be empty")
    if not np.isfinite(a).all():
        n_bad = int(np.sum(~np.isfinite(a)))
        raise ValueError(f"{name} contains {n_bad} NaN or Inf values")
    return a


def to_oof_rank_logit(
    oof: np.ndarray,
    folds: np.ndarray,
    strict_shape: bool = True,
) -> np.ndarray:
    """
    Converts ANY model's OOF predictions into strictly within-outer-fold
    uniform rank-logits:
        logit((rankdata(oof[val_idx], method='average') - 0.5) / len(val_idx))

    Identical output (up to machine precision) whether `oof` is given in
    log-odds, (0, 1) probabilities, or within-fold ranks.
    """
    exp_len = NTR if strict_shape else None
    oof_arr = _validate_1d_finite(oof, "oof", expected_len=exp_len)
    folds_arr = _validate_1d_finite(folds, "folds", expected_len=oof_arr.shape[0])

    unique_folds = np.unique(folds_arr)
    if strict_shape and not np.array_equal(unique_folds, np.arange(N_OUTER_FOLDS)):
        raise ValueError(f"folds must contain exact outer fold IDs 0..4; got {unique_folds.tolist()}")

    out = np.empty(oof_arr.shape[0], dtype=np.float64)
    for f in unique_folds:
        mask = folds_arr == f
        n_f = int(np.sum(mask))
        if n_f < 2:
            raise ValueError(f"Fold {f} has fewer than 2 samples ({n_f})")
        slice_f = oof_arr[mask].astype(np.float64, copy=False)
        if float(np.std(slice_f)) == 0.0:
            raise ValueError(f"oof is constant inside fold {f}")
        u = (rankdata(slice_f, method="average") - 0.5) / n_f
        out[mask] = logit(np.clip(u, 1e-12, 1.0 - 1e-12))
    return out


def to_test_rank_logit(
    test: np.ndarray,
    strict_shape: bool = True,
) -> np.ndarray:
    """
    Converts ANY model's test predictions (299,984) into uniform rank-logits:
        logit((rankdata(test, method='average') - 0.5) / len(test))

    Identical output whether `test` is log-odds, (0, 1) probabilities, or ranks.
    """
    exp_len = NTE if strict_shape else None
    test_arr = _validate_1d_finite(test, "test", expected_len=exp_len).astype(np.float64, copy=False)
    n_t = test_arr.shape[0]
    if n_t < 2:
        raise ValueError(f"test must have at least 2 elements; got {n_t}")
    if float(np.std(test_arr)) == 0.0:
        raise ValueError("test array is constant (zero variance)")
    u = (rankdata(test_arr, method="average") - 0.5) / n_t
    return logit(np.clip(u, 1e-12, 1.0 - 1e-12))


def to_oof_soft_rank_logit(
    oof: np.ndarray,
    folds: np.ndarray,
    alpha: float = 5e-4,
    strict_shape: bool = True,
) -> np.ndarray:
    """
    Soft rank-logit within each outer fold: shrinks uniform rank u toward 0.5
    via u_soft = 0.5 + (1 - 2*alpha)*(u - 0.5) before logit, bounding extreme
    tail leverage identically across OOF folds and Test.
    """
    if not (0.0 < alpha < 0.25):
        raise ValueError(f"alpha must be in (0, 0.25); got {alpha}")
    exp_len = NTR if strict_shape else None
    oof_arr = _validate_1d_finite(oof, "oof", expected_len=exp_len)
    folds_arr = _validate_1d_finite(folds, "folds", expected_len=oof_arr.shape[0])

    out = np.empty(oof_arr.shape[0], dtype=np.float64)
    scale = 1.0 - 2.0 * alpha
    for f in np.unique(folds_arr):
        mask = folds_arr == f
        n_f = int(np.sum(mask))
        slice_f = oof_arr[mask].astype(np.float64, copy=False)
        if float(np.std(slice_f)) == 0.0:
            raise ValueError(f"oof is constant inside fold {f}")
        u = (rankdata(slice_f, method="average") - 0.5) / n_f
        u_soft = 0.5 + scale * (u - 0.5)
        out[mask] = logit(u_soft)
    return out


def to_test_soft_rank_logit(
    test: np.ndarray,
    alpha: float = 5e-4,
    strict_shape: bool = True,
) -> np.ndarray:
    """Soft rank-logit for test vector matching to_oof_soft_rank_logit."""
    if not (0.0 < alpha < 0.25):
        raise ValueError(f"alpha must be in (0, 0.25); got {alpha}")
    exp_len = NTE if strict_shape else None
    test_arr = _validate_1d_finite(test, "test", expected_len=exp_len).astype(np.float64, copy=False)
    if float(np.std(test_arr)) == 0.0:
        raise ValueError("test array is constant (zero variance)")
    u = (rankdata(test_arr, method="average") - 0.5) / test_arr.shape[0]
    u_soft = 0.5 + (1.0 - 2.0 * alpha) * (u - 0.5)
    return logit(u_soft)


def _ensure_oof_rl(arr: np.ndarray, folds: np.ndarray, strict_shape: bool = True) -> np.ndarray:
    """Fast-paths already-normalized rank-logits; normalizes raw inputs safely."""
    a = _validate_1d_finite(arr, "ref_oof_rl", expected_len=NTR if strict_shape else None)
    if abs(float(np.mean(a))) < 1e-3 and abs(float(np.std(a)) - LOGIT_UNIFORM_STD) < 0.02:
        return a.astype(np.float64, copy=False)
    return to_oof_rank_logit(a, folds, strict_shape=strict_shape)


def _ensure_test_rl(arr: np.ndarray, strict_shape: bool = True) -> np.ndarray:
    """Fast-paths already-normalized test rank-logits; normalizes raw inputs safely."""
    a = _validate_1d_finite(arr, "ref_test_rl", expected_len=NTE if strict_shape else None)
    if abs(float(np.mean(a))) < 1e-3 and abs(float(np.std(a)) - LOGIT_UNIFORM_STD) < 0.02:
        return a.astype(np.float64, copy=False)
    return to_test_rank_logit(a, strict_shape=strict_shape)


# ============================================================================
# 3. Forensic Single-Model Member Auditor
# ============================================================================
def audit_member(
    name: str,
    oof: np.ndarray,
    test: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    ref_oof_rl: np.ndarray | None = None,
    ref_test_rl: np.ndarray | None = None,
    strict_fingerprint: bool = True,
    min_pooled_auc: float = 0.90,
) -> dict[str, Any]:
    """
    Forensically audits a candidate OOF/Test model pair:
    1. Exact shapes (699960,) and (299984,), zero NaN/Inf, non-constant variance,
       and > 1000 unique values on both OOF and Test.
    2. Pooled ROC-AUC (raw & within-fold rank-logit), per-fold ROC-AUCs [f0..f4],
       fold std, abnormal single-fold spike detection (e.g., fold-0 leak where
       auc_f0 - mean(auc_f1..f4) > 0.008), and canonical seed=42 fold-profile
       fingerprint (f2 highest, f4 lowest).
    3. OOF-vs-Test Forensic Parity against clean reference (ref_oof_rl, ref_test_rl):
       compares Spearman rank correlation and residual std `std(z_cand - z_ref)`
       plus 99th-percentile residual tail parity on OOF vs Test (accounting for
       5-fold variance reduction on Test) to flag HeteroForecast / Public-LB-probed
       or mismatched test vectors.
    """
    reasons: list[str] = []
    warnings: list[str] = []

    oof_arr = np.asarray(oof)
    test_arr = np.asarray(test)
    y_arr = np.asarray(y)
    folds_arr = np.asarray(folds)

    # --- Gate 1: Shape, Finiteness, Variance, Cardinality ---
    if oof_arr.shape != (NTR,):
        reasons.append(f"OOF shape mismatch: expected ({NTR},), got {oof_arr.shape}")
    if test_arr.shape != (NTE,):
        reasons.append(f"Test shape mismatch: expected ({NTE},), got {test_arr.shape}")
    if y_arr.shape != (NTR,) or folds_arr.shape != (NTR,):
        raise ValueError(f"y and folds must have shape ({NTR},); got {y_arr.shape}, {folds_arr.shape}")

    if reasons:
        return {
            "name": name,
            "passed": False,
            "reasons": reasons,
            "warnings": warnings,
            "metrics": {"oof_shape": oof_arr.shape, "test_shape": test_arr.shape},
        }

    if not np.isfinite(oof_arr).all():
        reasons.append(f"OOF contains {int(np.sum(~np.isfinite(oof_arr)))} NaN/Inf values")
    if not np.isfinite(test_arr).all():
        reasons.append(f"Test contains {int(np.sum(~np.isfinite(test_arr)))} NaN/Inf values")
    if reasons:
        return {"name": name, "passed": False, "reasons": reasons, "warnings": warnings, "metrics": {}}

    oof_f64 = oof_arr.astype(np.float64, copy=False)
    test_f64 = test_arr.astype(np.float64, copy=False)

    oof_std = float(np.std(oof_f64))
    test_std = float(np.std(test_f64))
    if oof_std <= 1e-8:
        reasons.append(f"OOF has near-zero variance (std={oof_std:.3e})")
    if test_std <= 1e-8:
        reasons.append(f"Test has near-zero variance (std={test_std:.3e})")

    oof_nunique = int(len(np.unique(oof_arr)))
    test_nunique = int(len(np.unique(test_arr)))
    if oof_nunique <= 1000:
        reasons.append(f"OOF has degenerate cardinality: nunique={oof_nunique} <= 1000")
    if test_nunique <= 1000:
        reasons.append(f"Test has degenerate cardinality: nunique={test_nunique} <= 1000")

    for f in range(N_OUTER_FOLDS):
        if float(np.std(oof_f64[folds_arr == f])) <= 1e-8:
            reasons.append(f"OOF is constant inside fold {f}")

    if reasons:
        return {
            "name": name,
            "passed": False,
            "reasons": reasons,
            "warnings": warnings,
            "metrics": {
                "oof_std": oof_std,
                "test_std": test_std,
                "oof_nunique": oof_nunique,
                "test_nunique": test_nunique,
            },
        }

    # --- Gate 2: Pooled & Per-Fold ROC-AUC + Spike & Fingerprint Checks ---
    oof_rl = to_oof_rank_logit(oof_f64, folds_arr, strict_shape=True)
    test_rl = to_test_rank_logit(test_f64, strict_shape=True)

    pooled_auc_raw = float(roc_auc_score(y_arr, oof_f64))
    pooled_auc_rl = float(roc_auc_score(y_arr, oof_rl))
    fold_aucs = [float(roc_auc_score(y_arr[folds_arr == f], oof_f64[folds_arr == f])) for f in range(N_OUTER_FOLDS)]
    mean_fold_auc = float(np.mean(fold_aucs))
    fold_std = float(np.std(fold_aucs, ddof=0))

    if pooled_auc_rl < min_pooled_auc:
        reasons.append(
            f"Pooled rank-logit ROC-AUC {pooled_auc_rl:.6f} < minimum threshold {min_pooled_auc:.4f} "
            "(likely row/ID misalignment or corrupted predictions)"
        )

    # Fold-0 leak check: auc_f0 - mean(auc_f1..f4) > 0.008
    fold0_spike = fold_aucs[0] - float(np.mean(fold_aucs[1:]))
    if fold0_spike > 0.008:
        reasons.append(
            f"Abnormal Fold-0 spike detected: auc_f0 - mean(f1..f4) = {fold0_spike:+.6f} > +0.008 "
            "(indicative of fold-0 leakage)"
        )

    # Check all single-fold spikes and single-fold collapses
    fold_spikes: list[float] = []
    for k in range(N_OUTER_FOLDS):
        others_mean = float(np.mean([fold_aucs[j] for j in range(N_OUTER_FOLDS) if j != k]))
        spike_k = fold_aucs[k] - others_mean
        fold_spikes.append(spike_k)
        # Note: canonical fold 2 is naturally ~+0.0070 above mean(f0, f1, f3, f4)
        upper_cap = 0.012 if k == 2 else 0.008
        if spike_k > upper_cap:
            reasons.append(
                f"Abnormal single-fold positive spike on fold {k}: "
                f"auc_f{k} - mean(others) = {spike_k:+.6f} > +{upper_cap:.3f}"
            )
        if spike_k < -0.012:
            reasons.append(
                f"Abnormal single-fold collapse on fold {k}: "
                f"auc_f{k} - mean(others) = {spike_k:+.6f} < -0.012 "
                "(indicative of partial-fold / fold-0-only OOF)"
            )

    # Canonical StratifiedKFold(5, shuffle=True, random_state=42) fingerprint:
    # Across all genuine S6E11 models on canonical fold_5, f2 is highest (~0.955+) and f4 is lowest (~0.946).
    best_fold = int(np.argmax(fold_aucs))
    worst_fold = int(np.argmin(fold_aucs))
    f2_minus_f4 = fold_aucs[2] - fold_aucs[4]
    fingerprint_ok = (best_fold == 2) and (worst_fold == 4) and (f2_minus_f4 >= 0.004)
    if not fingerprint_ok:
        msg = (
            f"Canonical fold_5 fingerprint mismatch: argmax=f{best_fold} (expected f2), "
            f"argmin=f{worst_fold} (expected f4), f2-f4={f2_minus_f4:+.6f}, "
            f"fold_aucs={[round(x, 6) for x in fold_aucs]}"
        )
        if strict_fingerprint:
            reasons.append(msg)
        else:
            warnings.append(msg)

    # Raw vs within-fold rank-logit pooling drift warning
    calibration_gap = pooled_auc_rl - pooled_auc_raw
    if abs(calibration_gap) > 0.003:
        warnings.append(
            f"Raw vs rank-logit pooled AUC drift = {calibration_gap:+.6f} "
            "(inter-fold scale/offset shift; use within-fold rank-logit for stacking)"
        )

    ks_raw = float(ks_2samp(oof_f64, test_f64).statistic)
    if ks_raw >= 0.05:
        warnings.append(f"Raw OOF-vs-Test KS statistic = {ks_raw:.4f} (scale difference between 1-fold OOF and 5-fold Test)")

    metrics: dict[str, Any] = {
        "pooled_auc_raw": pooled_auc_raw,
        "pooled_auc_rl": pooled_auc_rl,
        "mean_fold_auc": mean_fold_auc,
        "fold_aucs": fold_aucs,
        "fold_std": fold_std,
        "fold0_spike": fold0_spike,
        "fold_spikes": fold_spikes,
        "f2_minus_f4": f2_minus_f4,
        "fingerprint_ok": fingerprint_ok,
        "oof_nunique": oof_nunique,
        "test_nunique": test_nunique,
        "ks_raw": ks_raw,
    }

    # --- Gate 3: OOF-vs-Test Forensic Parity against Clean Reference ---
    if (ref_oof_rl is not None) != (ref_test_rl is not None):
        raise ValueError("Both ref_oof_rl and ref_test_rl must be provided together (or both None).")

    if ref_oof_rl is not None and ref_test_rl is not None:
        r_oof = _ensure_oof_rl(ref_oof_rl, folds_arr, strict_shape=True)
        r_test = _ensure_test_rl(ref_test_rl, strict_shape=True)

        # Within-fold Spearman on OOF (matches how each fold model is evaluated) + pooled Spearman
        sp_folds = [
            float(spearmanr(oof_rl[folds_arr == f], r_oof[folds_arr == f]).statistic)
            for f in range(N_OUTER_FOLDS)
        ]
        spearman_oof = float(np.mean(sp_folds))
        spearman_test = float(spearmanr(test_rl, r_test).statistic)
        # Positive drop means Test agrees LESS with clean reference than OOF does!
        spearman_drop_on_test = spearman_oof - spearman_test

        diff_oof = oof_rl - r_oof
        diff_test = test_rl - r_test
        res_std_oof = float(np.std(diff_oof))
        res_std_test = float(np.std(diff_test))
        res_std_diff = res_std_test - res_std_oof
        res_std_ratio = res_std_test / max(res_std_oof, 1e-6)

        q99_oof = float(np.quantile(np.abs(diff_oof), 0.99))
        q99_test = float(np.quantile(np.abs(diff_test), 0.99))
        q99_diff = q99_test - q99_oof
        q99_ratio = q99_test / max(q99_oof, 1e-6)

        del diff_oof, diff_test

        parity_ok = True
        # Accounting for 5-fold averaging on Test:
        # Honest 5-fold models exhibit variance reduction on Test (res_std_test <= res_std_oof,
        # res_std_ratio typically in [0.70, 1.03], spearman_test >= spearman_oof).
        # HeteroForecast / LB-probed / post-processed test vectors inject extra test-only
        # rank-logit variance, inflating res_std_test > res_std_oof and dropping spearman_test!
        if res_std_oof < 1e-4 and res_std_test > 0.02:
            parity_ok = False
            reasons.append(
                f"Forensic Parity FAIL (Test-only perturbation on identical OOF): "
                f"res_std_oof={res_std_oof:.5f} vs res_std_test={res_std_test:.5f}"
            )
        elif res_std_oof >= 1e-4:
            if (res_std_ratio > 1.08 and res_std_diff > 0.015) or (res_std_diff > 0.045):
                parity_ok = False
                reasons.append(
                    f"Forensic Parity FAIL (Excess Test residual std vs OOF; likely HeteroForecast / "
                    f"LB-probed / 1-fold or mismatched test): res_std_oof={res_std_oof:.5f}, "
                    f"res_std_test={res_std_test:.5f}, ratio={res_std_ratio:.4f} (>1.08), diff={res_std_diff:+.5f}"
                )
            if spearman_drop_on_test > 0.0045 or (spearman_oof > 0.990 and spearman_drop_on_test > 0.0020):
                parity_ok = False
                reasons.append(
                    f"Forensic Parity FAIL (Spearman correlation dropped on Test vs OOF): "
                    f"spearman_oof={spearman_oof:.6f}, spearman_test={spearman_test:.6f}, "
                    f"drop={spearman_drop_on_test:+.6f}"
                )
            if (q99_oof > 0.03 and q99_ratio > 1.18 and q99_diff > 0.06) or (q99_diff > 0.15):
                parity_ok = False
                reasons.append(
                    f"Forensic Parity FAIL (99th-percentile tail distortion on Test; likely test-only "
                    f"zone floor / Step-AC / clipping hack): q99_oof={q99_oof:.5f}, "
                    f"q99_test={q99_test:.5f}, ratio={q99_ratio:.4f}"
                )
            if res_std_oof > 0.08 and res_std_ratio < 0.45:
                parity_ok = False
                reasons.append(
                    f"Forensic Parity FAIL (Abnormally collapsed Test residual std vs OOF; "
                    f"possible unmatched OOF/Test bagging or copied reference test): "
                    f"res_std_oof={res_std_oof:.5f}, res_std_test={res_std_test:.5f}, ratio={res_std_ratio:.4f}"
                )

        if spearman_test < 0.85:
            parity_ok = False
            reasons.append(
                f"Forensic Parity FAIL: Test Spearman correlation with reference is critically low "
                f"({spearman_test:.6f} < 0.85; likely unsorted test IDs or inverted predictions)"
            )

        metrics.update(
            {
                "spearman_oof": spearman_oof,
                "spearman_test": spearman_test,
                "spearman_drop_on_test": spearman_drop_on_test,
                "res_std_oof": res_std_oof,
                "res_std_test": res_std_test,
                "res_std_diff": res_std_diff,
                "res_std_ratio": res_std_ratio,
                "q99_oof": q99_oof,
                "q99_test": q99_test,
                "q99_ratio": q99_ratio,
                "parity_ok": parity_ok,
            }
        )

    del oof_rl, test_rl
    gc.collect()

    return {
        "name": name,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "warnings": warnings,
        "metrics": metrics,
    }


# ============================================================================
# 4. Decoupled Nested 5-Fold Level-2 Stacking Evaluator
# ============================================================================
def _fast_binned_auc(y_bin: np.ndarray, scores: np.ndarray, n_bins: int = 32768) -> float:
    """
    O(N) histogram Mann-Whitney U ROC-AUC approximation accurate to ~1e-7,
    used solely inside derivative-free Nelder-Mead inner optimization.
    All reported validation AUCs use exact sklearn.metrics.roc_auc_score.
    """
    s_min = float(scores.min())
    s_max = float(scores.max())
    if s_max <= s_min + 1e-12:
        return 0.5
    scaled = np.clip(((scores - s_min) / (s_max - s_min) * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)
    pos_hist = np.bincount(scaled, weights=y_bin, minlength=n_bins)
    tot_hist = np.bincount(scaled, minlength=n_bins).astype(np.float64)
    neg_hist = tot_hist - pos_hist
    n_pos = float(pos_hist.sum())
    n_neg = float(neg_hist.sum())
    if n_pos == 0.0 or n_neg == 0.0:
        return 0.5
    cum_neg_below = np.cumsum(neg_hist) - neg_hist
    u_stat = float(np.sum(pos_hist * (cum_neg_below + 0.5 * neg_hist)))
    return u_stat / (n_pos * n_neg)


def _fit_nn_ridge_simplex(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """
    Fits non-negative simplex weights w >= 0, sum(w) = 1 minimizing:
        0.5 * ||X_tr w - y_centered||^2 / N + 0.5 * alpha * ||w - 1/M||^2
    Uses exact M x M Gram matrix (zero memory overhead, sub-millisecond solve).
    """
    n_rows, m_cols = X_tr.shape
    if m_cols == 1:
        return np.ones(1, dtype=np.float64)
    y_c = y_tr.astype(np.float64) - float(np.mean(y_tr))
    G = (X_tr.T @ X_tr) / n_rows
    b = (X_tr.T @ y_c) / n_rows
    w0 = np.full(m_cols, 1.0 / m_cols, dtype=np.float64)
    reg = alpha / n_rows

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        diff_u = w - w0
        gw = G @ w
        loss = 0.5 * float(w @ gw) - float(b @ w) + 0.5 * reg * float(diff_u @ diff_u)
        grad = gw - b + reg * diff_u
        return loss, grad

    res = minimize(
        obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m_cols,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones_like(w)},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, None)
    s = float(w.sum())
    return w / s if s > 0 else w0


def _fit_slsqp_logloss_simplex(X_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float = 1e-4) -> np.ndarray:
    """
    Fits non-negative simplex weights w >= 0, sum(w) = 1 + scalar gain/intercept
    minimizing exact full-sample binary cross-entropy via IRLS Newton-SLSQP
    (reduces 560k-row evaluations from ~80 to <=6 via exact MxM weighted Gram matrices).
    """
    n_rows, m_cols = X_tr.shape
    if m_cols == 1:
        return np.ones(1, dtype=np.float64)
    y_f = y_tr.astype(np.float64, copy=False)
    prior = float(np.clip(np.mean(y_f), 1e-6, 1.0 - 1e-6))
    w_unif = np.full(m_cols, 1.0 / m_cols, dtype=np.float64)
    w = _fit_nn_ridge_simplex(X_tr, y_tr, alpha=25.0)
    scale = 1.0
    bias = float(logit(prior))

    # Calibrate initial (scale, bias) in 3 scalar Newton steps holding w fixed
    xw = X_tr @ w
    for _ in range(3):
        z = np.clip(scale * xw + bias, -25.0, 25.0)
        p = expit(z)
        wt = p * (1.0 - p)
        r = p - y_f
        g_s = float(xw @ r) / n_rows
        g_b = float(np.sum(r)) / n_rows
        h_ss = float((xw * xw) @ wt) / n_rows + 1e-6
        h_sb = float(xw @ wt) / n_rows
        h_bb = float(np.sum(wt)) / n_rows + 1e-6
        det = h_ss * h_bb - h_sb * h_sb
        if det > 1e-12:
            scale = float(np.clip(scale - (h_bb * g_s - h_sb * g_b) / det, 0.1, 5.0))
            bias = float(np.clip(bias - (-h_sb * g_s + h_ss * g_b) / det, -15.0, 5.0))

    # 3 IRLS Constrained Quadratic Programming steps on simplex w >= 0, sum(w) = 1
    for _ in range(3):
        xw = X_tr @ w
        z = np.clip(scale * xw + bias, -25.0, 25.0)
        p = expit(z)
        wt = p * (1.0 - p)
        diff = (p - y_f) / n_rows
        grad_w = scale * (X_tr.T @ diff) + l2_reg * (w - w_unif)
        Xw = X_tr * np.sqrt(wt / n_rows)[:, None]
        H_w = (scale * scale) * (Xw.T @ Xw) + (l2_reg + 1e-6) * np.eye(m_cols)
        del Xw
        w_prev = w.copy()

        def qp_obj(w_cand: np.ndarray) -> tuple[float, np.ndarray]:
            dw = w_cand - w_prev
            hdw = H_w @ dw
            val = float(grad_w @ dw) + 0.5 * float(dw @ hdw)
            grd = grad_w + hdw
            return val, grd

        res = minimize(
            qp_obj,
            w_prev,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m_cols,
            constraints={"type": "eq", "fun": lambda v: float(np.sum(v) - 1.0), "jac": lambda v: np.ones_like(v)},
            options={"ftol": 1e-10, "maxiter": 100},
        )
        w_new = np.clip(res.x, 0.0, None)
        s = float(w_new.sum())
        w = w_new / s if s > 0 else w_unif
        if float(np.max(np.abs(w - w_prev))) < 1e-5:
            break

    return w


def _fit_nelder_mead_simplex(X_tr: np.ndarray, y_tr: np.ndarray, start_w: np.ndarray | None = None) -> np.ndarray:
    """
    Optimizes non-negative simplex weights via Nelder-Mead in log-weight (softmax)
    coordinates directly maximizing ROC-AUC. Retains 100% of positive rows +
    deterministic quantile-stratified negative quadrature for fast O(N_sub) inner evals.
    """
    m_cols = X_tr.shape[1]
    if m_cols == 1:
        return np.ones(1, dtype=np.float64)
    w_init = np.full(m_cols, 1.0 / m_cols, dtype=np.float64) if start_w is None else np.clip(start_w, 1e-4, 1.0)
    w_init = w_init / w_init.sum()
    theta0 = np.log(w_init[:-1] / w_init[-1])

    pos_idx = np.flatnonzero(y_tr == 1)
    neg_idx = np.flatnonzero(y_tr == 0)
    if len(neg_idx) > 45_000:
        neg_order = neg_idx[np.argsort(X_tr[neg_idx].mean(axis=1), kind="mergesort")]
        step = max(1, len(neg_order) // 45_000)
        neg_sub = neg_order[step // 2 :: step]
        sub_idx = np.concatenate([pos_idx, neg_sub])
    else:
        sub_idx = np.arange(X_tr.shape[0])

    X_sub = np.ascontiguousarray(X_tr[sub_idx], dtype=np.float64)
    y_sub = y_tr[sub_idx].astype(np.float64, copy=False)

    def neg_auc(theta: np.ndarray) -> float:
        logits = np.clip(np.append(theta, 0.0), -12.0, 12.0)
        ex = np.exp(logits - logits.max())
        w = ex / ex.sum()
        auc = _fast_binned_auc(y_sub, X_sub @ w, n_bins=16384)
        reg = 1e-5 * float(np.sum((w - 1.0 / m_cols) ** 2))
        return -auc + reg

    res = minimize(
        neg_auc,
        theta0,
        method="Nelder-Mead",
        options={"maxiter": min(80, 25 * m_cols), "xatol": 2e-3, "fatol": 1e-7},
    )
    del X_sub
    logits = np.clip(np.append(res.x, 0.0), -12.0, 12.0)
    ex = np.exp(logits - logits.max())
    return ex / ex.sum()


def evaluate_nested_stack(
    oof_dict: dict[str, np.ndarray],
    test_dict: dict[str, np.ndarray] | None,
    y: np.ndarray,
    outer_folds: np.ndarray,
    seeds: tuple[int, ...] | list[int] = (7, 8, 9),
    c_grid: tuple[float, ...] | list[float] = (0.01, 0.1),
    ridge_alphas: tuple[float, ...] | list[float] = (10.0, 100.0),
    soft_alpha: float = 5e-4,
    strict_shape: bool = True,
) -> dict[str, Any]:
    """
    Evaluates Level-2 meta-learners inside decoupled Nested 5-Fold CV across
    independent seeds [7, 8, 9]:
      - LogisticRegression(C=..., solver='newton-cholesky') on rank-logits
      - Non-negative Ridge simplex weights on rank-logits
      - Non-negative SLSQP calibrated log-loss simplex weights on rank-logits
      - Non-negative Nelder-Mead direct AUC simplex weights on rank-logits
      - Soft rank-logit variants (LogisticRegression + Non-negative SLSQP/Ridge)

    Reports per-seed AUCs, 3-seed mean/min CV AUC, exact outer per-fold gains
    against both the best single member and equal-weight rank-logit blend, and
    averaged fitted weights. Also produces nested-validated test rank predictions
    when `test_dict` is provided.
    """
    if not oof_dict:
        raise ValueError("oof_dict must contain at least 1 model.")
    model_names = list(oof_dict.keys())
    m_models = len(model_names)

    exp_ntr = NTR if strict_shape else None
    y_arr = _validate_1d_finite(y, "y", expected_len=exp_ntr).astype(np.int8, copy=False)
    folds_arr = _validate_1d_finite(outer_folds, "outer_folds", expected_len=y_arr.shape[0]).astype(np.int32, copy=False)
    n_rows = y_arr.shape[0]
    unique_outer = np.unique(folds_arr)

    has_test = test_dict is not None and len(test_dict) > 0
    if has_test:
        assert test_dict is not None
        if set(test_dict.keys()) != set(model_names):
            raise ValueError(f"test_dict keys {set(test_dict.keys())} != oof_dict keys {set(model_names)}")

    # Build compact rank-logit feature matrices (use float32 storage if M > 10 to keep RAM < 100 MB)
    mat_dtype = np.float64 if m_models <= 10 else np.float32
    X_rl = np.empty((n_rows, m_models), dtype=mat_dtype)
    X_soft = np.empty((n_rows, m_models), dtype=mat_dtype)

    single_member_stats: dict[str, dict[str, Any]] = {}
    for j, m_name in enumerate(model_names):
        rl_j = to_oof_rank_logit(oof_dict[m_name], folds_arr, strict_shape=strict_shape)
        srl_j = to_oof_soft_rank_logit(oof_dict[m_name], folds_arr, alpha=soft_alpha, strict_shape=strict_shape)
        f_aucs = [float(roc_auc_score(y_arr[folds_arr == f], rl_j[folds_arr == f])) for f in unique_outer]
        single_member_stats[m_name] = {
            "pooled_auc_rl": float(roc_auc_score(y_arr, rl_j)),
            "mean_fold_auc": float(np.mean(f_aucs)),
            "fold_aucs": f_aucs,
        }
        X_rl[:, j] = rl_j.astype(mat_dtype, copy=False)
        X_soft[:, j] = srl_j.astype(mat_dtype, copy=False)
        del rl_j, srl_j
    gc.collect()

    best_single_name = max(model_names, key=lambda k: single_member_stats[k]["mean_fold_auc"])
    best_single_fold_aucs = np.array(single_member_stats[best_single_name]["fold_aucs"], dtype=np.float64)
    best_single_pooled_auc = single_member_stats[best_single_name]["pooled_auc_rl"]

    eq_oof = X_rl.mean(axis=1, dtype=np.float64)
    eq_fold_aucs = np.array(
        [float(roc_auc_score(y_arr[folds_arr == f], eq_oof[folds_arr == f])) for f in unique_outer],
        dtype=np.float64,
    )
    eq_pooled_auc = float(roc_auc_score(y_arr, eq_oof))
    del eq_oof

    # Define candidate Level-2 meta-learners
    methods_spec: list[tuple[str, str, Any]] = [("equal_rank_logit", "rl", None)]
    for c_val in c_grid:
        methods_spec.append((f"logreg_C{c_val:g}", "rl", ("logreg", float(c_val))))
    for r_alpha in ridge_alphas:
        methods_spec.append((f"nn_ridge_a{r_alpha:g}", "rl", ("nn_ridge", float(r_alpha))))
    methods_spec.append(("slsqp_simplex", "rl", ("slsqp", None)))
    methods_spec.append(("nelder_mead_simplex", "rl", ("nelder_mead", None)))
    methods_spec.append(("soft_rl_logreg_C0.01", "soft", ("logreg", 0.01)))
    methods_spec.append(("soft_rl_slsqp_simplex", "soft", ("slsqp", None)))

    results: dict[str, dict[str, Any]] = {}
    best_method_name = ""
    best_method_min_auc = -1.0
    best_method_oof_rl: np.ndarray | None = None

    for method_name, feat_kind, spec in methods_spec:
        X_mat = X_rl if feat_kind == "rl" else X_soft
        seed_aucs: dict[int, float] = {}
        avg_oof_accum = np.zeros(n_rows, dtype=np.float64)
        weights_accum = np.zeros(m_models, dtype=np.float64)
        n_fits = 0

        if spec is None:
            # Parameter-free equal rank-logit average: identical across inner seeds
            pred_full = X_mat.mean(axis=1, dtype=np.float64)
            pred_rl = to_oof_rank_logit(pred_full, folds_arr, strict_shape=strict_shape)
            p_auc = float(roc_auc_score(y_arr, pred_rl))
            for s in seeds:
                seed_aucs[int(s)] = p_auc
            avg_oof_accum = pred_rl
            weights_accum = np.full(m_models, 1.0 / m_models, dtype=np.float64)
            n_fits = 1
        else:
            algo, param = spec
            for s in seeds:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(s))
                nested_oof_s = np.empty(n_rows, dtype=np.float64)
                for tr_idx, va_idx in skf.split(np.zeros(n_rows, dtype=np.int8), y_arr):
                    X_tr = X_mat[tr_idx].astype(np.float64, copy=False)
                    X_va = X_mat[va_idx].astype(np.float64, copy=False)
                    y_tr = y_arr[tr_idx]

                    if algo == "logreg":
                        clf = LogisticRegression(
                            C=float(param),
                            solver="newton-cholesky",
                            tol=1e-6,
                            max_iter=100,
                        )
                        clf.fit(X_tr, y_tr)
                        raw_w = clf.coef_.ravel().astype(np.float64)
                        denom = float(np.sum(np.abs(raw_w)))
                        w_fold = raw_w / denom if denom > 0 else np.full(m_models, 1.0 / m_models)
                        pred_va = clf.decision_function(X_va)
                    elif algo == "nn_ridge":
                        w_fold = _fit_nn_ridge_simplex(X_tr, y_tr, alpha=float(param))
                        pred_va = X_va @ w_fold
                    elif algo == "slsqp":
                        w_fold = _fit_slsqp_logloss_simplex(X_tr, y_tr)
                        pred_va = X_va @ w_fold
                    elif algo == "nelder_mead":
                        w_start = _fit_nn_ridge_simplex(X_tr, y_tr, alpha=25.0)
                        w_fold = _fit_nelder_mead_simplex(X_tr, y_tr, start_w=w_start)
                        pred_va = X_va @ w_fold
                    else:
                        raise ValueError(f"Unknown meta-learner algo: {algo}")

                    # Rank-logit normalize each inner validation slice to remove fold intercept drift
                    u_va = (rankdata(pred_va, method="average") - 0.5) / len(va_idx)
                    nested_oof_s[va_idx] = logit(np.clip(u_va, 1e-12, 1.0 - 1e-12))
                    weights_accum += w_fold
                    n_fits += 1

                s_rl = to_oof_rank_logit(nested_oof_s, folds_arr, strict_shape=strict_shape)
                seed_aucs[int(s)] = float(roc_auc_score(y_arr, s_rl))
                avg_oof_accum += s_rl / len(seeds)
                del nested_oof_s, s_rl

        avg_oof_rl = to_oof_rank_logit(avg_oof_accum, folds_arr, strict_shape=strict_shape)
        mean_weights = weights_accum / max(n_fits, 1)
        outer_f_aucs = np.array(
            [float(roc_auc_score(y_arr[folds_arr == f], avg_oof_rl[folds_arr == f])) for f in unique_outer],
            dtype=np.float64,
        )
        gains_vs_best = outer_f_aucs - best_single_fold_aucs
        gains_vs_eq = outer_f_aucs - eq_fold_aucs

        seed_vals = list(seed_aucs.values())
        mean_3seed = float(np.mean(seed_vals))
        min_3seed = float(np.min(seed_vals))
        std_3seed = float(np.std(seed_vals, ddof=0))
        pooled_3seed_oof = float(roc_auc_score(y_arr, avg_oof_rl))

        results[method_name] = {
            "feature_space": feat_kind,
            "seed_aucs": seed_aucs,
            "mean_3seed_auc": mean_3seed,
            "min_3seed_auc": min_3seed,
            "std_3seed_auc": std_3seed,
            "pooled_3seed_oof_auc": pooled_3seed_oof,
            "mean_outer_fold_auc": float(np.mean(outer_f_aucs)),
            "outer_fold_aucs": outer_f_aucs.tolist(),
            "per_fold_gains_vs_best_single": gains_vs_best.tolist(),
            "mean_fold_gain_vs_best_single": float(np.mean(gains_vs_best)),
            "folds_up_vs_best_single": int(np.sum(gains_vs_best > 0.0)),
            "per_fold_gains_vs_equal_rl": gains_vs_eq.tolist(),
            "mean_fold_gain_vs_equal_rl": float(np.mean(gains_vs_eq)),
            "folds_up_vs_equal_rl": int(np.sum(gains_vs_eq > 0.0)),
            "weights": {m_name: float(mean_weights[j]) for j, m_name in enumerate(model_names)},
        }

        if min_3seed > best_method_min_auc:
            best_method_min_auc = min_3seed
            best_method_name = method_name
            best_method_oof_rl = avg_oof_rl.copy()

        del avg_oof_accum, avg_oof_rl
        gc.collect()

    del X_rl, X_soft
    gc.collect()

    # Compute out-of-fold-validated Test prediction for the winning method if test_dict supplied
    best_test_prob: np.ndarray | None = None
    if has_test:
        assert test_dict is not None
        win_info = results[best_method_name]
        win_weights = win_info["weights"]
        use_soft = win_info["feature_space"] == "soft"
        test_len = NTE if strict_shape else len(next(iter(test_dict.values())))
        z_test_blend = np.zeros(test_len, dtype=np.float64)
        for m_name in model_names:
            w_m = float(win_weights[m_name])
            if abs(w_m) < 1e-12:
                continue
            if use_soft:
                zt = to_test_soft_rank_logit(test_dict[m_name], alpha=soft_alpha, strict_shape=strict_shape)
            else:
                zt = to_test_rank_logit(test_dict[m_name], strict_shape=strict_shape)
            z_test_blend += w_m * zt
            del zt
        # Calibrate to uniform rank in (0, 1) strictly open interval
        best_test_prob = (rankdata(z_test_blend, method="average") - 0.5) / len(z_test_blend)
        del z_test_blend
        gc.collect()

    return {
        "model_names": model_names,
        "seeds": [int(s) for s in seeds],
        "best_single_member": {
            "name": best_single_name,
            "pooled_auc_rl": best_single_pooled_auc,
            "mean_fold_auc": float(np.mean(best_single_fold_aucs)),
            "fold_aucs": best_single_fold_aucs.tolist(),
        },
        "equal_rl_baseline": {
            "pooled_auc_rl": eq_pooled_auc,
            "mean_fold_auc": float(np.mean(eq_fold_aucs)),
            "fold_aucs": eq_fold_aucs.tolist(),
        },
        "single_members": single_member_stats,
        "methods": results,
        "best_method": best_method_name,
        "best_min_3seed_auc": best_method_min_auc,
        "best_nested_oof_rl": best_method_oof_rl,
        "best_test_rank_pred": best_test_prob,
    }


# ============================================================================
# 5. Zero-Tolerance Submission CSV Gatekeeper & Audit Logger
# ============================================================================
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _append_submission_audit_log(
    audit_log_path: Path,
    record: dict[str, Any],
) -> None:
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not audit_log_path.is_file() or audit_log_path.stat().st_size == 0

    lines: list[str] = []
    if is_new:
        lines.extend(
            [
                "# S6E11 Pre-Submission Zero-Tolerance Audit Log",
                "",
                "Every candidate submission CSV is forensically verified by `validation_suite.validate_submission_csv()` prior to Kaggle upload.",
                "",
            ]
        )

    status_badge = "PASS" if record["passed"] else "REJECTED"
    lines.extend(
        [
            f"## [{record['timestamp_utc']}] `{record['file_name']}` — **{status_badge}**",
            f"- **Full Path**: `{record['csv_path']}`",
            f"- **SHA-256**: `{record['sha256']}`",
            f"- **Reference OOF ROC-AUC**: `{record['reference_oof_auc']:.6f}`",
            f"- **Row Count**: `{record['n_rows']}` (Header: `{record['header']}`)",
            f"- **ID Range Match (`699960..999943`)**: `{record['id_match']}`",
            f"- **Prediction Stats**: min=`{record['min']}`, max=`{record['max']}`, "
            f"mean=`{record['mean']}`, std=`{record['std']}`, q99=`{record['q99']}`, nunique=`{record['nunique']}`",
            f"- **Notes**: {record['notes'] or '(none)'}",
        ]
    )
    if record["errors"]:
        lines.append(f"- **Failure Reasons**: `{'; '.join(record['errors'])}`")
    lines.append("")

    with audit_log_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def validate_submission_csv(
    csv_path: str | Path,
    reference_oof_auc: float,
    notes: str = "",
    sample_sub_path: str | Path | None = DEFAULT_SAMPLE_SUB,
    audit_log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """
    Zero-tolerance pre-submission gatekeeper before ANY `kaggle competitions submit`:
    - Verifies file exists and is non-empty.
    - Verifies exact raw header `id,is_fraud` and exact line/row count (`299,984` data rows).
    - Verifies exact ID match `699960..999943` (and sample_submission.csv if present).
    - Verifies zero NaN, Inf, null, or unparseable string tokens.
    - Verifies predictions strictly finite inside open interval `(0.0, 1.0)`.
    - Verifies non-degenerate distribution (`nunique > 50000`, `std > 1e-6`).
    - Appends a complete audit record to `SUBMISSION_AUDIT_LOG.md`.
    - Raises ValueError if ANY check fails.
    """
    sub_p = Path(csv_path)
    log_p = Path(audit_log_path)
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if not np.isfinite(reference_oof_auc) or not (0.5 < float(reference_oof_auc) < 1.0):
        raise ValueError(f"reference_oof_auc must be finite in (0.5, 1.0); got {reference_oof_auc}")

    if not sub_p.is_file():
        raise FileNotFoundError(f"Submission CSV does not exist: {sub_p}")
    if sub_p.stat().st_size == 0:
        raise ValueError(f"Submission CSV is empty (0 bytes): {sub_p}")

    sha256_hex = _sha256_file(sub_p)
    errors: list[str] = []

    # 1. Raw header & physical non-blank line count check
    with sub_p.open("r", encoding="utf-8") as f:
        first_line = f.readline()
        header_raw = first_line.rstrip("\r\n")
        non_empty_data_lines = 0
        blank_lines = 0
        for line in f:
            if line.strip() == "":
                blank_lines += 1
            else:
                non_empty_data_lines += 1

    if header_raw != "id,is_fraud":
        errors.append(f"Invalid CSV header: expected exact 'id,is_fraud', got {header_raw!r}")
    if blank_lines > 0:
        errors.append(f"CSV contains {blank_lines} blank/whitespace-only lines")
    if non_empty_data_lines != NTE:
        errors.append(f"Data row count mismatch: expected {NTE}, got {non_empty_data_lines}")

    # 2. Strict Polars schema & null parsing (read as Utf8 first to catch literal 'NaN'/'inf'/'' tokens)
    n_rows = non_empty_data_lines
    id_match = False
    p_min = p_max = p_mean = p_std = p_q99 = None
    p_nunique = 0

    if not errors:
        try:
            df_str = pl.read_csv(
                sub_p,
                has_header=True,
                schema_overrides={"id": pl.Utf8, "is_fraud": pl.Utf8},
                null_values=[],
                ignore_errors=False,
            )
        except Exception as exc:
            errors.append(f"CSV parsing failed: {exc}")
            df_str = None

        if df_str is not None:
            if df_str.columns != ["id", "is_fraud"]:
                errors.append(f"Parsed columns mismatch: expected ['id', 'is_fraud'], got {df_str.columns}")
            elif len(df_str) != NTE:
                errors.append(f"Parsed row count mismatch: expected {NTE}, got {len(df_str)}")
            else:
                n_rows = len(df_str)
                # Reject empty strings or non-numeric tokens strictly
                id_cast = df_str["id"].cast(pl.Int64, strict=False)
                pred_cast = df_str["is_fraud"].cast(pl.Float64, strict=False)
                bad_ids = int(id_cast.null_count())
                bad_preds = int(pred_cast.null_count())
                if bad_ids > 0:
                    errors.append(f"Column 'id' contains {bad_ids} null or non-integer values")
                if bad_preds > 0:
                    errors.append(f"Column 'is_fraud' contains {bad_preds} null or non-float values")

                if bad_ids == 0 and bad_preds == 0:
                    ids_np = id_cast.to_numpy()
                    preds_np = pred_cast.to_numpy()
                    del df_str, id_cast, pred_cast

                    expected_ids = np.arange(TEST_ID_START, TEST_ID_END + 1, dtype=np.int64)
                    id_match = bool(np.array_equal(ids_np, expected_ids))
                    if not id_match:
                        errors.append(
                            f"ID sequence does not match exact {TEST_ID_START}..{TEST_ID_END} "
                            f"(got first={ids_np[0]}, last={ids_np[-1]}, nunique={len(np.unique(ids_np))})"
                        )

                    if sample_sub_path is not None and Path(sample_sub_path).is_file():
                        ss_ids = pl.read_csv(sample_sub_path, columns=["id"])["id"].to_numpy()
                        if not np.array_equal(ids_np, ss_ids):
                            errors.append("ID column does not match sample_submission.csv['id']")
                        del ss_ids

                    if not np.isfinite(preds_np).all():
                        n_nonfinite = int(np.sum(~np.isfinite(preds_np)))
                        errors.append(f"Column 'is_fraud' contains {n_nonfinite} NaN or Inf values")
                    else:
                        p_min = float(preds_np.min())
                        p_max = float(preds_np.max())
                        p_mean = float(preds_np.mean())
                        p_std = float(preds_np.std())
                        p_q99 = float(np.quantile(preds_np, 0.99))
                        p_nunique = int(len(np.unique(preds_np)))

                        if not (p_min > 0.0 and p_max < 1.0):
                            n_out = int(np.sum((preds_np <= 0.0) | (preds_np >= 1.0)))
                            errors.append(
                                f"Predictions must lie strictly inside open interval (0.0, 1.0); "
                                f"got min={p_min:.8g}, max={p_max:.8g} ({n_out} boundary/out-of-range rows)"
                            )
                        if p_nunique <= 50_000:
                            errors.append(
                                f"Degenerate submission distribution: nunique={p_nunique} <= 50,000"
                            )
                        if p_std <= 1e-6:
                            errors.append(f"Near-constant submission predictions: std={p_std:.3e}")

                    del ids_np, preds_np, expected_ids
                else:
                    del df_str, id_cast, pred_cast

    gc.collect()

    record: dict[str, Any] = {
        "timestamp_utc": ts_utc,
        "csv_path": str(sub_p.resolve()),
        "file_name": sub_p.name,
        "sha256": sha256_hex,
        "reference_oof_auc": float(reference_oof_auc),
        "header": header_raw,
        "n_rows": n_rows,
        "id_match": id_match,
        "min": f"{p_min:.8f}" if p_min is not None else "N/A",
        "max": f"{p_max:.8f}" if p_max is not None else "N/A",
        "mean": f"{p_mean:.8f}" if p_mean is not None else "N/A",
        "std": f"{p_std:.8f}" if p_std is not None else "N/A",
        "q99": f"{p_q99:.8f}" if p_q99 is not None else "N/A",
        "nunique": p_nunique,
        "notes": notes,
        "passed": len(errors) == 0,
        "errors": errors,
    }

    _append_submission_audit_log(log_p, record)

    if errors:
        raise ValueError(f"Submission validation FAILED for {sub_p.name}: " + "; ".join(errors))

    return record
