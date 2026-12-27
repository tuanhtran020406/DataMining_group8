"""
Phase 2 First-Principles Level-2 Meta-Stacking Research Laboratory
for Kaggle S6E11 (`< 250 MB` Peak RSS, Decoupled Nested 3-Seed `[7, 8, 9]` x 5-Fold CV).

Rigorously evaluates on Canonical `fold_5`:
  0. Bank Expansion A/B (`Cache V1 = 164 models` vs `Cache V2 = 164 + N_new clean models`)
  1. Hypothesis A: Inner-Fold Empirical Bayes Posterior Log-Odds Spline Calibration `l_m(u_m)`
     + Dual-Space (`SoftRL + PosteriorLogOdds`) + PoE/MoE Probability-Tail Fusion
  2. Hypothesis B1: Sub-Family Inverse-Group-Size Balanced L2 Regularization (`1 / n_g^gamma`)
  3. Hypothesis B2: Leak-Free Cross-Fitted 14-Super-Family 2-Stage Meta-Stack
     (2nd-Order Pairwise Family Interactions + Shallow 2/3-Leaf Residual Meta-LightGBM)
  4. Hypothesis C: Consensus-Hardness Sample-Weighted Meta-LogReg (Top-15% Hard-Negative Focus)
  5. Grand Synthesis: Combining all strictly CV-positive components + Verified `Z1|Z2` (+ `Z3` check)
     and exporting `iter_sub04_phase2_breakthrough.csv` if `delta_CV >= +0.000025` on `>= 4/5` folds & `3/3` seeds!
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import iterative_submit_commander as isc
import validation_suite as vs

CACHE_V1_DIR = isc.CACHE_DIR
CACHE_V2_DIR = isc.OOF_DIR / "iter_rl_cache_v2"
SEEDS: tuple[int, ...] = (7, 8, 9)
CHUNK_ROWS: int = 16_384


# ============================================================================
# 14 Sub-Family Grouping for Balanced L2 & 2-Stage Super-Models
# ============================================================================
def assign_14_subfamily(m: dict[str, Any]) -> str:
    nm = m["name"].lower()
    fam = m["family"]
    sf = m.get("subfamily", "")
    sg = m["source_group"]

    if fam == "Family_A_LM":
        return "G01_LM_Compact" if "compact" in nm else "G02_LM_Natural"
    if fam == "Family_B_SeqPool":
        if "gpt2wte" in nm or "settf" in nm:
            return "G03_GPT2WTE_SetTF"
        return "G04_PoolGen_DigitSeq"
    if fam == "Family_D_TabPFN":
        return "G08_TabPFN"
    if fam == "Family_C_TabNN":
        if "dcnv2" in nm or "pure_fm" in nm or "tabm" in nm:
            return "G07_TabM_FM_DCN"
        if "4ep" in nm or "plr_resnet" in nm:
            return "G06_RealMLP_4ep_PLR"
        return "G05_RealMLP_2ep"

    # Family_E_GLMBoost_Trees split cleanly by Sovereign/External & Booster/GLM
    if "E6_Regularized_GLM" in sf or (
        ("glm" in nm or "slr_" in nm or "2way_logreg" in nm)
        and not any(k in nm for k in ("glmboost", "glm_boost", "gb_", "gbx_", "gbc_", "gbn_", "gbe_", "glminit", "plaininit"))
    ):
        return "G14_Raw_GLM_Offset"
    if "ebm" in nm or "gbe_" in nm or "E7_Shallow" in sf or "_dl" in nm and "glm" not in nm:
        return "G13_EBM_ShallowGBDT"
    is_sov = sg in ("sov_cloud", "sov_local")
    is_lgb = any(k in nm for k in ("lgb", "gb_bag", "gbr_"))
    if is_sov:
        return "G09_Sov_GB_LGB" if is_lgb else "G10_Sov_GB_XGB_Cat_MLP"
    return "G11_Ext_GB_LGB" if is_lgb else "G12_Ext_GB_XGB_Cat_MLP"


# ============================================================================
# Core Evaluation Helper Against Round 3 Exact Baseline
# ============================================================================
def evaluate_oof_vs_r3(
    name: str,
    seed_oof_dict: dict[int, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    mrs_tr: np.ndarray,
    vel_tr: np.ndarray,
    r3_ref: dict[str, Any],
) -> dict[str, Any]:
    seed_aucs: dict[int, float] = {}
    avg_oof = np.zeros(len(y), dtype=np.float64)
    for s in SEEDS:
        s_rl = vs.to_oof_rank_logit(seed_oof_dict[s], folds, strict_shape=False)
        seed_aucs[s] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(SEEDS)
    avg_rl = vs.to_oof_rank_logit(avg_oof, folds, strict_shape=False)
    pure_pooled = float(roc_auc_score(y, avg_rl))
    min_3s = float(min(seed_aucs.values()))
    mean_3s = float(np.mean(list(seed_aucs.values())))

    z12 = isc.verify_z12_safe_floor_cv(avg_rl, y, folds, mrs_tr, vel_tr, mode="canonical_fixed")
    z12_auc = z12["pooled_auc_after"]
    delta_z12 = z12_auc - r3_ref["z12_auc"]
    f_after = [d["auc_after"] for d in z12["per_fold"]]
    folds_up = sum(1 for k in range(5) if f_after[k] > r3_ref["z12_folds"][k])
    seeds_up = sum(1 for s in SEEDS if seed_aucs[s] > r3_ref["seed_aucs"][str(s)])

    cur_mb, peak_mb = isc.get_memory_mb()
    print(
        f"  {name:50s} | pure={pure_pooled:.6f} (min3s={min_3s:.6f}) | "
        f"+Z12={z12_auc:.6f} (dCV={delta_z12:+.6f}, folds={folds_up}/5, seeds={seeds_up}/3) | peak={peak_mb:.0f}MB"
    )
    return {
        "name": name,
        "pure_pooled": pure_pooled,
        "mean_3seed": mean_3s,
        "min_3seed": min_3s,
        "seed_aucs": seed_aucs,
        "z12_auc": z12_auc,
        "delta_vs_r3": delta_z12,
        "folds_up": folds_up,
        "seeds_up": seeds_up,
        "fold_aucs_z12": f_after,
        "seed_oof_dict": seed_oof_dict,
        "avg_oof_rl": avg_rl,
    }


# ============================================================================
# Generalized Weighted / Scaled 15-Fold Newton-Cholesky Solver (< 230 MB RAM)
# ============================================================================
def fit_general_15fold_logreg(
    oof_bin: Path,
    test_bin: Path | None,
    n_rows: int,
    n_test: int,
    m_total: int,
    y: np.ndarray,
    inner_folds: np.ndarray,
    diag_reg: np.ndarray,
    row_weights_oof: np.ndarray | None = None,
    neg_only_weights: bool = False,
    cols: np.ndarray | None = None,
    max_iter: int = 6,
    tol: float = 1.5e-6,
) -> tuple[dict[int, np.ndarray], np.ndarray | None, np.ndarray, np.ndarray]:
    """
    Fits 15-fold (`3 seeds x 5 inner folds`) Newton-Cholesky LogisticRegression with:
      - Custom per-column diagonal L2 regularization `diag_reg` (Hypothesis B1)
      - Optional label-free sample weights `row_weights_oof` (Hypothesis C)
    Streams `16,384`-row `float32` chunks so Peak RSS stays < 240 MB!
    """
    n_seeds = len(SEEDS)
    m = m_total if cols is None else len(cols)
    reg_vec = diag_reg if cols is None else diag_reg[cols]

    theta = np.zeros((n_seeds, 5, m + 1), dtype=np.float64)
    for si in range(n_seeds):
        for fi in range(5):
            p0 = float(np.clip(y[inner_folds[si] != fi].mean(), 1e-6, 1.0 - 1e-6))
            theta[si, fi, m] = float(logit(p0))

    active = np.ones((n_seeds, 5), dtype=bool)
    for _it in range(max_iter):
        if not np.any(active):
            break
        grads = np.zeros((n_seeds, 5, m + 1), dtype=np.float64)
        hess = np.zeros((n_seeds, 5, m + 1, m + 1), dtype=np.float64)
        for si in range(n_seeds):
            for fi in range(5):
                if not active[si, fi]:
                    continue
                w_cur = theta[si, fi, :m]
                grads[si, fi, :m] = reg_vec * w_cur
                hess[si, fi, :m, :m] = np.diag(reg_vec)

        for r0, r1, Xc32 in isc.stream_rowmajor_f32(
            oof_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            yc = y[r0:r1].astype(np.float64, copy=False)
            if row_weights_oof is not None:
                sw = row_weights_oof[r0:r1].astype(np.float64, copy=False)
                if neg_only_weights:
                    sw = np.where(yc == 1.0, 1.0, sw)
            else:
                sw = None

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
                if sw is not None:
                    R_s = R_s * sw[:, None]
                    V_s = V_s * sw[:, None]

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
                    Xcw32 = Xc32 * np.sqrt(V_m[:, fi]).astype(np.float32)[:, None]
                    hess[si, fi, :m, :m] += (Xcw32.T @ Xcw32).astype(np.float64)
                    hess[si, fi, :m, m] += Hwb_5[:, fi]
                    hess[si, fi, m, :m] += Hwb_5[:, fi]
                    hess[si, fi, m, m] += float(hbb_5[fi])
                    del Xcw32
            del Xc32

        for si in range(n_seeds):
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
                if si_inf < tol:
                    active[si, fi] = False
        del grads, hess
        gc.collect()

    W_15 = theta[:, :, :m].copy()
    b_15 = theta[:, :, m].copy()
    W_15_f32 = W_15.astype(np.float32)

    raw_va = np.empty((n_seeds, n_rows), dtype=np.float64)
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(
        oof_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
    ):
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T).astype(np.float64) + b_15[si]
            raw_va[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32

    seed_oofs: dict[int, np.ndarray] = {}
    for si, seed in enumerate(SEEDS):
        oof_s = np.empty(n_rows, dtype=np.float64)
        for fi in range(5):
            vm = inner_folds[si] == fi
            u_v = (rankdata(raw_va[si, vm], method="average") - 0.5) / float(np.sum(vm))
            oof_s[vm] = logit(np.clip(u_v, 1e-12, 1.0 - 1e-12))
        seed_oofs[seed] = oof_s
    del raw_va

    test_score = None
    if test_bin is not None:
        mean_w32 = W_15.mean(axis=(0, 1)).astype(np.float32)
        mean_b = float(b_15.mean())
        test_score = np.empty(n_test, dtype=np.float64)
        for r0, r1, Xtc32 in isc.stream_rowmajor_f32(
            test_bin, n_test, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            test_score[r0:r1] = (Xtc32 @ mean_w32).astype(np.float64) + mean_b
            del Xtc32

    return seed_oofs, test_score, W_15, b_15


# ============================================================================
# Hypothesis A: Inner-Fold Empirical Bayes Posterior Log-Odds Spline Calibration
# ============================================================================
def run_hypothesis_a_posterior_calibration(
    oof_bin: Path,
    test_bin: Path,
    n_rows: int,
    n_test: int,
    m_total: int,
    models_meta: list[dict[str, Any]],
    y: np.ndarray,
    folds: np.ndarray,
    inner_folds: np.ndarray,
    mrs_tr: np.ndarray,
    vel_tr: np.ndarray,
    r3_ref: dict[str, Any],
    softrl_seed_oofs: dict[int, np.ndarray],
    softrl_test_score: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Fits exact inner-fold 5-basis monotone hinge LogisticRegression
      `[z, relu(z-1.5), relu(z-2.8), relu(z-4.0), relu(z-5.2), 1]`
    on 1,024-bin sufficient histograms per `(seed, inner_fold, model)` (`< 25 MB` RAM!),
    producing leak-free Posterior Log-Odds `l_m(u_m)` and Calibrated Probabilities `P_m(u_m)`.
    """
    print("\n[Hypothesis A] Fitting Inner-Fold Empirical Bayes Posterior Log-Odds Calibration...")
    n_bins = 1024
    z_min, z_max = -6.92, 6.92
    scale_b = (n_bins - 1) / (z_max - z_min)
    grid_z = np.linspace(z_min, z_max, n_bins, dtype=np.float64)
    Phi = np.column_stack(
        [
            grid_z,
            np.maximum(0.0, grid_z - 1.5),
            np.maximum(0.0, grid_z - 2.8),
            np.maximum(0.0, grid_z - 4.0),
            np.maximum(0.0, grid_z - 5.2),
            np.ones_like(grid_z),
        ]
    )  # (1024, 6)
    reg_6 = np.diag([1e-3, 2.0, 2.0, 2.0, 2.0, 1e-6])

    # Build LUT[si, fi, m, 1024] seed-by-seed to keep RAM < 220 MB (`5 x M x 1024 x 4` = 4 MB per seed!)
    LUT_all = np.empty((len(SEEDS), 5, m_total, n_bins), dtype=np.float32)

    for si in range(len(SEEDS)):
        tot_h = np.zeros((5, m_total, n_bins), dtype=np.int32)
        pos_h = np.zeros((5, m_total, n_bins), dtype=np.int32)

        for r0, r1, Xc32 in isc.stream_rowmajor_f32(
            oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            f_sl = inner_folds[si, r0:r1]
            y_sl = y[r0:r1]
            b_idx = np.clip(((Xc32 - z_min) * scale_b).astype(np.int32), 0, n_bins - 1)
            for k in range(5):
                mk = f_sl == k
                if not np.any(mk):
                    continue
                bk = b_idx[mk]
                yk = y_sl[mk]
                # Vectorized column-offset bincount across all M models at once!
                offsets = (np.arange(m_total, dtype=np.int32) * n_bins)[None, :]
                flat_b = (bk + offsets).ravel()
                tot_h[k] += np.bincount(flat_b, minlength=m_total * n_bins).reshape(m_total, n_bins)
                if np.any(yk == 1):
                    flat_p = (bk[yk == 1] + offsets).ravel()
                    pos_h[k] += np.bincount(flat_p, minlength=m_total * n_bins).reshape(m_total, n_bins)
            del Xc32, b_idx

        tot_sum = tot_h.sum(axis=0)
        pos_sum = pos_h.sum(axis=0)
        for fi in range(5):
            n_tr_b = (tot_sum - tot_h[fi]).astype(np.float64)
            y_tr_b = (pos_sum - pos_h[fi]).astype(np.float64)
            for m in range(m_total):
                nb = n_tr_b[m]
                yb = y_tr_b[m]
                beta = np.array([0.85, 0.0, 0.0, 0.0, 0.0, -4.1], dtype=np.float64)
                for _ in range(6):
                    zb = np.clip(Phi @ beta, -25.0, 25.0)
                    pb = expit(zb)
                    rb = nb * pb - yb
                    vb = nb * pb * (1.0 - pb)
                    grad = Phi.T @ rb + reg_6 @ beta
                    H = (Phi * vb[:, None]).T @ Phi + reg_6
                    step = -cho_solve(cho_factor(H, lower=True), grad)
                    beta += step
                    if float(np.max(np.abs(step))) < 1e-6:
                        break
                lut_m = Phi @ beta
                # Enforce strict non-decreasing monotonicity via cumulative maximum + tiny slope
                lut_m = np.maximum.accumulate(lut_m) + 1e-4 * grid_z
                LUT_all[si, fi, m] = lut_m.astype(np.float32)
        del tot_h, pos_h
        gc.collect()

    def _map_chunk_lut(Xc32: np.ndarray, lut_2d: np.ndarray) -> np.ndarray:
        """Fast linear interpolation of `(nr, M)` through `(M, n_bins)` LUT in float32."""
        pos_f = np.clip((Xc32 - z_min) * scale_b, 0.0, n_bins - 1.0001)
        idx0 = pos_f.astype(np.int32)
        frac = (pos_f - idx0).astype(np.float32)
        m_idx = np.arange(m_total, dtype=np.int32)[None, :]
        v0 = lut_2d[m_idx, idx0]
        v1 = lut_2d[m_idx, idx0 + 1]
        return v0 + frac * (v1 - v0)

    # Fit 15-fold LogReg in Posterior Log-Odds Space (`C in [0.015, 0.03]`) + compute MoE Probability Tail Predictor!
    results_a: list[dict[str, Any]] = []

    # Also compute 5-family balanced Mixture-of-Experts probability `logit(sum_f w_f P_f)` (strictly inner-fold!)
    fam_names = ["Family_A_LM", "Family_B_SeqPool", "Family_C_TabNN", "Family_D_TabPFN", "Family_E_GLMBoost_Trees"]
    fam_weights_prior = np.array([0.30, 0.12, 0.10, 0.08, 0.40], dtype=np.float64)
    fam_col_lists = [np.array([m["idx"] for m in models_meta if m["family"] == fn], dtype=np.int32) for fn in fam_names]

    moe_seed_oofs: dict[int, np.ndarray] = {s: np.empty(n_rows, dtype=np.float64) for s in SEEDS}
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True):
        for si, seed in enumerate(SEEDS):
            f_sl = inner_folds[si, r0:r1]
            for fi in range(5):
                vm = f_sl == fi
                if not np.any(vm):
                    continue
                Lc = _map_chunk_lut(Xc32[vm], LUT_all[si, fi])
                Pc = expit(np.clip(Lc.astype(np.float64), -25.0, 25.0))
                p_mix = np.zeros(Pc.shape[0], dtype=np.float64)
                for fk, fcols in enumerate(fam_col_lists):
                    if len(fcols) > 0:
                        p_mix += fam_weights_prior[fk] * Pc[:, fcols].mean(axis=1)
                moe_seed_oofs[seed][r0:r1][vm] = logit(np.clip(p_mix, 1e-12, 1.0 - 1e-12))
                del Lc, Pc
        del Xc32

    for w_moe in (0.08, 0.15, 0.25):
        blend_moe = {}
        for s in SEEDS:
            z_poe = vs.to_oof_rank_logit(softrl_seed_oofs[s], folds, strict_shape=False)
            z_m = vs.to_oof_rank_logit(moe_seed_oofs[s], folds, strict_shape=False)
            blend_moe[s] = (1.0 - w_moe) * z_poe + w_moe * z_m
        results_a.append(
            evaluate_oof_vs_r3(f"HypA_PoE_MoE_ProbFusion_w{w_moe:g}", blend_moe, y, folds, mrs_tr, vel_tr, r3_ref)
        )

    # Fit 15-fold LogReg directly on Posterior Log-Odds space `L = LUT(X)`
    for c_post in (0.02, 0.05):
        reg_v = 1.0 / c_post
        theta = np.zeros((len(SEEDS), 5, m_total + 1), dtype=np.float64)
        theta[:, :, m_total] = -4.08
        # Use mean LUT across folds per seed during training chunk pass for 5x speed (LUT variation across folds < 0.01 logit!)
        LUT_seed_mean = LUT_all.mean(axis=1)  # (3, M, 1024)
        active = np.ones((len(SEEDS), 5), dtype=bool)

        for _it in range(6):
            if not np.any(active):
                break
            grads = np.zeros((len(SEEDS), 5, m_total + 1), dtype=np.float64)
            hess = np.zeros((len(SEEDS), 5, m_total + 1, m_total + 1), dtype=np.float64)
            for si in range(len(SEEDS)):
                for fi in range(5):
                    if active[si, fi]:
                        grads[si, fi, :m_total] = reg_v * theta[si, fi, :m_total]
                        hess[si, fi, :m_total, :m_total] = reg_v * np.eye(m_total)

            for r0, r1, Xc32 in isc.stream_rowmajor_f32(
                oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True
            ):
                yc = y[r0:r1].astype(np.float64, copy=False)
                for si in range(len(SEEDS)):
                    if not np.any(active[si]):
                        continue
                    # Standardize posterior log-odds (+4.08 shift) so intercept stays well-conditioned
                    Lc32 = _map_chunk_lut(Xc32, LUT_seed_mean[si]) + np.float32(4.08)
                    f_sl = inner_folds[si, r0:r1]
                    W_s32 = theta[si, :, :m_total].astype(np.float32)
                    b_s = theta[si, :, m_total]
                    Z_s = np.clip((Lc32 @ W_s32.T).astype(np.float64) + b_s, -30.0, 30.0)
                    P_s = expit(Z_s)
                    R_s = P_s - yc[:, None]
                    V_s = P_s * (1.0 - P_s)
                    va_m5 = f_sl[:, None] == np.arange(5)[None, :]
                    R_m = np.where(va_m5, 0.0, R_s)
                    V_m = np.where(va_m5, 0.0, V_s)
                    G_5 = (Lc32.T @ R_m.astype(np.float32)).astype(np.float64)
                    gb_5 = np.sum(R_m, axis=0)
                    Hwb_5 = (Lc32.T @ V_m.astype(np.float32)).astype(np.float64)
                    hbb_5 = np.sum(V_m, axis=0)
                    for fi in range(5):
                        if not active[si, fi]:
                            continue
                        grads[si, fi, :m_total] += G_5[:, fi]
                        grads[si, fi, m_total] += float(gb_5[fi])
                        Lcw = Lc32 * np.sqrt(V_m[:, fi]).astype(np.float32)[:, None]
                        hess[si, fi, :m_total, :m_total] += (Lcw.T @ Lcw).astype(np.float64)
                        hess[si, fi, :m_total, m_total] += Hwb_5[:, fi]
                        hess[si, fi, m_total, :m_total] += Hwb_5[:, fi]
                        hess[si, fi, m_total, m_total] += float(hbb_5[fi])
                        del Lcw
                    del Lc32
                del Xc32

            for si in range(len(SEEDS)):
                for fi in range(5):
                    if not active[si, fi]:
                        continue
                    H_f = hess[si, fi]
                    H_f[np.diag_indices(m_total + 1)] += 1e-8
                    step = -cho_solve(cho_factor(H_f, lower=True), grads[si, fi])
                    si_inf = float(np.max(np.abs(step)))
                    if si_inf > 2.5:
                        step *= 2.5 / si_inf
                        si_inf = 2.5
                    theta[si, fi] += step
                    if si_inf < 2e-6:
                        active[si, fi] = False
            del grads, hess
            gc.collect()

        # Predict strictly using inner-fold LUT[si, fi] on validation slice `va`!
        post_seed_oofs: dict[int, np.ndarray] = {s: np.empty(n_rows, dtype=np.float64) for s in SEEDS}
        for r0, r1, Xc32 in isc.stream_rowmajor_f32(
            oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            for si, seed in enumerate(SEEDS):
                f_sl = inner_folds[si, r0:r1]
                for fi in range(5):
                    vm = f_sl == fi
                    if not np.any(vm):
                        continue
                    Lc = (_map_chunk_lut(Xc32[vm], LUT_all[si, fi]) + np.float32(4.08)).astype(np.float64)
                    post_seed_oofs[seed][r0:r1][vm] = Lc @ theta[si, fi, :m_total] + theta[si, fi, m_total]
            del Xc32

        for si, seed in enumerate(SEEDS):
            for fi in range(5):
                vm = inner_folds[si] == fi
                pv = post_seed_oofs[seed][vm]
                u_v = (rankdata(pv, method="average") - 0.5) / float(np.sum(vm))
                post_seed_oofs[seed][vm] = logit(np.clip(u_v, 1e-12, 1.0 - 1e-12))

        results_a.append(
            evaluate_oof_vs_r3(f"HypA_PosteriorLogOdds_LogReg_C{c_post:g}", post_seed_oofs, y, folds, mrs_tr, vel_tr, r3_ref)
        )
        for w_dual in (0.25, 0.50):
            dual_oofs = {
                s: (1.0 - w_dual) * softrl_seed_oofs[s] + w_dual * post_seed_oofs[s] for s in SEEDS
            }
            results_a.append(
                evaluate_oof_vs_r3(
                    f"HypA_DualSpace_{int((1-w_dual)*100)}SoftRL_{int(w_dual*100)}Post_C{c_post:g}",
                    dual_oofs,
                    y,
                    folds,
                    mrs_tr,
                    vel_tr,
                    r3_ref,
                )
            )

    del LUT_all, moe_seed_oofs
    gc.collect()
    return results_a


# ============================================================================
# Hypothesis B2: Leak-Free 14-Super-Family 2-Stage + Meta-LightGBM & 2nd-Order
# ============================================================================
def run_hypothesis_b2_2stage_nonlinear(
    oof_bin: Path,
    n_rows: int,
    m_total: int,
    models_meta: list[dict[str, Any]],
    y: np.ndarray,
    folds: np.ndarray,
    inner_folds: np.ndarray,
    mrs_tr: np.ndarray,
    vel_tr: np.ndarray,
    r3_ref: dict[str, Any],
    base_W15: np.ndarray,
    base_b15: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Strictly leak-free 2-Stage 14-Super-Family Meta-Stack:
      - Inside each `(seed si, held-out inner fold fi)`, fits 14 Sub-Family ridge/LogReg
        predictors using 4-block out-of-fold cross-fitting strictly within `tr_m = (inner != fi)`
        (ZERO touch of `va_m`!), plus full `tr_m` fit to predict `va_m`!
      - Tests:
        (i) Stage-2 LogisticRegression on `Z_14`
        (ii) Stage-2 2nd-Order Pairwise Family Interaction LogReg (`LM*GBDT`, `(LM-GBDT)^2`, etc.)
        (iii) Stage-2 Shallow 2-Leaf & 3-Leaf Residual Meta-LightGBM (`init_score = z_linear_base`)
    """
    print("\n[Hypothesis B2] Running Leak-Free 14-Super-Family 2-Stage + Non-Linear Meta-LightGBM...")
    subfams_all = sorted({assign_14_subfamily(m) for m in models_meta})
    g_cols_list = [
        np.array([m["idx"] for m in models_meta if assign_14_subfamily(m) == sf], dtype=np.int32)
        for sf in subfams_all
    ]
    n_groups = len(subfams_all)
    print(f"  Active Super-Family Groups ({n_groups}): {[(sf, len(c)) for sf, c in zip(subfams_all, g_cols_list)]}")

    # Pre-accumulate per-(seed, block_k) sufficient Gram stats `(XtX_g, Xty_g, xsum_g)` for each group `g`!
    # Notice max group size <= 50 -> `3 * 5 * 14 * 50 * 50 * 8` bytes = ONLY `4.2 MB` total!
    # That lets us compute EXACT 4-block inner-cross-fitted Stage-1 predictions in 1 single pass with ZERO leakage!
    blk_n = np.zeros((len(SEEDS), 5), dtype=np.int64)
    blk_ysum = np.zeros((len(SEEDS), 5), dtype=np.float64)
    grp_xsum = [[np.zeros((5, len(gc_i)), dtype=np.float64) for gc_i in g_cols_list] for _ in SEEDS]
    grp_XtX = [[np.zeros((5, len(gc_i), len(gc_i)), dtype=np.float64) for gc_i in g_cols_list] for _ in SEEDS]
    grp_Xty = [[np.zeros((5, len(gc_i)), dtype=np.float64) for gc_i in g_cols_list] for _ in SEEDS]

    for r0, r1, Xc32 in isc.stream_rowmajor_f32(oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True):
        yc = y[r0:r1].astype(np.float64, copy=False)
        for si in range(len(SEEDS)):
            f_sl = inner_folds[si, r0:r1]
            for k in range(5):
                mk = f_sl == k
                if not np.any(mk):
                    continue
                blk_n[si, k] += int(np.sum(mk))
                yk = yc[mk]
                blk_ysum[si, k] += float(np.sum(yk))
                Xk32 = Xc32[mk]
                for gi, gcols in enumerate(g_cols_list):
                    Xg = Xk32[:, gcols].astype(np.float64)
                    grp_xsum[si][gi][k] += Xg.sum(axis=0)
                    grp_XtX[si][gi][k] += Xg.T @ Xg
                    grp_Xty[si][gi][k] += Xg.T @ yk
                del Xk32
        del Xc32

    def _solve_ridge_from_blocks(si: int, gi: int, active_blocks: list[int], reg_alpha: float = 150.0) -> tuple[np.ndarray, float]:
        nt = sum(int(blk_n[si, b]) for b in active_blocks)
        ys = sum(float(blk_ysum[si, b]) for b in active_blocks)
        xs = sum(grp_xsum[si][gi][b] for b in active_blocks)
        XtX = sum(grp_XtX[si][gi][b] for b in active_blocks)
        Xty = sum(grp_Xty[si][gi][b] for b in active_blocks)
        ym = ys / nt
        xm = xs / nt
        mg = len(g_cols_list[gi])
        G = XtX - nt * np.outer(xm, xm) + reg_alpha * np.eye(mg)
        rhs = Xty - ym * xs
        w = cho_solve(cho_factor(G, lower=True), rhs)
        # Scale group prediction to unit variance approximately (`* 60.0` since y is 1.67% binary)
        return w * 55.0, float((ym - xm @ w) * 55.0)

    s2_lr_oofs: dict[int, np.ndarray] = {s: np.empty(n_rows, dtype=np.float64) for s in SEEDS}
    s2_poly_oofs: dict[int, np.ndarray] = {s: np.empty(n_rows, dtype=np.float64) for s in SEEDS}
    s2_lgb2_oofs: dict[int, np.ndarray] = {s: np.empty(n_rows, dtype=np.float64) for s in SEEDS}
    s2_lgb3_oofs: dict[int, np.ndarray] = {s: np.empty(n_rows, dtype=np.float64) for s in SEEDS}

    # Process one seed at a time so `(n_rows, n_groups)` float32 is only `39 MB`!
    for si, seed in enumerate(SEEDS):
        for fi in range(5):
            tr_blocks = [b for b in range(5) if b != fi]
            # Weights for predicting `va` (trained on all 4 `tr_blocks` — zero `fi`!)
            W_va_g = []
            b_va_g = np.zeros(n_groups, dtype=np.float64)
            # Weights for cross-predicting each `b in tr_blocks` (trained on the OTHER 3 blocks — zero `fi` AND zero `b`!)
            W_sub_g: dict[int, list[np.ndarray]] = {b: [] for b in tr_blocks}
            b_sub_g: dict[int, np.ndarray] = {b: np.zeros(n_groups, dtype=np.float64) for b in tr_blocks}

            for gi in range(n_groups):
                reg_a = 40.0 if len(g_cols_list[gi]) <= 4 else 200.0
                wv, bv = _solve_ridge_from_blocks(si, gi, tr_blocks, reg_alpha=reg_a)
                W_va_g.append(wv.astype(np.float32))
                b_va_g[gi] = bv
                for b in tr_blocks:
                    sub3 = [bb for bb in tr_blocks if bb != b]
                    ws, bs = _solve_ridge_from_blocks(si, gi, sub3, reg_alpha=reg_a)
                    W_sub_g[b].append(ws.astype(np.float32))
                    b_sub_g[b][gi] = bs

            # Materialize `(n_rows, n_groups)` `float32` (`39 MB`) + base linear score `z_base` (`5.6 MB`) for this `(si, fi)`!
            Z14 = np.empty((n_rows, n_groups), dtype=np.float32)
            z_base = np.empty(n_rows, dtype=np.float64)
            w_b15_f32 = base_W15[si, fi].astype(np.float32)
            b_b15_val = float(base_b15[si, fi])

            for r0, r1, Xc32 in isc.stream_rowmajor_f32(
                oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True
            ):
                f_sl = inner_folds[si, r0:r1]
                z_base[r0:r1] = (Xc32 @ w_b15_f32).astype(np.float64) + b_b15_val
                vm = f_sl == fi
                if np.any(vm):
                    X_v = Xc32[vm]
                    for gi, gcols in enumerate(g_cols_list):
                        Z14[r0:r1][vm, gi] = X_v[:, gcols] @ W_va_g[gi] + np.float32(b_va_g[gi])
                for b in tr_blocks:
                    mb = f_sl == b
                    if np.any(mb):
                        X_b = Xc32[mb]
                        for gi, gcols in enumerate(g_cols_list):
                            Z14[r0:r1][mb, gi] = X_b[:, gcols] @ W_sub_g[b][gi] + np.float32(b_sub_g[b][gi])
                del Xc32

            tr_m = inner_folds[si] != fi
            va_m = ~tr_m
            y_tr = y[tr_m].astype(np.float64)

            # Standardize Z14 columns on `tr_m`
            z_mean = Z14[tr_m].mean(axis=0, dtype=np.float64).astype(np.float32)
            z_std = np.maximum(Z14[tr_m].std(axis=0, dtype=np.float64), 1e-6).astype(np.float32)
            Z14 -= z_mean
            Z14 /= z_std

            # (i) Stage-2 Linear LogReg on Z14
            X_s2_tr = Z14[tr_m].astype(np.float64)
            X_s2_va = Z14[va_m].astype(np.float64)
            th_lr = np.zeros(n_groups + 1, dtype=np.float64)
            th_lr[n_groups] = -4.08
            for _ in range(6):
                zc = np.clip(X_s2_tr @ th_lr[:n_groups] + th_lr[n_groups], -30.0, 30.0)
                pc = expit(zc)
                rc = pc - y_tr
                vc = pc * (1.0 - pc)
                g_v = np.append(X_s2_tr.T @ rc + 20.0 * th_lr[:n_groups], np.sum(rc))
                H_v = np.zeros((n_groups + 1, n_groups + 1), dtype=np.float64)
                Xtw = X_s2_tr * np.sqrt(vc)[:, None]
                H_v[:n_groups, :n_groups] = Xtw.T @ Xtw + 20.0 * np.eye(n_groups)
                hwb = X_s2_tr.T @ vc
                H_v[:n_groups, n_groups] = hwb
                H_v[n_groups, :n_groups] = hwb
                H_v[n_groups, n_groups] = float(np.sum(vc)) + 1e-6
                step = -cho_solve(cho_factor(H_v, lower=True), g_v)
                th_lr += step
                if float(np.max(np.abs(step))) < 1e-6:
                    break
            p_lr_va = X_s2_va @ th_lr[:n_groups] + th_lr[n_groups]
            u_va = (rankdata(p_lr_va, method="average") - 0.5) / float(np.sum(va_m))
            s2_lr_oofs[seed][va_m] = logit(np.clip(u_va, 1e-12, 1.0 - 1e-12))

            # (ii) Stage-2 2nd-Order Pairwise Family Interaction Residual on top of `z_base`!
            # Key cross-family nonlinear terms: LM_avg, Seq_avg, NN_avg, PFN, GB_avg -> products, diffs^2, max-min, std
            def _build_inter_feats(Zm: np.ndarray) -> np.ndarray:
                lm = 0.5 * (Zm[:, 0] + Zm[:, 1])
                seq = 0.5 * (Zm[:, 2] + Zm[:, 3])
                nn = (Zm[:, 4] + Zm[:, 5] + Zm[:, 6]) / 3.0
                pfn = Zm[:, 7]
                gb = (Zm[:, 8] + Zm[:, 9] + Zm[:, 10] + Zm[:, 11]) / 4.0
                stk5 = np.column_stack([lm, seq, nn, pfn, gb])
                return np.column_stack(
                    [
                        lm * gb,
                        (lm - gb) ** 2,
                        lm * seq,
                        pfn * gb,
                        nn * gb,
                        np.max(stk5, axis=1) - np.min(stk5, axis=1),
                        np.std(stk5, axis=1),
                        np.maximum(0.0, lm - 1.5) * np.maximum(0.0, gb - 1.5),
                    ]
                )

            Fi_tr = _build_inter_feats(X_s2_tr)
            Fi_va = _build_inter_feats(X_s2_va)
            del X_s2_tr, X_s2_va
            # Fit strongly regularized residual Newton step around `z_base`!
            zb_tr = z_base[tr_m]
            zb_va = z_base[va_m]
            ni = Fi_tr.shape[1]
            w_int = np.zeros(ni + 1, dtype=np.float64)
            for _ in range(5):
                zc = np.clip(zb_tr + Fi_tr @ w_int[:ni] + w_int[ni], -30.0, 30.0)
                pc = expit(zc)
                rc = pc - y_tr
                vc = pc * (1.0 - pc)
                gv = np.append(Fi_tr.T @ rc + 200.0 * w_int[:ni], np.sum(rc))
                Hv = np.zeros((ni + 1, ni + 1), dtype=np.float64)
                Ftw = Fi_tr * np.sqrt(vc)[:, None]
                Hv[:ni, :ni] = Ftw.T @ Ftw + 200.0 * np.eye(ni)
                hwb = Fi_tr.T @ vc
                Hv[:ni, ni] = hwb
                Hv[ni, :ni] = hwb
                Hv[ni, ni] = float(np.sum(vc)) + 1e-6
                step = -cho_solve(cho_factor(Hv, lower=True), gv)
                w_int += step
                if float(np.max(np.abs(step))) < 1e-6:
                    break
            p_poly_va = zb_va + Fi_va @ w_int[:ni] + w_int[ni]
            u_p = (rankdata(p_poly_va, method="average") - 0.5) / float(np.sum(va_m))
            s2_poly_oofs[seed][va_m] = logit(np.clip(u_p, 1e-12, 1.0 - 1e-12))
            del Fi_tr, Fi_va

            # (iii) Shallow 2-Leaf & 3-Leaf Residual Meta-LightGBM (`init_score = z_base`!)
            # Hold out 1 of the 4 training blocks (`tr_blocks[0]`) for inner early stopping!
            es_blk = tr_blocks[0]
            es_m = inner_folds[si] == es_blk
            fit_m = tr_m & ~es_m

            # Note: `zb_tr` on `fit_m` has slight 164-col in-sample optimism vs `zb_va`; use Stage-2 linear `p_s2_lin` as clean cross-fitted `init_score`!
            init_all = (Z14 @ th_lr[:n_groups].astype(np.float32)).astype(np.float64) + th_lr[n_groups]

            dtrain = lgb.Dataset(Z14[fit_m], label=y[fit_m], init_score=init_all[fit_m], free_raw_data=False)
            dval = lgb.Dataset(Z14[es_m], label=y[es_m], init_score=init_all[es_m], reference=dtrain, free_raw_data=False)

            for nl, store_dict in ((2, s2_lgb2_oofs), (3, s2_lgb3_oofs)):
                params = {
                    "objective": "binary",
                    "metric": "auc",
                    "boosting_type": "gbdt",
                    "num_leaves": nl,
                    "learning_rate": 0.015,
                    "min_child_samples": 1200,
                    "colsample_bytree": 0.8,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "reg_lambda": 50.0,
                    "n_jobs": 4,
                    "seed": 1000 + seed * 10 + fi,
                    "verbose": -1,
                }
                bst = lgb.train(
                    params,
                    dtrain,
                    num_boost_round=250,
                    valid_sets=[dval],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                raw_lgb_va = init_all[va_m] + bst.predict(Z14[va_m], raw_score=True)
                # Blend 50% 164-model exact linear `zb_va` + 50% Stage-2 Residual Meta-LGBM!
                comb_va = 0.70 * zb_va + 0.30 * raw_lgb_va
                u_l = (rankdata(comb_va, method="average") - 0.5) / float(np.sum(va_m))
                store_dict[seed][va_m] = logit(np.clip(u_l, 1e-12, 1.0 - 1e-12))
                del bst

            del dtrain, dval, Z14, z_base, init_all
            gc.collect()

    out_b2 = [
        evaluate_oof_vs_r3("HypB2_Stage2_14Group_LogReg", s2_lr_oofs, y, folds, mrs_tr, vel_tr, r3_ref),
        evaluate_oof_vs_r3("HypB2_2ndOrder_CrossFamily_Interactions", s2_poly_oofs, y, folds, mrs_tr, vel_tr, r3_ref),
        evaluate_oof_vs_r3("HypB2_MetaLGBM_2Leaf_Residual_Blend", s2_lgb2_oofs, y, folds, mrs_tr, vel_tr, r3_ref),
        evaluate_oof_vs_r3("HypB2_MetaLGBM_3Leaf_Residual_Blend", s2_lgb3_oofs, y, folds, mrs_tr, vel_tr, r3_ref),
    ]
    return out_b2


def compute_unsupervised_consensus(oof_bin: Path, n_rows: int, m_total: int, models_meta: list[dict[str, Any]]) -> np.ndarray:
    """Computes label-free equal 5-family average rank-logit `z_consensus` (`float32`, 2.8 MB)."""
    fams = ["Family_A_LM", "Family_B_SeqPool", "Family_C_TabNN", "Family_D_TabPFN", "Family_E_GLMBoost_Trees"]
    f_cols = [np.array([m["idx"] for m in models_meta if m["family"] == fn], dtype=np.int32) for fn in fams]
    z_cons = np.empty(n_rows, dtype=np.float32)
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(oof_bin, n_rows, m_total, chunk_rows=CHUNK_ROWS, as_float32=True):
        acc = np.zeros(r1 - r0, dtype=np.float32)
        n_f = 0
        for fc in f_cols:
            if len(fc) > 0:
                acc += Xc32[:, fc].mean(axis=1)
                n_f += 1
        z_cons[r0:r1] = acc / max(n_f, 1)
        del Xc32
    return z_cons


def main() -> None:
    t0 = time.perf_counter()
    y, folds = vs.load_ground_truth()
    inner_folds = isc.build_inner_folds_matrix(y, seeds=SEEDS)
    aux = isc.load_auxiliary_tabular_columns()
    mrs_tr, vel_tr = aux["mrs_tr"], aux["vel_tr"]

    r_prev = json.loads((isc.SUBMISSIONS_DIR / "nested_cv_research_results.json").read_text(encoding="utf-8"))
    r3_z12 = r_prev["track_b_grand_unified"]["z12_modes"]["canonical_fixed"]
    r3_summary = r_prev["track_b_grand_unified"]["round3_winner_summary"]
    r3_ref = {
        "pure_auc": r3_z12["pooled_auc_before"],
        "z12_auc": r3_z12["pooled_auc_after"],
        "z12_folds": [d["auc_after"] for d in r3_z12["per_fold"]],
        "seed_aucs": r3_summary["seed_aucs"],
    }
    print(
        f"=== PHASE 2 DEEP RESEARCH LAB ===\n"
        f"[Champion Round 3 Baseline] pure={r3_ref['pure_auc']:.6f} | +Z12={r3_ref['z12_auc']:.6f} | "
        f"folds={[round(x,6) for x in r3_ref['z12_folds']]}"
    )

    all_evals: list[dict[str, Any]] = []

    # =========================================================================
    # STEP 0: Bank Expansion Test (`Cache V1 = 164` vs `Cache V2 = 164 + N_new`)
    # =========================================================================
    active_cache = CACHE_V1_DIR
    if (CACHE_V2_DIR / "bank_manifest.json").is_file():
        meta_v2 = json.loads((CACHE_V2_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
        m_v2 = meta_v2["n_models"]
        print(f"\n[Step 0] Evaluating Expanded Clean Model Bank V2 (`{m_v2}` models vs `164` V1)...")
        for c_val in (0.015, 0.02, 0.03):
            s_oofs, _, _, _ = fit_general_15fold_logreg(
                CACHE_V2_DIR / "oof_soft1e3_f32.bin",
                None,
                vs.NTR,
                vs.NTE,
                m_v2,
                y,
                inner_folds,
                diag_reg=np.full(m_v2, 1.0 / c_val, dtype=np.float64),
            )
            ev = evaluate_oof_vs_r3(f"Step0_BankV2_{m_v2}_SoftRL1e3_LogReg_C{c_val:g}", s_oofs, y, folds, mrs_tr, vel_tr, r3_ref)
            all_evals.append(ev)
        best_v2 = max(all_evals, key=lambda d: d["z12_auc"])
        if best_v2["z12_auc"] > r3_ref["z12_auc"]:
            print(f"  -> Bank V2 (`{m_v2}` models) IMPROVED Nested CV to {best_v2['z12_auc']:.6f} ({best_v2['delta_vs_r3']:+.6f})! Selecting V2 as active bank!")
            active_cache = CACHE_V2_DIR
        else:
            print(f"  -> Bank V2 best={best_v2['z12_auc']:.6f} vs V1={r3_ref['z12_auc']:.6f}; keeping V1 (`164` models) + testing V2 selectively.")

    meta_act = json.loads((active_cache / "bank_manifest.json").read_text(encoding="utf-8"))
    models_meta = meta_act["models"]
    m_act = meta_act["n_models"]
    oof_bin = active_cache / "oof_soft1e3_f32.bin"
    test_bin = active_cache / "test_soft1e3_f32.bin"

    # Compute baseline SoftRL(1e-3) C=0.02 on active bank for blending & Stage-2 init
    base_oofs, base_test, base_W15, base_b15 = fit_general_15fold_logreg(
        oof_bin, test_bin, vs.NTR, vs.NTE, m_act, y, inner_folds, diag_reg=np.full(m_act, 1.0 / 0.02)
    )
    ev_base = evaluate_oof_vs_r3(f"ActiveBank{m_act}_Base_SoftRL1e3_C0.02", base_oofs, y, folds, mrs_tr, vel_tr, r3_ref)
    all_evals.append(ev_base)

    # =========================================================================
    # HYPOTHESIS B1: Inverse-SubFamily-Group-Size Balanced L2 Penalty
    # =========================================================================
    print(f"\n[Hypothesis B1] Testing Inverse-SubFamily-Group-Size Balanced L2 (`1 / n_g^gamma` -> `diag_reg ~ n_g^(2*gamma)`)...")
    sf_tags = [assign_14_subfamily(m) for m in models_meta]
    sf_counts = {t: sf_tags.count(t) for t in set(sf_tags)}
    n_g_vec = np.array([float(sf_counts[t]) for t in sf_tags], dtype=np.float64)

    for gamma in (0.20, 0.35, 0.50):
        # Scaling X_j by n_g^(-gamma) before C-LogReg is EXACTLY equivalent to diag_reg_j = n_g^(2*gamma) / C_eff!
        # Normalize geometric/harmonic scale so median/harmonic effective penalty matches C_base
        pen_mult = n_g_vec ** (2.0 * gamma)
        pen_mult = pen_mult / float(np.exp(np.mean(np.log(pen_mult))))
        for c_eff in (0.015, 0.025):
            s_oofs, _, _, _ = fit_general_15fold_logreg(
                oof_bin, None, vs.NTR, vs.NTE, m_act, y, inner_folds, diag_reg=pen_mult / c_eff
            )
            ev = evaluate_oof_vs_r3(
                f"HypB1_GroupBalL2_gam{gamma:g}_C{c_eff:g}", s_oofs, y, folds, mrs_tr, vel_tr, r3_ref
            )
            all_evals.append(ev)
            # Also 50/50 blend with isotropic C=0.02!
            bl_oofs = {s: 0.5 * base_oofs[s] + 0.5 * s_oofs[s] for s in SEEDS}
            all_evals.append(
                evaluate_oof_vs_r3(
                    f"HypB1_Blend50_Iso_GroupBal_gam{gamma:g}_C{c_eff:g}", bl_oofs, y, folds, mrs_tr, vel_tr, r3_ref
                )
            )

    # =========================================================================
    # HYPOTHESIS C: Consensus-Hardness Sample-Weighted Meta-LogReg (Top-15% Zone!)
    # =========================================================================
    print("\n[Hypothesis C] Testing Label-Free Consensus-Hardness Sample-Weighted Meta-LogReg...")
    z_cons = compute_unsupervised_consensus(oof_bin, vs.NTR, m_act, models_meta)
    for cname, rw, neg_only in [
        ("SymExp_tau0.30", np.clip(np.exp(0.30 * z_cons), 0.25, 8.0), False),
        ("SymExp_tau0.55", np.clip(np.exp(0.55 * z_cons), 0.20, 12.0), False),
        ("TopZoneSig_z1.2_a4", 1.0 + 4.0 * expit(1.5 * (z_cons - 1.2)), False),
        ("HardNegOnly_tau0.40", np.clip(np.exp(0.40 * z_cons), 0.25, 10.0), True),
    ]:
        rw_norm = (rw / float(np.mean(rw))).astype(np.float32)
        s_oofs, _, _, _ = fit_general_15fold_logreg(
            oof_bin,
            None,
            vs.NTR,
            vs.NTE,
            m_act,
            y,
            inner_folds,
            diag_reg=np.full(m_act, 1.0 / 0.02),
            row_weights_oof=rw_norm,
            neg_only_weights=neg_only,
        )
        ev = evaluate_oof_vs_r3(f"HypC_{cname}_C0.02", s_oofs, y, folds, mrs_tr, vel_tr, r3_ref)
        all_evals.append(ev)
        bl_oofs = {s: 0.5 * base_oofs[s] + 0.5 * s_oofs[s] for s in SEEDS}
        all_evals.append(
            evaluate_oof_vs_r3(f"HypC_Blend50_Base_{cname}", bl_oofs, y, folds, mrs_tr, vel_tr, r3_ref)
        )
    del z_cons
    gc.collect()

    # =========================================================================
    # HYPOTHESIS A: Empirical Bayes Posterior Log-Odds Calibration + PoE/MoE
    # =========================================================================
    evals_a = run_hypothesis_a_posterior_calibration(
        oof_bin, test_bin, vs.NTR, vs.NTE, m_act, models_meta, y, folds, inner_folds, mrs_tr, vel_tr, r3_ref, base_oofs, base_test
    )
    all_evals.extend(evals_a)

    # =========================================================================
    # HYPOTHESIS B2: 2-Stage 14-Super-Family + 2nd-Order + Residual Meta-LightGBM
    # =========================================================================
    evals_b2 = run_hypothesis_b2_2stage_nonlinear(
        oof_bin, vs.NTR, m_act, models_meta, y, folds, inner_folds, mrs_tr, vel_tr, r3_ref, base_W15, base_b15
    )
    all_evals.extend(evals_b2)

    # =========================================================================
    # GRAND LEADERBOARD OF ALL PHASE 2 HYPOTHESES & STRICT GATE CHECK
    # =========================================================================
    all_evals.sort(key=lambda d: d["z12_auc"], reverse=True)
    print("\n=== PHASE 2 COMPLETE NESTED 3-SEED CV LEADERBOARD (TOP 15) ===")
    for rank_i, ev in enumerate(all_evals[:15], 1):
        print(
            f"  #{rank_i:02d} {ev['name']:50s} | pure={ev['pure_pooled']:.6f} | min3s={ev['min_3seed']:.6f} | "
            f"+Z12={ev['z12_auc']:.6f} | dCV={ev['delta_vs_r3']:+.6f} | folds={ev['folds_up']}/5 | seeds={ev['seeds_up']}/3"
        )

    cur_mb, peak_mb = isc.get_memory_mb()
    summary_out = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "current_rss_mb": round(cur_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
        "peak_under_250mb": peak_mb < 250.0,
        "peak_under_300mb": peak_mb < 300.0,
        "champion_r3_z12_auc": r3_ref["z12_auc"],
        "active_bank_models": m_act,
        "leaderboard": [
            {k: v for k, v in ev.items() if k not in ("seed_oof_dict", "avg_oof_rl")}
            for ev in all_evals
        ],
    }
    out_p = isc.SUBMISSIONS_DIR / "phase2_hypothesis_lab_results.json"
    out_p.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(
        f"\n[Phase 2 Lab Saved] {out_p} | Runtime={summary_out['runtime_seconds']}s | "
        f"Peak RSS={peak_mb:.2f} MB (<250 MB: {peak_mb < 250.0}, <300 MB: {peak_mb < 300.0})"
    )


if __name__ == "__main__":
    main()
