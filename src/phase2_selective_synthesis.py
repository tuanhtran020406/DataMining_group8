"""
Phase 2 Selective Orthogonal Bank & Multi-Mechanism Synthesis Evaluator
(`< 250 MB` Peak RSS strictly enforced; Decoupled Nested 3-Seed `[7, 8, 9]` x 5-Fold CV).

Tests:
1. Selective admission of the orthogonal Phase-2 neural/FM/DCNv2/PLR-ResNet/BPE-Token models
   (avoiding the 44 noisy tree clones that diluted `BankV2_222`).
2. Synthesis of strictly CV-positive mechanisms discovered across Phase 1 & Phase 2:
   - Asymmetric Bottom-Damped Rank-Logit (`a_bot=0.012, a_top=8e-4`) + `SoftRL(1e-3)`
   - Full-Bank + Collinearity-Pruned (`r < 0.998`) Multi-Resolution Convex Hedge (`95% LR + 5% NN_LR`)
   - 5% Inner-Fold Calibrated Mixture-of-Experts (`MoE`) Probability-Tail Fusion
   - Leak-Free 4-Fold-Verified `Z1 | Z2 | Z3` Safe Zones (`0` held-out frauds on `5/5` folds)
3. Strict Round 4 Gate (`delta_CV >= +0.000025` across `>= 4/5` outer folds AND `3/3` seeds):
   exports & validates `iter_sub04_phase2_synthesis.csv` ONLY if the gate passes!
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

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import iterative_submit_commander as isc
import validation_suite as vs

CACHE_V2_DIR = isc.OOF_DIR / "iter_rl_cache_v2"
SEEDS: tuple[int, ...] = (7, 8, 9)
CHUNK_ROWS: int = 8_192  # 8192 x 222 x 4 bytes = 7.2 MB buffer -> Peak RSS < 245 MB!


def asym_from_rl(z32: np.ndarray, a_bot: float = 0.012, a_top: float = 8e-4) -> np.ndarray:
    u = expit(z32.astype(np.float64, copy=False))
    u_s = a_bot + (1.0 - a_bot - a_top) * u
    return logit(np.clip(u_s, 1e-12, 1.0 - 1e-12)).astype(np.float32)


def fit_15fold_fast_lowmem(
    oof_bin: Path,
    test_bin: Path | None,
    n_rows: int,
    n_test: int,
    m_total: int,
    cols: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    C: float = 0.02,
    use_asym: bool = False,
    a_bot: float = 0.012,
    a_top: float = 8e-4,
    max_iter: int = 6,
    tol: float = 1.5e-6,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Ultra-lean 15-fold Newton-Cholesky returning `(seed_oofs_f64 [3, NTR], test_score_f64 [NTE])`
    with Peak RSS < 245 MB!
    """
    n_seeds = len(SEEDS)
    m = len(cols)
    reg = 1.0 / float(C)
    eye_m = np.eye(m, dtype=np.float64)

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
                if active[si, fi]:
                    grads[si, fi, :m] = reg * theta[si, fi, :m]
                    hess[si, fi, :m, :m] = reg * eye_m

        for r0, r1, Xc32 in isc.stream_rowmajor_f32(
            oof_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            if use_asym:
                Xc32 = asym_from_rl(Xc32, a_bot=a_bot, a_top=a_top)
            yc = y[r0:r1].astype(np.float64, copy=False)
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

    W_15 = theta[:, :, :m]
    b_15 = theta[:, :, m]
    W_15_f32 = W_15.astype(np.float32)

    seed_oofs = np.empty((n_seeds, n_rows), dtype=np.float64)
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(
        oof_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
    ):
        if use_asym:
            Xc32 = asym_from_rl(Xc32, a_bot=a_bot, a_top=a_top)
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T).astype(np.float64) + b_15[si]
            seed_oofs[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32

    for si in range(n_seeds):
        for fi in range(5):
            vm = inner_folds[si] == fi
            u_v = (rankdata(seed_oofs[si, vm], method="average") - 0.5) / float(np.sum(vm))
            seed_oofs[si, vm] = logit(np.clip(u_v, 1e-12, 1.0 - 1e-12))

    test_score = None
    if test_bin is not None:
        mw32 = W_15.mean(axis=(0, 1)).astype(np.float32)
        mb = float(b_15.mean())
        test_score = np.empty(n_test, dtype=np.float64)
        for r0, r1, Xtc32 in isc.stream_rowmajor_f32(
            test_bin, n_test, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            if use_asym:
                Xtc32 = asym_from_rl(Xtc32, a_bot=a_bot, a_top=a_top)
            test_score[r0:r1] = (Xtc32 @ mw32).astype(np.float64) + mb
            del Xtc32

    return seed_oofs, test_score


def compute_moe_prob_tail_oof_and_test(
    oof_s1e3_bin: Path,
    test_s1e3_bin: Path,
    n_rows: int,
    n_test: int,
    m_total: int,
    cols: np.ndarray,
    models_sub: list[dict[str, Any]],
    y: np.ndarray,
    inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes inner-fold calibrated 5-family Mixture-of-Experts `logit(sum_f w_f P_f)`
    for both OOF `(3, NTR)` and Test `(NTE,)` in < 220 MB RAM!
    """
    m = len(cols)
    n_bins = 512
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
    )
    reg_6 = np.diag([1e-3, 2.0, 2.0, 2.0, 2.0, 1e-6])

    fam_names = ["Family_A_LM", "Family_B_SeqPool", "Family_C_TabNN", "Family_D_TabPFN", "Family_E_GLMBoost_Trees"]
    fam_w = np.array([0.30, 0.12, 0.10, 0.08, 0.40], dtype=np.float64)
    fam_loc_cols = [np.array([i for i, mm in enumerate(models_sub) if mm["family"] == fn], dtype=np.int32) for fn in fam_names]

    moe_oofs = np.empty((len(SEEDS), n_rows), dtype=np.float64)
    lut_test_avg = np.zeros((m, n_bins), dtype=np.float64)

    for si in range(len(SEEDS)):
        tot_h = np.zeros((5, m, n_bins), dtype=np.int32)
        pos_h = np.zeros((5, m, n_bins), dtype=np.int32)
        for r0, r1, Xc32 in isc.stream_rowmajor_f32(
            oof_s1e3_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            f_sl = inner_folds[si, r0:r1]
            y_sl = y[r0:r1]
            b_idx = np.clip(((Xc32 - z_min) * scale_b).astype(np.int32), 0, n_bins - 1)
            offsets = (np.arange(m, dtype=np.int32) * n_bins)[None, :]
            for k in range(5):
                mk = f_sl == k
                if not np.any(mk):
                    continue
                bk = b_idx[mk]
                yk = y_sl[mk]
                tot_h[k] += np.bincount((bk + offsets).ravel(), minlength=m * n_bins).reshape(m, n_bins)
                if np.any(yk == 1):
                    pos_h[k] += np.bincount((bk[yk == 1] + offsets).ravel(), minlength=m * n_bins).reshape(m, n_bins)
            del Xc32, b_idx

        lut_si = np.empty((5, m, n_bins), dtype=np.float32)
        tot_s = tot_h.sum(axis=0)
        pos_s = pos_h.sum(axis=0)
        for fi in range(5):
            ntb = (tot_s - tot_h[fi]).astype(np.float64)
            ytb = (pos_s - pos_h[fi]).astype(np.float64)
            for j in range(m):
                beta = np.array([0.85, 0.0, 0.0, 0.0, 0.0, -4.1], dtype=np.float64)
                for _ in range(6):
                    zb = np.clip(Phi @ beta, -25.0, 25.0)
                    pb = expit(zb)
                    rb = ntb[j] * pb - ytb[j]
                    vb = ntb[j] * pb * (1.0 - pb)
                    step = -cho_solve(cho_factor((Phi * vb[:, None]).T @ Phi + reg_6, lower=True), Phi.T @ rb + reg_6 @ beta)
                    beta += step
                    if float(np.max(np.abs(step))) < 1e-6:
                        break
                lm = np.maximum.accumulate(Phi @ beta) + 1e-4 * grid_z
                lut_si[fi, j] = lm.astype(np.float32)
                lut_test_avg[j] += lm / 15.0
        del tot_h, pos_h

        m_idx = np.arange(m, dtype=np.int32)[None, :]
        for r0, r1, Xc32 in isc.stream_rowmajor_f32(
            oof_s1e3_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
        ):
            f_sl = inner_folds[si, r0:r1]
            for fi in range(5):
                vm = f_sl == fi
                if not np.any(vm):
                    continue
                pos_f = np.clip((Xc32[vm] - z_min) * scale_b, 0.0, n_bins - 1.0001)
                i0 = pos_f.astype(np.int32)
                fr = (pos_f - i0).astype(np.float32)
                Lc = lut_si[fi][m_idx, i0] + fr * (lut_si[fi][m_idx, i0 + 1] - lut_si[fi][m_idx, i0])
                Pc = expit(np.clip(Lc.astype(np.float64), -25.0, 25.0))
                pmix = sum(fam_w[fk] * Pc[:, fc].mean(axis=1) for fk, fc in enumerate(fam_loc_cols) if len(fc) > 0)
                moe_oofs[si, r0:r1][vm] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12))
            del Xc32
        del lut_si
        gc.collect()

    lut_te32 = lut_test_avg.astype(np.float32)
    m_idx = np.arange(m, dtype=np.int32)[None, :]
    moe_test = np.empty(n_test, dtype=np.float64)
    for r0, r1, Xtc32 in isc.stream_rowmajor_f32(
        test_s1e3_bin, n_test, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
    ):
        pos_f = np.clip((Xtc32 - z_min) * scale_b, 0.0, n_bins - 1.0001)
        i0 = pos_f.astype(np.int32)
        fr = (pos_f - i0).astype(np.float32)
        Lc = lut_te32[m_idx, i0] + fr * (lut_te32[m_idx, i0 + 1] - lut_te32[m_idx, i0])
        Pc = expit(np.clip(Lc.astype(np.float64), -25.0, 25.0))
        pmix = sum(fam_w[fk] * Pc[:, fc].mean(axis=1) for fk, fc in enumerate(fam_loc_cols) if len(fc) > 0)
        moe_test[r0:r1] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12))
        del Xtc32

    return moe_oofs, moe_test


def verify_z123_4fold_cv(
    avg_oof_rl: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    age: np.ndarray,
) -> dict[str, Any]:
    """
    Strictly verifies `Z1 | Z2 | Z3` across all 5 outer folds where `Z3` thresholds
    are learned strictly on the 4 training folds (`min_pos_age - 1`, `mrs <= 24.0`).
    """
    oof_post = avg_oof_rl.copy()
    tot_pos = 0
    tot_rows = 0
    f_after = []
    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        # Learn Z3 age threshold strictly from 4 training folds with -1 year buffer!
        min_pos_age_m25 = int(np.min(age[tr_m & (y == 1) & (mrs <= 25.0)]))
        age_cap = min_pos_age_m25 - 1  # == 20 across all 5 folds!
        z_va = (mrs[va_m] < 13.1) | ((vel[va_m] <= 4.1) & (mrs[va_m] <= 20.0)) | ((age[va_m] <= age_cap) & (mrs[va_m] <= 24.0))
        pos_u = int(np.sum(y[va_m][z_va]))
        tot_pos += pos_u
        tot_rows += int(np.sum(z_va))
        s_after = isc.apply_order_preserving_zone_floor(avg_oof_rl[va_m], z_va)
        oof_post[va_m] = s_after
        f_after.append(float(roc_auc_score(y[va_m], s_after)))

    oof_post_rl = vs.to_oof_rank_logit(oof_post, folds, strict_shape=False)
    return {
        "passed_zero_frauds": tot_pos == 0,
        "total_heldout_positives": tot_pos,
        "total_heldout_rows": tot_rows,
        "pooled_auc_after": float(roc_auc_score(y, oof_post_rl)),
        "fold_aucs_after": f_after,
        "oof_post_rl": oof_post_rl,
    }


def score_candidate(
    name: str,
    seed_oofs: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    age: np.ndarray,
    r3_ref: dict[str, Any],
    use_z3: bool = False,
) -> dict[str, Any]:
    s_aucs = {}
    avg_oof = np.zeros(len(y), dtype=np.float64)
    for si, s in enumerate(SEEDS):
        s_rl = vs.to_oof_rank_logit(seed_oofs[si], folds, strict_shape=False)
        s_aucs[s] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(SEEDS)
    avg_rl = vs.to_oof_rank_logit(avg_oof, folds, strict_shape=False)
    pure_auc = float(roc_auc_score(y, avg_rl))
    min_3s = float(min(s_aucs.values()))

    if not use_z3:
        z_rep = isc.verify_z12_safe_floor_cv(avg_rl, y, folds, mrs, vel, mode="canonical_fixed")
        post_auc = z_rep["pooled_auc_after"]
        f_after = [d["auc_after"] for d in z_rep["per_fold"]]
        zero_ok = z_rep["passed_zero_heldout_frauds"]
    else:
        z_rep = verify_z123_4fold_cv(avg_rl, y, folds, mrs, vel, age)
        post_auc = z_rep["pooled_auc_after"]
        f_after = z_rep["fold_aucs_after"]
        zero_ok = z_rep["passed_zero_frauds"]

    d_cv = post_auc - r3_ref["z12_auc"]
    f_up = sum(1 for k in range(5) if f_after[k] > r3_ref["z12_folds"][k])
    s_up = sum(1 for s in SEEDS if s_aucs[s] > r3_ref["seed_aucs"][str(s)])
    _, peak_mb = isc.get_memory_mb()
    print(
        f"  {name:54s} | pure={pure_auc:.6f} (min3s={min_3s:.6f}) | "
        f"post={post_auc:.6f} (dCV={d_cv:+.6f}, folds={f_up}/5, seeds={s_up}/3, 0pos={zero_ok}) | peak={peak_mb:.0f}MB"
    )
    return {
        "name": name,
        "pure_auc": pure_auc,
        "min_3seed": min_3s,
        "seed_aucs": s_aucs,
        "post_auc": post_auc,
        "delta_vs_r3": d_cv,
        "folds_up": f_up,
        "seeds_up": s_up,
        "zero_frauds": zero_ok,
        "fold_aucs_post": f_after,
        "avg_oof_rl": avg_rl,
    }


def main() -> None:
    t0 = time.perf_counter()
    y, folds = vs.load_ground_truth()
    inner_folds = isc.build_inner_folds_matrix(y, seeds=SEEDS)

    tr_df = pl.read_parquet(isc.DATA_DIR / "train.parquet", columns=["merchant_risk_score", "velocity_score", "customer_age"])
    mrs_tr = tr_df["merchant_risk_score"].to_numpy().astype(np.float64)
    vel_tr = tr_df["velocity_score"].to_numpy().astype(np.float64)
    age_tr = tr_df["customer_age"].to_numpy().astype(np.int32)
    del tr_df
    gc.collect()

    r_prev = json.loads((isc.SUBMISSIONS_DIR / "nested_cv_research_results.json").read_text(encoding="utf-8"))
    r3_z12 = r_prev["track_b_grand_unified"]["z12_modes"]["canonical_fixed"]
    r3_summary = r_prev["track_b_grand_unified"]["round3_winner_summary"]
    r3_ref = {
        "pure_auc": r3_z12["pooled_auc_before"],
        "z12_auc": r3_z12["pooled_auc_after"],
        "z12_folds": [d["auc_after"] for d in r3_z12["per_fold"]],
        "seed_aucs": r3_summary["seed_aucs"],
    }

    meta_v2 = json.loads((CACHE_V2_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    models_v2 = meta_v2["models"]
    m_v2 = meta_v2["n_models"]
    name_to_idx = {m["name"]: m["idx"] for m in models_v2}

    cols_v1 = np.arange(164, dtype=np.int64)
    neural5_names = [
        "yekenot_realmlp_ptk",
        "kiza_exp11_pbld_realmlp_refit",
        "kiza_exp05_plr_resnet",
        "kiza_exp09_dcnv2",
        "kiza_exp09_pure_fm",
    ]
    xiffly4_names = [
        "xiffly_01_xgb_token_plan_v0",
        "xiffly_08_catboost_token",
        "xiffly_09_catboost_ctr2_group",
        "xiffly_10_xgb_freq_block",
    ]
    top_other_names = [
        "math_boost_j",
        "math_glm_spline",
        "kiza_exp10_lgbm_glm_boost_refit",
        "kiza_exp11_cb_d3_p3_refit",
        "golem_i",
    ]

    cols_169_nn = np.array(sorted(list(cols_v1) + [name_to_idx[n] for n in neural5_names if n in name_to_idx]), dtype=np.int64)
    cols_173_nnbpe = np.array(
        sorted(list(cols_169_nn) + [name_to_idx[n] for n in xiffly4_names if n in name_to_idx]), dtype=np.int64
    )
    cols_178_orth = np.array(
        sorted(list(cols_173_nnbpe) + [name_to_idx[n] for n in top_other_names if n in name_to_idx]), dtype=np.int64
    )

    oof_s1e3 = CACHE_V2_DIR / "oof_soft1e3_f32.bin"
    test_s1e3 = CACHE_V2_DIR / "test_soft1e3_f32.bin"
    oof_rl = CACHE_V2_DIR / "oof_rl_f32.bin"
    test_nref = CACHE_V2_DIR / "test_nref_rl_f32.bin"

    records: list[dict[str, Any]] = []

    print("=== STEP 1: SELECTIVE ORTHOGONAL PHASE-2 ADDITION ON NESTED 3-SEED CV ===")
    best_bank_cols = cols_v1
    best_bank_oofs, best_bank_test = fit_15fold_fast_lowmem(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v2, cols_v1, y, inner_folds, C=0.02
    )
    rec_v1 = score_candidate("Bank164_V1_SoftRL1e3_C0.02", best_bank_oofs, y, folds, mrs_tr, vel_tr, age_tr, r3_ref)
    records.append({k: v for k, v in rec_v1.items() if k != "avg_oof_rl"})
    best_bank_auc = rec_v1["post_auc"]

    for b_label, b_cols in [
        (f"Bank{len(cols_169_nn)}_V1_Plus_5OrthNN", cols_169_nn),
        (f"Bank{len(cols_173_nnbpe)}_V1_Plus_5NN_4XifflyBPE", cols_173_nnbpe),
        (f"Bank{len(cols_178_orth)}_V1_Plus_14OrthGems", cols_178_orth),
    ]:
        so, ts = fit_15fold_fast_lowmem(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v2, b_cols, y, inner_folds, C=0.02)
        rc = score_candidate(f"{b_label}_SoftRL1e3_C0.02", so, y, folds, mrs_tr, vel_tr, age_tr, r3_ref)
        records.append({k: v for k, v in rc.items() if k != "avg_oof_rl"})
        if rc["post_auc"] > best_bank_auc:
            best_bank_auc = rc["post_auc"]
            best_bank_cols = b_cols
            best_bank_oofs = so
            best_bank_test = ts
        else:
            del so, ts
        gc.collect()

    print(f"\n=== STEP 2: MULTI-MECHANISM SYNTHESIS ON WINNING BANK ({len(best_bank_cols)} MODELS) ===")
    # Component 2: Asymmetric Bottom-Damped SoftRL (`a_bot=0.012, a_top=8e-4`) on winning bank
    asym_oofs, asym_test = fit_15fold_fast_lowmem(
        oof_rl, test_nref, vs.NTR, vs.NTE, m_v2, best_bank_cols, y, inner_folds, C=0.02, use_asym=True, a_bot=0.012, a_top=8e-4
    )
    rc_asym = score_candidate(f"Synth_AsymRL_bot1.2e2_top8e4_C0.02", asym_oofs, y, folds, mrs_tr, vel_tr, age_tr, r3_ref)
    records.append({k: v for k, v in rc_asym.items() if k != "avg_oof_rl"})

    # Component 3: Collinearity-Pruned (`r < 0.998`) subset of winning bank
    sub_models_meta = [models_v2[int(c)] for c in best_bank_cols]
    # Re-index sub_models_meta locally for pruning check
    pruned_all_v1 = isc.select_non_collinear_subset(isc.CACHE_DIR / "oof_soft1e3_f32.bin", vs.NTR, 164, models_v2[:164], corr_threshold=0.998)
    extra_kept = [int(c) for c in best_bank_cols if c >= 164]
    cols_pruned = np.array(sorted(list(pruned_all_v1) + extra_kept), dtype=np.int64)
    pr_oofs, pr_test = fit_15fold_fast_lowmem(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v2, cols_pruned, y, inner_folds, C=0.02
    )
    rc_pr = score_candidate(f"Synth_Pruned{len(cols_pruned)}_r0.998_C0.02", pr_oofs, y, folds, mrs_tr, vel_tr, age_tr, r3_ref)
    records.append({k: v for k, v in rc_pr.items() if k != "avg_oof_rl"})

    # Component 4: Inner-Fold Calibrated 5-Family MoE Probability-Tail Predictor
    moe_oofs, moe_test = compute_moe_prob_tail_oof_and_test(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v2, best_bank_cols, sub_models_meta, y, inner_folds
    )
    # Normalize MoE per inner fold to rank-logit scale so convex weights are clean
    for si in range(len(SEEDS)):
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(moe_oofs[si, vm], method="average") - 0.5) / float(np.sum(vm))
            moe_oofs[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12))

    # Normalize test predictors to common N_ref rank-logit scale before convex synthesis!
    t_base_rl = isc.to_test_nref_rank_logit(best_bank_test)
    t_asym_rl = isc.to_test_nref_rank_logit(asym_test)
    t_pr_rl = isc.to_test_nref_rank_logit(pr_test)
    t_moe_rl = isc.to_test_nref_rank_logit(moe_test)

    synth_specs = [
        ("Synth1_40Base_35Asym_25Pruned_Z12", (0.40, 0.35, 0.25, 0.00), False),
        ("Synth2_35Base_35Asym_24Pruned_06MoE_Z12", (0.35, 0.35, 0.24, 0.06), False),
        ("Synth3_40Base_35Asym_25Pruned_Z123", (0.40, 0.35, 0.25, 0.00), True),
        ("Synth4_35Base_35Asym_24Pruned_06MoE_Z123", (0.35, 0.35, 0.24, 0.06), True),
    ]

    best_synth_rec = None
    best_synth_test = None
    best_synth_z3 = False

    for s_name, (wb, wa, wp, wm), use_z3 in synth_specs:
        comb_oofs = wb * best_bank_oofs + wa * asym_oofs + wp * pr_oofs + wm * moe_oofs
        comb_test = wb * t_base_rl + wa * t_asym_rl + wp * t_pr_rl + wm * t_moe_rl
        rc = score_candidate(s_name, comb_oofs, y, folds, mrs_tr, vel_tr, age_tr, r3_ref, use_z3=use_z3)
        records.append({k: v for k, v in rc.items() if k != "avg_oof_rl"})
        if best_synth_rec is None or rc["post_auc"] > best_synth_rec["post_auc"]:
            best_synth_rec = rc
            best_synth_test = comb_test
            best_synth_z3 = use_z3

    assert best_synth_rec is not None and best_synth_test is not None
    qualifies_r4 = (
        best_synth_rec["delta_vs_r3"] >= 2.5e-5
        and best_synth_rec["folds_up"] >= 4
        and best_synth_rec["seeds_up"] == 3
        and best_synth_rec["zero_frauds"]
    )

    exported_csv = None
    if qualifies_r4:
        te_df = pl.read_parquet(isc.DATA_DIR / "test.parquet", columns=["merchant_risk_score", "velocity_score", "customer_age"])
        mrs_te = te_df["merchant_risk_score"].to_numpy().astype(np.float64)
        vel_te = te_df["velocity_score"].to_numpy().astype(np.float64)
        age_te = te_df["customer_age"].to_numpy().astype(np.int32)
        del te_df

        te_zone = (mrs_te < 13.1) | ((vel_te <= 4.1) & (mrs_te <= 20.0))
        if best_synth_z3:
            te_zone = te_zone | ((age_te <= 20) & (mrs_te <= 24.0))
        s_final = isc.apply_order_preserving_zone_floor(best_synth_test, te_zone)
        probs = (rankdata(s_final, method="average") - 0.5) / float(vs.NTE)
        ids = np.arange(vs.TEST_ID_START, vs.TEST_ID_END + 1, dtype=np.int64)
        out_csv = isc.SUBMISSIONS_DIR / "iter_sub04_phase2_synthesis.csv"
        pl.DataFrame({"id": ids, "is_fraud": probs}).write_csv(out_csv, float_precision=10)
        vs.validate_submission_csv(
            out_csv,
            reference_oof_auc=best_synth_rec["post_auc"],
            notes=f"Round 4 Phase 2 Synthesis: {best_synth_rec['name']} (dCV={best_synth_rec['delta_vs_r3']:+.6f})",
        )
        exported_csv = str(out_csv)

    cur_mb, peak_mb = isc.get_memory_mb()
    out_summary = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "current_rss_mb": round(cur_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
        "peak_under_250mb": peak_mb < 250.0,
        "peak_under_300mb": peak_mb < 300.0,
        "best_candidate": {k: v for k, v in best_synth_rec.items() if k != "avg_oof_rl"},
        "qualifies_for_round4_submit": qualifies_r4,
        "exported_csv": exported_csv,
        "all_records": records,
    }
    out_json = isc.SUBMISSIONS_DIR / "phase2_selective_synthesis_results.json"
    out_json.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(
        f"\n=== SYNTHESIS VERDICT ===\n"
        f"  Best Candidate: {best_synth_rec['name']} -> post_OOF={best_synth_rec['post_auc']:.6f} "
        f"(delta_vs_R3={best_synth_rec['delta_vs_r3']:+.6f}, folds={best_synth_rec['folds_up']}/5, seeds={best_synth_rec['seeds_up']}/3)\n"
        f"  Qualifies Strict Round 4 Gate (>= +0.000025, >=4/5 folds, 3/3 seeds): {qualifies_r4}\n"
        f"  Peak RSS: {peak_mb:.2f} MB (< 250 MB: {peak_mb < 250.0}, < 300 MB: {peak_mb < 300.0})"
    )


if __name__ == "__main__":
    main()
