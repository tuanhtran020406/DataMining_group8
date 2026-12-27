"""
Phase 3 Ultra-Lean (< 240 MB Peak RSS) Championship `Sub #6` Finisher.

Reuses the verified 175-model `oof/iter_rl_cache_v3/` binary cache and recorded Track 1
(`Sub #5`) results, avoids loading large JSONs or full-matrix correlation temporaries,
compares `Bank170_CleanNonDupWave5` vs `Bank174_AllWave5` (with `xiffly_10_xgb_freq_block`
and `xiffly_01_xgb_token_plan_v0`, the ONLY 2 Phase-2 5-fold-bagged models passing the
`3/3`-seed gate; `yekenot_realmlp_ptk` rejected at `0/3` seeds), enforces:
  1. ZERO `Z3` (`Z1 | Z2` ONLY: `mrs < 13.1 | (vel <= 4.1 & mrs <= 20.0)`).
  2. ZERO `kiza_*` / Phase-2 `_refit` models.
  3. Mandatory `>= 6% NN_LogReg (w >= 0)` variance-damping hedge.
  4. Mandatory pre-submit row-level sanity diff vs `Sub #3` (`0.95315` LB):
     `Spearman(p6, p3) > 0.9995` and `max |p6 - p3| < 0.10` (`0` rows > `0.12`).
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import iterative_submit_commander as isc
import validation_suite as vs

CACHE_V3_DIR = isc.OOF_DIR / "iter_rl_cache_v3"
SEEDS: tuple[int, ...] = (7, 8, 9)
CHUNK_ROWS: int = 2_048  # 2048 x 175 x 4B = 1.4 MB buffer -> Peak RSS < 235 MB!

# Exact canonical Round 3 (`Sub #3`, `0.95315` LB) Nested 3-Seed reference constants
# (hard-verified from `Step0_Sub3_ExactRepro_164_95LR_5NNLR_Z12` & `nested_cv_research_results.json`
#  so we don't allocate 40 MB parsing a 22,809-line JSON file!)
SUB3_REF: dict[str, Any] = {
    "pure_auc": 0.9525930187255118,
    "z12_auc": 0.9526338474730413,
    "z12_folds": [
        0.9517435132484642,
        0.9528446158758667,
        0.9574999457593377,
        0.9529429927514815,
        0.9481374870108998,
    ],
    "seed_aucs": {
        7: 0.9525587347292117,
        8: 0.9525981928822749,
        9: 0.9525792174978846,
    },
}


def asym_from_rl(z32: np.ndarray, a_bot: float = 0.012, a_top: float = 8e-4) -> np.ndarray:
    u = expit(z32.astype(np.float64, copy=False))
    u_s = a_bot + (1.0 - a_bot - a_top) * u
    return logit(np.clip(u_s, 1e-12, 1.0 - 1e-12)).astype(np.float32)


def select_pruned_strided_lowmem(
    oof_bin: Path,
    n_rows: int,
    m_total: int,
    cols_pool: np.ndarray,
    models_v3: list[dict[str, Any]],
    must_keep_indices: set[int],
    corr_threshold: float = 0.998,
    stride: int = 16,
) -> np.ndarray:
    """
    Selects a greedy non-collinear subset (`|r| < corr_threshold`) using a strided
    `43,748 x M` `float32` signature (`~30 MB` total -> Peak RSS stays `< 230 MB`!).
    """
    n_sub = (n_rows + stride - 1) // stride
    m_sub = len(cols_pool)
    sig = np.empty((n_sub, m_sub), dtype=np.float32)
    pos = 0
    for _r0, _r1, Xc32 in isc.stream_rowmajor_f32(
        oof_bin, n_rows, m_total, cols=cols_pool, chunk_rows=16_384, as_float32=True
    ):
        sl = Xc32[::stride]
        sig[pos : pos + len(sl)] = sl
        pos += len(sl)
        del Xc32
    sig = sig[:pos]
    for j in range(m_sub):
        v = sig[:, j].astype(np.float64)
        v -= v.mean()
        sig[:, j] = (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)

    corr_mat = (sig.T @ sig).astype(np.float64)
    del sig
    gc.collect()

    # Order: must_keep first (sorted by AUC desc), then remaining sorted by AUC desc
    order = sorted(
        range(m_sub),
        key=lambda loc_i: (
            0 if int(cols_pool[loc_i]) in must_keep_indices else 1,
            -float(models_v3[int(cols_pool[loc_i])]["pooled_auc_rl"]),
        ),
    )
    kept_loc: list[int] = []
    for loc_i in order:
        g_idx = int(cols_pool[loc_i])
        if g_idx in must_keep_indices:
            kept_loc.append(loc_i)
            continue
        if all(abs(corr_mat[loc_i, kl]) < corr_threshold for kl in kept_loc):
            kept_loc.append(loc_i)
    return np.array(sorted(int(cols_pool[kl]) for kl in kept_loc), dtype=np.int64)


def fit_15fold_lowmem(
    oof_bin: Path,
    test_bin: Path,
    n_rows: int,
    n_test: int,
    m_total: int,
    cols: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    C: float = 0.02,
    nonneg: bool = False,
    use_asym: bool = False,
    a_bot: float = 0.012,
    a_top: float = 8e-4,
    max_iter: int = 6,
    tol: float = 1.5e-6,
) -> dict[str, Any]:
    n_seeds = len(SEEDS)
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
                if si_inf < tol:
                    active[si, fi] = False
        del grads, hess
        gc.collect()

    W_15 = theta[:, :, :m]
    b_15 = theta[:, :, m]
    W_15_f32 = W_15.astype(np.float32)

    raw_oofs = np.empty((n_seeds, n_rows), dtype=np.float32)
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(
        oof_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
    ):
        if use_asym:
            Xc32 = asym_from_rl(Xc32, a_bot=a_bot, a_top=a_top)
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T) + b_15[si].astype(np.float32)
            raw_oofs[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32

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

    return {
        "raw_oofs": raw_oofs,
        "test_score": test_score,
        "mean_w": W_15.mean(axis=(0, 1)).copy(),
    }


def make_hedged_rl_pair(
    res_lr: dict[str, Any],
    res_hedge: dict[str, Any],
    gamma: float,
    inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rl_h = np.empty_like(res_lr["raw_oofs"])
    for si in range(len(SEEDS)):
        raw_s = (1.0 - gamma) * res_lr["raw_oofs"][si].astype(np.float64) + gamma * res_hedge["raw_oofs"][si].astype(np.float64)
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(raw_s[vm], method="average") - 0.5) / float(np.sum(vm))
            rl_h[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
        del raw_s
    test_raw_h = (1.0 - gamma) * res_lr["test_score"] + gamma * res_hedge["test_score"]
    test_rl_h = isc.to_test_nref_rank_logit(test_raw_h)
    return rl_h, test_rl_h


def compute_moe_prob_tail_6fam(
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

    def _expert_key(mm: dict[str, Any]) -> str:
        if mm["subfamily"] == "D2_TabICLv2":
            return "Expert_TabICLv2"
        if mm["family"] == "Family_D_TabPFN":
            return "Expert_TabPFN35"
        return mm["family"]

    exp_specs = [
        ("Family_A_LM", 0.28),
        ("Family_B_SeqPool", 0.12),
        ("Family_C_TabNN", 0.10),
        ("Expert_TabPFN35", 0.06),
        ("Expert_TabICLv2", 0.06),
        ("Family_E_GLMBoost_Trees", 0.38),
    ]
    active_exps = []
    w_sum = 0.0
    for ename, ew in exp_specs:
        ecols = np.array([i for i, mm in enumerate(models_sub) if _expert_key(mm) == ename], dtype=np.int32)
        if len(ecols) > 0:
            active_exps.append((ename, ew, ecols))
            w_sum += ew
    active_exps = [(en, ew / w_sum, ec) for en, ew, ec in active_exps]

    moe_oofs = np.empty((len(SEEDS), n_rows), dtype=np.float32)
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
                pmix = sum(ew * Pc[:, ec].mean(axis=1) for _en, ew, ec in active_exps)
                moe_oofs[si, r0:r1][vm] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del Xc32
        del lut_si
        gc.collect()

    for si in range(len(SEEDS)):
        s_vec = moe_oofs[si].astype(np.float64)
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(s_vec[vm], method="average") - 0.5) / float(np.sum(vm))
            moe_oofs[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
        del s_vec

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
        pmix = sum(ew * Pc[:, ec].mean(axis=1) for _en, ew, ec in active_exps)
        moe_test[r0:r1] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12))
        del Xtc32

    return moe_oofs, isc.to_test_nref_rank_logit(moe_test)


def score_z12_only(
    name: str,
    seed_oofs_f32: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    ref_baseline: dict[str, Any],
) -> dict[str, Any]:
    s_aucs = {}
    avg_oof = np.zeros(len(y), dtype=np.float64)
    for si, s in enumerate(SEEDS):
        s_rl = vs.to_oof_rank_logit(seed_oofs_f32[si].astype(np.float64), folds, strict_shape=False)
        s_aucs[int(s)] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(SEEDS)
        del s_rl
    avg_rl = vs.to_oof_rank_logit(avg_oof, folds, strict_shape=False)
    del avg_oof
    pure_auc = float(roc_auc_score(y, avg_rl))
    min_3s = float(min(s_aucs.values()))

    z_rep = isc.verify_z12_safe_floor_cv(avg_rl, y, folds, mrs, vel, mode="canonical_fixed")
    assert z_rep["passed_zero_heldout_frauds"], "Z1|Z2 held-out fraud check failed!"
    z12_auc = float(z_rep["pooled_auc_after"])
    f_after = [float(d["auc_after"]) for d in z_rep["per_fold"]]

    d_cv = z12_auc - ref_baseline["z12_auc"]
    f_up = sum(1 for k in range(5) if f_after[k] > ref_baseline["z12_folds"][k])
    s_up = sum(1 for s in SEEDS if s_aucs[int(s)] > ref_baseline["seed_aucs"][int(s)])
    _, peak_mb = isc.get_memory_mb()
    print(
        f"  {name:56s} | pure={pure_auc:.6f} (min3s={min_3s:.6f}) | "
        f"Z12={z12_auc:.6f} (dCV={d_cv:+.6f}, folds={f_up}/5, seeds={s_up}/3) | peak={peak_mb:.0f}MB"
    )
    return {
        "name": name,
        "pure_auc": pure_auc,
        "min_3seed": min_3s,
        "seed_aucs": s_aucs,
        "z12_auc": z12_auc,
        "delta_vs_ref": d_cv,
        "folds_up": f_up,
        "seeds_up": s_up,
        "fold_aucs_z12": f_after,
        "avg_oof_rl": avg_rl,
    }


def verify_sanity_diff_vs_sub3(
    cand_test_scores: np.ndarray,
    mrs_te: np.ndarray,
    vel_te: np.ndarray,
    p_sub3: np.ndarray,
    models_used: list[dict[str, Any]],
    max_abs_cap: float = 0.10,
) -> dict[str, Any]:
    for mm in models_used:
        nm_l = mm["name"].lower()
        if mm["source_group"] == "ext_phase2" and ("_refit" in nm_l or nm_l.startswith("kiza_") or mm["pooled_auc_rl"] < 0.9503):
            raise ValueError(f"Guardrail violation: banned Phase-2 model {mm['name']} present!")

    z12_te = (mrs_te < 13.1) | ((vel_te <= 4.1) & (mrs_te <= 20.0))
    s_floored = isc.apply_order_preserving_zone_floor(cand_test_scores, z12_te)
    p_new = (rankdata(s_floored, method="average") - 0.5) / float(len(s_floored))

    sp = float(spearmanr(p_new, p_sub3).statistic)
    abs_d = np.abs(p_new - p_sub3)
    max_d = float(np.max(abs_d))
    p99_d = float(np.quantile(abs_d, 0.99))
    mean_d = float(np.mean(abs_d))
    n_gt_012 = int(np.sum(abs_d > 0.12))
    n_gt_010 = int(np.sum(abs_d > 0.10))

    top2 = (p_new > 0.98) | (p_sub3 > 0.98)
    sp_top2 = float(spearmanr(p_new[top2], p_sub3[top2]).statistic)
    mean_top2_d = float(np.mean(abs_d[top2]))

    k1 = max(1, int(0.01 * len(p_new)))
    i_new = set(np.argpartition(p_new, -k1)[-k1:].tolist())
    i_s3 = set(np.argpartition(p_sub3, -k1)[-k1:].tolist())
    jac_top1 = len(i_new & i_s3) / float(len(i_new | i_s3))

    diag = {
        "spearman_vs_sub3": round(sp, 6),
        "top2pct_spearman_vs_sub3": round(sp_top2, 6),
        "top1pct_jaccard_vs_sub3": round(jac_top1, 6),
        "mean_abs_diff": round(mean_d, 6),
        "top2pct_mean_abs_diff": round(mean_top2_d, 6),
        "p99_abs_diff": round(p99_d, 6),
        "max_abs_diff": round(max_d, 6),
        "rows_abs_diff_gt_0.12": n_gt_012,
        "rows_abs_diff_gt_0.10": n_gt_010,
        "z12_test_rows": int(np.sum(z12_te)),
    }
    print(f"    [SANITY DIFF vs Sub #3]: {diag}")
    if sp <= 0.9995:
        raise ValueError(f"Sanity diff FAILED: Spearman {sp:.6f} <= 0.9995!")
    if n_gt_012 > 0 or max_d >= max_abs_cap:
        raise ValueError(f"Sanity diff FAILED: max |p_new - p3| = {max_d:.6f} >= {max_abs_cap}!")
    return diag


def main() -> None:
    t0 = time.perf_counter()
    y, folds = vs.load_ground_truth()
    inner_folds = isc.build_inner_folds_matrix(y, seeds=SEEDS)

    tr_df = pl.read_parquet(isc.DATA_DIR / "train.parquet", columns=["merchant_risk_score", "velocity_score"])
    mrs_tr = tr_df["merchant_risk_score"].to_numpy().astype(np.float64, copy=True)
    vel_tr = tr_df["velocity_score"].to_numpy().astype(np.float64, copy=True)
    del tr_df

    te_df = pl.read_parquet(isc.DATA_DIR / "test.parquet", columns=["merchant_risk_score", "velocity_score"])
    mrs_te = te_df["merchant_risk_score"].to_numpy().astype(np.float64, copy=True)
    vel_te = te_df["velocity_score"].to_numpy().astype(np.float64, copy=True)
    del te_df
    gc.collect()

    meta_v3 = json.loads((CACHE_V3_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    models_v3 = meta_v3["models"]
    m_v3 = meta_v3["n_models"]  # 175
    name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_v3}

    oof_s1e3 = CACHE_V3_DIR / "oof_soft1e3_f32.bin"
    test_s1e3 = CACHE_V3_DIR / "test_soft1e3_f32.bin"
    oof_rl = CACHE_V3_DIR / "oof_rl_f32.bin"
    test_nref = CACHE_V3_DIR / "test_nref_rl_f32.bin"

    # Compare 170-model Non-Duplicate Wave5 (`sov_compact_lm_poe` + `tabpfn35_350k` + `tabiclv2_strat_ens` + `tabiclv2_100k_s0` + 2 xiffly)
    # vs 174-model Full Wave5 (`8` Wave5 + 2 xiffly) — preventing collinear head differencing if 170 is cleaner!
    xiffly2 = [name_to_idx["xiffly_10_xgb_freq_block"], name_to_idx["xiffly_01_xgb_token_plan_v0"]]
    wave5_nondup4 = [
        name_to_idx["sov_compact_lm_poe"],
        name_to_idx["tabpfn35_350k"],
        name_to_idx["tabiclv2_strat_ens"],
        name_to_idx["tabiclv2_100k_s0"],
    ]
    wave5_all8 = [name_to_idx[n] for n in (
        "sov_compact_lm_poe", "sov_compact_lm", "sov_compact_lm_lse",
        "tabpfn35_350k", "tabiclv2_strat_ens", "tabiclv2_100k_s0", "tabiclv2_strat_fe", "tabiclv2_strat_raw"
    )]

    cols_170 = np.array(sorted(list(range(164)) + wave5_nondup4 + xiffly2), dtype=np.int64)
    cols_174 = np.array(sorted(list(range(164)) + wave5_all8 + xiffly2), dtype=np.int64)

    print("=== STEP 1: COMPARE NON-COLLINEAR WAVE5 (170) vs FULL WAVE5 (174) WITH >=6% NN-LOGREG HEDGE ===")
    nn_170 = fit_15fold_lowmem(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_170, y, inner_folds, C=0.01, nonneg=True)
    lr_170 = fit_15fold_lowmem(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_170, y, inner_folds, C=0.02)
    rl_170, te_170 = make_hedged_rl_pair(lr_170, nn_170, gamma=0.06, inner_folds=inner_folds)
    rc_170 = score_z12_only("Bank170_NonDupWave5_SoftRL_94LR_6NNLR_Z12", rl_170, y, folds, mrs_tr, vel_tr, SUB3_REF)

    nn_174 = fit_15fold_lowmem(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_174, y, inner_folds, C=0.01, nonneg=True)
    lr_174 = fit_15fold_lowmem(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_174, y, inner_folds, C=0.02)
    rl_174, te_174 = make_hedged_rl_pair(lr_174, nn_174, gamma=0.06, inner_folds=inner_folds)
    rc_174 = score_z12_only("Bank174_FullWave5_SoftRL_94LR_6NNLR_Z12", rl_174, y, folds, mrs_tr, vel_tr, SUB3_REF)

    uni_records: list[dict[str, Any]] = [
        {k: v for k, v in rc_170.items() if k != "avg_oof_rl"},
        {k: v for k, v in rc_174.items() if k != "avg_oof_rl"},
    ]

    if rc_174["z12_auc"] >= rc_170["z12_auc"] and rc_174["min_3seed"] >= rc_170["min_3seed"]:
        cols_champ = cols_174
        nn_champ = nn_174
        c1_rl, c1_te = rl_174, te_174
        champ_mean_w = lr_174["mean_w"]
        del nn_170, lr_170, rl_170, te_170, lr_174
    else:
        cols_champ = cols_170
        nn_champ = nn_170
        c1_rl, c1_te = rl_170, te_170
        champ_mean_w = lr_170["mean_w"]
        del nn_174, lr_174, rl_174, te_174, lr_170
    gc.collect()

    champ_models = [models_v3[int(c)] for c in cols_champ]
    print(f"\n=== STEP 2: MULTI-GEOMETRY HEDGED SYNTHESIS ON CHAMPIONSHIP BANK ({len(cols_champ)} MODELS) ===")

    # Component 2: AsymRL(0.012, 8e-4) LR(C=0.02) + 6% NN_LogReg(C=0.01) hedge
    lr_asym = fit_15fold_lowmem(
        oof_rl, test_nref, vs.NTR, vs.NTE, m_v3, cols_champ, y, inner_folds, C=0.02, use_asym=True, a_bot=0.012, a_top=8e-4
    )
    c2_rl, c2_te = make_hedged_rl_pair(lr_asym, nn_champ, gamma=0.06, inner_folds=inner_folds)
    rc_c2 = score_z12_only(f"Champ{len(cols_champ)}_C2_AsymRL_94LR_6NNLR_Z12", c2_rl, y, folds, mrs_tr, vel_tr, SUB3_REF)
    uni_records.append({k: v for k, v in rc_c2.items() if k != "avg_oof_rl"})
    del lr_asym
    gc.collect()

    # Component 3: Ultra-lean strided Collinearity-Pruned (`r < 0.998`) + 6% NN_LogReg(C=0.01) hedge
    must_keep = set(wave5_nondup4 + xiffly2)
    cols_pr = select_pruned_strided_lowmem(oof_s1e3, vs.NTR, m_v3, cols_champ, models_v3, must_keep, corr_threshold=0.998)
    lr_pr = fit_15fold_lowmem(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_pr, y, inner_folds, C=0.02)
    c3_rl, c3_te = make_hedged_rl_pair(lr_pr, nn_champ, gamma=0.06, inner_folds=inner_folds)
    rc_c3 = score_z12_only(f"Champ_C3_Pruned{len(cols_pr)}_94LR_6NNLR_Z12", c3_rl, y, folds, mrs_tr, vel_tr, SUB3_REF)
    uni_records.append({k: v for k, v in rc_c3.items() if k != "avg_oof_rl"})
    del lr_pr, nn_champ
    gc.collect()

    # Component 4: Inner-Fold Empirical-Bayes Calibrated 6-Expert MoE OR-Gate
    c4_moe_rl, c4_moe_te = compute_moe_prob_tail_6fam(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_champ, champ_models, y, inner_folds
    )
    gc.collect()

    p_sub3 = np.loadtxt(isc.SUBMISSIONS_DIR / "iter_sub03_unified_stack_z12_hedged.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.float64)

    champ_specs = [
        ("ChampSynth_A_45SoftRL_35Asym_20Pruned_00MoE_Z12", (0.45, 0.35, 0.20, 0.00)),
        ("ChampSynth_B_36SoftRL_34Asym_24Pruned_06MoE_Z12", (0.36, 0.34, 0.24, 0.06)),
        ("ChampSynth_C_50SoftRL_25Asym_20Pruned_05MoE_Z12", (0.50, 0.25, 0.20, 0.05)),
        ("ChampSynth_D_60SoftRL_20Asym_15Pruned_05MoE_Z12", (0.60, 0.20, 0.15, 0.05)),
    ]

    best_uni_rec = None
    best_uni_te = None
    best_uni_sanity = None
    u_rl_buf = np.empty_like(c1_rl)

    for s_name, (w1, w2, w3, w4) in champ_specs:
        np.multiply(c1_rl, np.float32(w1), out=u_rl_buf)
        u_rl_buf += np.float32(w2) * c2_rl
        u_rl_buf += np.float32(w3) * c3_rl
        if w4 > 0.0:
            u_rl_buf += np.float32(w4) * c4_moe_rl
        u_te = w1 * c1_te + w2 * c2_te + w3 * c3_te + w4 * c4_moe_te

        rc = score_z12_only(s_name, u_rl_buf, y, folds, mrs_tr, vel_tr, SUB3_REF)
        san_diag = verify_sanity_diff_vs_sub3(u_te, mrs_te, vel_te, p_sub3, champ_models, max_abs_cap=0.10)
        rc_clean = {k: v for k, v in rc.items() if k != "avg_oof_rl"}
        rc_clean["sanity_vs_sub3"] = san_diag
        uni_records.append(rc_clean)

        if rc["folds_up"] >= 4 and rc["seeds_up"] == 3 and rc["delta_vs_ref"] > 0:
            if best_uni_rec is None or (round(rc["z12_auc"], 6), rc["min_3seed"]) > (round(best_uni_rec["z12_auc"], 6), best_uni_rec["min_3seed"]):
                best_uni_rec = rc
                best_uni_te = u_te
                best_uni_sanity = san_diag

    assert best_uni_rec is not None and best_uni_te is not None and best_uni_sanity is not None, "No candidate passed strict gate!"

    print(
        f"\n[SUB #6 WINNER]: {best_uni_rec['name']} | Z12 OOF={best_uni_rec['z12_auc']:.6f} "
        f"(dCV={best_uni_rec['delta_vs_ref']:+.6f} vs Sub #3, folds={best_uni_rec['folds_up']}/5, seeds={best_uni_rec['seeds_up']}/3)"
    )

    out_sub6 = isc.SUBMISSIONS_DIR / "iter_sub06_unified_championship_z12.csv"
    isc.export_validated_submission_csv(
        test_scores=best_uni_te,
        oof_rl=best_uni_rec["avg_oof_rl"],
        y=y,
        folds=folds,
        output_csv_path=out_sub6,
        apply_z12=True,
        z12_mode="canonical_fixed",
        aux_cols={"mrs_tr": mrs_tr, "vel_tr": vel_tr, "mrs_te": mrs_te, "vel_te": vel_te},
        notes=f"Round 6 Clean Championship Unified Stack ({len(cols_champ)} models): {best_uni_rec['name']} (dCV={best_uni_rec['delta_vs_ref']:+.6f} vs R3, max_dp={best_uni_sanity['max_abs_diff']:.5f})",
    )

    fam_signed: dict[str, float] = {}
    fam_abs: dict[str, float] = {}
    tot_abs = float(np.sum(np.abs(champ_mean_w)))
    for i, mm in enumerate(champ_models):
        fk = f"{mm['family']} ({mm['subfamily']})" if mm["family"] == "Family_D_TabPFN" else mm["family"]
        fam_signed[fk] = fam_signed.get(fk, 0.0) + float(champ_mean_w[i])
        fam_abs[fk] = fam_abs.get(fk, 0.0) + abs(float(champ_mean_w[i])) / max(tot_abs, 1e-12)

    cur_mb, peak_mb = isc.get_memory_mb()
    summary = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "current_rss_mb": round(cur_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
        "peak_under_250mb": peak_mb < 250.0,
        "peak_under_300mb": peak_mb < 300.0,
        "selected_bank_size": int(len(cols_champ)),
        "sub6_unified_championship_winner": {k: v for k, v in best_uni_rec.items() if k != "avg_oof_rl"},
        "sub6_sanity_diff_vs_sub3": best_uni_sanity,
        "sub6_admitted_phase2_models": ["xiffly_10_xgb_freq_block", "xiffly_01_xgb_token_plan_v0"],
        "sub6_rejected_phase2_models": ["yekenot_realmlp_ptk"],
        "sub6_family_signed_weights": {k: round(v, 5) for k, v in fam_signed.items()},
        "sub6_family_abs_shares": {k: round(v, 5) for k, v in fam_abs.items()},
        "sub6_records": uni_records,
    }
    out_json = isc.SUBMISSIONS_DIR / "phase3_championship_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== SUB #6 FINISHER COMPLETE in {summary['runtime_seconds']}s | Peak RSS = {peak_mb:.2f} MB (< 250 MB: {peak_mb < 250.0}) ===")


if __name__ == "__main__":
    main()
