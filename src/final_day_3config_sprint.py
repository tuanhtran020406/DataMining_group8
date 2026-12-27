"""
Final-Day Rapid 3-Config Submitter & Live Evaluator (`Sub #7`, `Sub #8`, `Sub #9`).

Ultra-lean (`< 260 MB` Peak RSS strictly enforced, zero Polars, `float32` streaming + `mmap_mode='r'`).
Evaluates on Decoupled Nested 3-Seed `[7, 8, 9]` x 5-Fold CV (`15` meta-folds per branch) and exports
3 distinct, high-leverage, strictly audited configurations:

  - `--stage config1` (`Sub #7` — `iter_sub07_v4_tpu_lm_anchor177_z12.csv`):
      `Bank177` (`Bank174` + `davut_gpt2_tpu_s2027_8ep_lse` + `spec3w_lgb_l5_bag4` + `spec3w_gated_res_mlp_bag4`)
      + live gate check on Sovereign Wave-6 Regime Specialists (`spec_hard_boundary_pure_lgb_bag4`, etc.),
      stacked via clean `SoftRL(1e-3)` + `92% LogReg(C=0.02) + 8% NN_LogReg(C=0.01)` + `Z1 | Z2` ONLY.

  - `--stage config2` (`Sub #8` — `iter_sub08_v4_multigeom_campdamp_z12.csv`):
      Evaluates strictly clean Nov-26 candidates (`megayak_v18_*_foldavg`, `davut_xgb_glm_bag`,
      `alex_tabm_fe`, `alex_realmlp_digits`) on top of the winning V4 bank (`3/3`-seed & `>= 4/5`-fold gate),
      then fits 4-Branch Multi-Geometry + Camp-Noise-Damped Hedge:
        `35% SoftRL(1e-3) + 30% AsymRL(0.012, 8e-4) + 20% Pruned(r<0.998) + 15% Pruned(r<0.995)`
      with `10% NN_LogReg (w >= 0)` hedge + `Z1 | Z2` ONLY.

  - `--stage config3 --base config1|config2` (`Sub #9` — `iter_sub09_v4_pruned_nn_pure_hedge_z123safe.csv`):
      On top of the winning base (`config1` or `config2`), evaluates:
        (a) Bounded Safe-Z3 (`CLEAN & vel <= 4.1 & mrs <= 31.5`, 0 frauds on 5/5 folds,
            strictly `max |p - p_z12| < 0.02` on EVERY test row)
        (b) Conservative High-Hedge (`15% NN_LogReg` + Camp-Pruned `r < 0.995` tilt) + Bounded Safe-Z3 / Z1|Z2
        (c) 6% Empirical-Bayes Calibrated 5-Family MoE OR-Gate Fusion + Z1|Z2 / Bounded Safe-Z3
      Selects the highest honest Nested 3-Seed CV candidate passing all safety invariants.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import phase4_v4_tpu_lm_integrator as p4
import validation_suite as vs

ROOT_DIR = Path(__file__).resolve().parents[1]
OOF_DIR = ROOT_DIR / "oof"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
CACHE_V4_SRC = OOF_DIR / "iter_rl_cache_v4"
AUX_DIR = CACHE_V4_SRC / "aux"
CACHE_CHAMP = OOF_DIR / "iter_rl_cache_v4_champ"
SPRINT_DIR = OOF_DIR / "iter_rl_cache_v4_sprint"

NTR: int = p4.NTR
NTE: int = p4.NTE
SEEDS: tuple[int, ...] = p4.SEEDS
CHUNK_ROWS: int = p4.CHUNK_ROWS

BANNED_TOKENS: tuple[str, ...] = (
    "sameer_gb10",
    "sameershaikh27",
    "wide_lm",
    "heteroforecast",
    "strike",
    "board_model",
    "board-model",
)

NOV26_CLEAN_CANDIDATES: tuple[str, ...] = (
    "megayak_v18_glm_boost_foldavg",
    "megayak_v18_glm_boost_xgb_foldavg",
    "megayak_v18_glm_boost_c_foldavg",
    "megayak_v18_glm_boost_raw_foldavg",
    "megayak_v18_lgb_te20_foldavg",
    "megayak_v18_xgb_te20_foldavg",
    "davut_xgb_glm_bag",
    "alex_realmlp_digits",
    "alex_tabm_fe",
)


def assert_no_blacklisted_models(models_used: list[dict[str, Any]]) -> None:
    for mm in models_used:
        nm_l = mm["name"].lower()
        for banned in BANNED_TOKENS:
            if banned in nm_l:
                raise ValueError(f"STRICT BLACKLIST VIOLATION: {mm['name']} matches {banned}")
        if str(mm.get("source_group", "")).startswith("ext_nov26") and "_refit" in nm_l:
            raise ValueError(f"STRICT BLACKLIST VIOLATION (_refit external nov26): {mm['name']}")


def build_inner_folds(y: np.ndarray) -> np.ndarray:
    inner_folds = np.empty((len(SEEDS), len(y)), dtype=np.int8)
    for si, s in enumerate(SEEDS):
        for fi, (_, va) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y), dtype=np.int8), y)
        ):
            inner_folds[si, va] = fi
    return inner_folds


def load_aux_data() -> dict[str, np.ndarray]:
    y = np.load(AUX_DIR / "y.npy")
    folds = np.load(AUX_DIR / "folds.npy")
    mrs_tr = np.load(AUX_DIR / "mrs_tr.npy")
    vel_tr = np.load(AUX_DIR / "vel_tr.npy")
    clean_tr = np.load(AUX_DIR / "clean_tr.npy")
    z12_tr = (mrs_tr < 13.1) | ((vel_tr <= 4.1) & (mrs_tr <= 20.0))
    z3_tr = clean_tr & (vel_tr <= 4.1) & (mrs_tr <= 31.5)
    assert int(np.sum(y[z12_tr])) == 0, "Zero-fraud Z1|Z2 invariant failed on Train!"
    assert int(np.sum(y[z3_tr])) == 0, "Zero-fraud Safe-Z3 invariant failed on Train!"
    for f in range(5):
        assert int(np.sum(y[(folds == f) & z3_tr])) == 0, f"Zero-fraud Safe-Z3 failed on fold {f}!"

    mrs_te = np.load(AUX_DIR / "mrs_te.npy")
    vel_te = np.load(AUX_DIR / "vel_te.npy")
    clean_te = np.load(AUX_DIR / "clean_te.npy")
    z12_te = (mrs_te < 13.1) | ((vel_te <= 4.1) & (mrs_te <= 20.0))
    z3_te = clean_te & (vel_te <= 4.1) & (mrs_te <= 31.5)

    p_sub3 = np.load(AUX_DIR / "p_sub3.npy")
    p_sub6 = np.load(AUX_DIR / "p_sub6.npy")
    test_ids = np.load(AUX_DIR / "test_ids.npy")

    del mrs_tr, vel_tr, clean_tr, mrs_te, vel_te, clean_te
    gc.collect()
    return {
        "y": y,
        "folds": folds,
        "z12_tr": z12_tr,
        "z3_tr": z3_tr,
        "z12_te": z12_te,
        "z3_te": z3_te,
        "p_sub3": p_sub3,
        "p_sub6": p_sub6,
        "test_ids": test_ids,
    }


def apply_bounded_safe_z3(
    scores: np.ndarray,
    z12_mask: np.ndarray,
    z3_mask: np.ndarray,
    max_shift: float = 0.015,
) -> tuple[np.ndarray, float]:
    """
    Applies order-preserving `Z1 | Z2` floor first, producing rank-probability `p_z12`,
    then nudges `Z3 \\ (Z1 | Z2)` rows downward by at most `max_shift` in rank-probability space
    and re-rank-normalizes so `max |p_new - p_z12| < 0.02` on EVERY row!
    Returns `(p_new, max_abs_diff_vs_z12)`.
    """
    s_z12 = p4.apply_order_preserving_zone_floor(scores, z12_mask)
    n = float(len(s_z12))
    p_z12 = (rankdata(s_z12, method="average") - 0.5) / n
    z3_only = z3_mask & (~z12_mask)
    if not np.any(z3_only) or max_shift <= 0.0:
        return p_z12, 0.0

    # Keep Z1|Z2 strictly below everything else by reserving [0, frac_z12)
    z12_max = float(np.max(p_z12[z12_mask])) if np.any(z12_mask) else 0.0
    p_shifted = p_z12.copy()
    p_shifted[z3_only] = np.maximum(z12_max + 1e-7, p_z12[z3_only] - float(max_shift))
    p_new = (rankdata(p_shifted, method="average") - 0.5) / n
    max_dp = float(np.max(np.abs(p_new - p_z12)))
    return p_new, max_dp


def score_with_bounded_safe_z3(
    name: str,
    seed_oofs_f32: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    z12_tr: np.ndarray,
    z3_tr: np.ndarray,
    max_shift: float,
    ref: dict[str, Any],
) -> dict[str, Any]:
    s_aucs: dict[int, float] = {}
    avg_oof = np.zeros(len(y), dtype=np.float64)
    for si, s in enumerate(SEEDS):
        s_rl = p4.to_oof_rl(seed_oofs_f32[si].astype(np.float64), folds)
        s_aucs[int(s)] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(SEEDS)
        del s_rl
    avg_rl = p4.to_oof_rl(avg_oof, folds)
    del avg_oof
    pure_auc = float(roc_auc_score(y, avg_rl))
    mean_3s = float(np.mean(list(s_aucs.values())))
    min_3s = float(min(s_aucs.values()))

    f_after = []
    oof_final = np.empty_like(avg_rl)
    max_dp_oof = 0.0
    for f in range(5):
        vm = folds == f
        p_f, dp_f = apply_bounded_safe_z3(avg_rl[vm], z12_tr[vm], z3_tr[vm], max_shift=max_shift)
        max_dp_oof = max(max_dp_oof, dp_f)
        oof_final[vm] = logit(np.clip(p_f, 1e-12, 1.0 - 1e-12))
        f_after.append(float(roc_auc_score(y[vm], oof_final[vm])))
    final_auc = float(roc_auc_score(y, oof_final))
    del oof_final, avg_rl

    ref_folds = ref.get("z12_folds") or ref["fold_aucs_z12"]
    d_ref = final_auc - ref["z12_auc"]
    d_s6 = final_auc - p4.SUB6_REF["z12_auc"]
    d_s3 = final_auc - p4.SUB3_REF["z12_auc"]
    f_up_ref = sum(1 for k in range(5) if f_after[k] > ref_folds[k])
    f_up_s6 = sum(1 for k in range(5) if f_after[k] > p4.SUB6_REF["z12_folds"][k])
    s_up_s6 = sum(1 for s in SEEDS if s_aucs[int(s)] > p4.SUB6_REF["seed_aucs"][int(s)])

    _, pk = p4.get_memory_mb()
    print(
        f"  {name:58s} | CV={final_auc:.6f} (dRef={d_ref:+.6f} {f_up_ref}/5f | dS6={d_s6:+.6f} {f_up_s6}/5f {s_up_s6}/3s) "
        f"| min3s={min_3s:.6f} | max_dp_z12={max_dp_oof:.5f} | pk={pk:.0f}MB",
        flush=True,
    )
    return {
        "name": name,
        "pure_auc": pure_auc,
        "mean_3seed": mean_3s,
        "min_3seed": min_3s,
        "seed_aucs": s_aucs,
        "z12_auc": final_auc,
        "fold_aucs_z12": f_after,
        "max_dp_vs_z12_oof": max_dp_oof,
        "delta_vs_ref": d_ref,
        "folds_up_vs_ref": f_up_ref,
        "delta_vs_sub6": d_s6,
        "folds_up_vs_sub6": f_up_s6,
        "seeds_up_vs_sub6": s_up_s6,
        "delta_vs_sub3": d_s3,
    }


def write_and_validate_submission(
    csv_path: Path,
    test_ids: np.ndarray,
    probs: np.ndarray,
    ref_oof_auc: float,
    notes: str,
    p_sub3: np.ndarray,
    p_sub6: np.ndarray,
    p_extra_ref: tuple[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("id,is_fraud\n")
        for tid, pr in zip(test_ids.tolist(), probs.tolist()):
            f.write(f"{tid},{pr:.10f}\n")

    def _stats(p_ref: np.ndarray, tag: str) -> dict[str, Any]:
        sp = float(spearmanr(probs, p_ref).statistic)
        ad = np.abs(probs - p_ref)
        return {
            f"spearman_vs_{tag}": round(sp, 6),
            f"mean_abs_diff_vs_{tag}": round(float(np.mean(ad)), 6),
            f"p99_abs_diff_vs_{tag}": round(float(np.quantile(ad, 0.99)), 6),
            f"max_abs_diff_vs_{tag}": round(float(np.max(ad)), 6),
            f"rows_gt_0.10_vs_{tag}": int(np.sum(ad > 0.10)),
        }

    diff = {**_stats(p_sub3, "sub3"), **_stats(p_sub6, "sub6")}
    if p_extra_ref is not None:
        diff.update(_stats(p_extra_ref[1], p_extra_ref[0]))

    if diff["spearman_vs_sub3"] <= 0.9990 or diff["spearman_vs_sub6"] <= 0.9990:
        raise ValueError(f"Sanity diff Spearman FAILED: {diff}")
    if diff["rows_gt_0.10_vs_sub3"] > 50 or diff["rows_gt_0.10_vs_sub6"] > 50 or diff["max_abs_diff_vs_sub6"] > 0.25:
        raise ValueError(f"Sanity diff |dp| > 0.10 / max_dp FAILED: {diff}")

    val_report = vs.validate_submission_csv(
        csv_path=csv_path,
        reference_oof_auc=ref_oof_auc,
        notes=notes,
    )
    return {"validation": val_report, "sanity_diff": diff}


def compute_moe_5fam_lowmem(
    oof_s1e3_bin: Path,
    test_s1e3_bin: Path,
    m_total: int,
    cols: np.ndarray,
    models_sub: list[dict[str, Any]],
    y: np.ndarray,
    inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inner-fold Empirical-Bayes Calibrated 5-Family MoE OR-Gate Probability-Tail Fusion
    returning `(moe_rl_oofs [3, NTR] float32, moe_rl_test [NTE] float64)` in < 230 MB RAM!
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
    fam_w = np.array([0.32, 0.11, 0.10, 0.09, 0.38], dtype=np.float64)
    fam_loc_cols = [
        np.array([i for i, mm in enumerate(models_sub) if mm["family"] == fn], dtype=np.int32)
        for fn in fam_names
    ]

    moe_rl_oofs = np.empty((len(SEEDS), NTR), dtype=np.float32)
    lut_test_avg = np.zeros((m, n_bins), dtype=np.float64)

    for si in range(len(SEEDS)):
        tot_h = np.zeros((5, m, n_bins), dtype=np.int32)
        pos_h = np.zeros((5, m, n_bins), dtype=np.int32)
        for r0, r1, Xc32 in p4.stream_f32(oof_s1e3_bin, NTR, m_total, cols=cols, chunk_rows=CHUNK_ROWS):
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
                    step = -cho_solve(
                        cho_factor((Phi * vb[:, None]).T @ Phi + reg_6, lower=True),
                        Phi.T @ rb + reg_6 @ beta,
                    )
                    beta += step
                    if float(np.max(np.abs(step))) < 1e-6:
                        break
                lm = np.maximum.accumulate(Phi @ beta) + 1e-4 * grid_z
                lut_si[fi, j] = lm.astype(np.float32)
                lut_test_avg[j] += lm / 15.0
        del tot_h, pos_h

        raw_si = np.empty(NTR, dtype=np.float64)
        m_idx = np.arange(m, dtype=np.int32)[None, :]
        for r0, r1, Xc32 in p4.stream_f32(oof_s1e3_bin, NTR, m_total, cols=cols, chunk_rows=CHUNK_ROWS):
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
                raw_si[r0:r1][vm] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12))
            del Xc32
        del lut_si
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(raw_si[vm], method="average") - 0.5) / float(np.sum(vm))
            moe_rl_oofs[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
        del raw_si
        gc.collect()

    lut_te32 = lut_test_avg.astype(np.float32)
    m_idx = np.arange(m, dtype=np.int32)[None, :]
    moe_te_raw = np.empty(NTE, dtype=np.float64)
    for r0, r1, Xtc32 in p4.stream_f32(test_s1e3_bin, NTE, m_total, cols=cols, chunk_rows=CHUNK_ROWS):
        pos_f = np.clip((Xtc32 - z_min) * scale_b, 0.0, n_bins - 1.0001)
        i0 = pos_f.astype(np.int32)
        fr = (pos_f - i0).astype(np.float32)
        Lc = lut_te32[m_idx, i0] + fr * (lut_te32[m_idx, i0 + 1] - lut_te32[m_idx, i0])
        Pc = expit(np.clip(Lc.astype(np.float64), -25.0, 25.0))
        pmix = sum(fam_w[fk] * Pc[:, fc].mean(axis=1) for fk, fc in enumerate(fam_loc_cols) if len(fc) > 0)
        moe_te_raw[r0:r1] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12))
        del Xtc32
    moe_rl_test = p4.to_test_nref_rl(moe_te_raw)
    del lut_te32, moe_te_raw
    gc.collect()
    return moe_rl_oofs, moe_rl_test


def run_config1(skip_gate: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    SPRINT_DIR.mkdir(parents=True, exist_ok=True)
    aux = load_aux_data()
    y, folds, z12_tr, z12_te = aux["y"], aux["folds"], aux["z12_tr"], aux["z12_te"]
    inner_folds = build_inner_folds(y)

    meta = p4.build_or_load_champ_cache(y, folds)
    models_all = meta["models"]
    m_tot = meta["n_models"]  # 184
    name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_all}

    oof_s1e3 = CACHE_CHAMP / "oof_soft1e3_f32.bin"
    test_s1e3 = CACHE_CHAMP / "test_soft1e3_f32.bin"
    gamma = 0.08
    reg_records = []

    if skip_gate:
        # PACK_regime_top3_pure already passed strict 3/3-seed & 4/5-fold gate (+0.000004 over Bank177 -> 0.952713)
        cols_c1 = np.concatenate([
            np.arange(177, dtype=np.int64),
            np.array([name_to_idx[n] for n in ("spec_hard_boundary_pure_lgb_bag4", "spec_hard_boundary_pure_xgb_bag4", "spec_two_regime_lgb_bag4")], dtype=np.int64),
        ])
        print(f"\n=== CONFIG 1 (`Sub #7`): Direct Anchor180 (Bank177 + PACK_regime_top3_pure) SoftRL(1e-3) 92LR+8NNLR + Z1|Z2 ===", flush=True)
        nn_c1 = p4.fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_c1, y, inner_folds, C=0.01, nonneg=True, max_iter=5)
        lr_c1 = p4.fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_c1, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
        rl_c1 = np.empty_like(lr_c1["raw_oofs"])
        for si in range(len(SEEDS)):
            rs = (1.0 - gamma) * lr_c1["raw_oofs"][si].astype(np.float64) + gamma * nn_c1["raw_oofs"][si].astype(np.float64)
            for fi in range(5):
                vm = inner_folds[si] == fi
                uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                rl_c1[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del rs
        rc_c1 = p4.score_z12_only(f"C1_Anchor{len(cols_c1)}_SoftRL_92LR_08NNLR_Z12", rl_c1, y, folds, z12_tr, ref=p4.SUB6_REF)
    else:
        cols_177 = np.arange(177, dtype=np.int64)
        print("\n=== CONFIG 1 (`Sub #7`): Bank177 + Regime Gate -> SoftRL(1e-3) 92% LR(C=0.02) + 8% NN_LR(C=0.01) + Z1|Z2 ===", flush=True)
        nn_177 = p4.fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_177, y, inner_folds, C=0.01, nonneg=True, max_iter=5)
        lr_177 = p4.fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_177, y, inner_folds, C=0.02, nonneg=False, max_iter=6)

        rl_177 = np.empty_like(lr_177["raw_oofs"])
        for si in range(len(SEEDS)):
            rs = (1.0 - gamma) * lr_177["raw_oofs"][si].astype(np.float64) + gamma * nn_177["raw_oofs"][si].astype(np.float64)
            for fi in range(5):
                vm = inner_folds[si] == fi
                uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                rl_177[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del rs
        rc_177 = p4.score_z12_only("C1_Bank177_SoftRL_92LR_08NNLR_Z12", rl_177, y, folds, z12_tr, ref=p4.SUB6_REF)

        regime_arms = [
            ("spec_hard_boundary_pure_lgb_bag4", [name_to_idx["spec_hard_boundary_pure_lgb_bag4"]]),
            ("PACK_regime_top3_pure", [name_to_idx[n] for n in ("spec_hard_boundary_pure_lgb_bag4", "spec_hard_boundary_pure_xgb_bag4", "spec_two_regime_lgb_bag4")]),
        ]
        best_reg = None
        for r_label, r_idxs in regime_arms:
            c_try = np.concatenate([cols_177, np.array(r_idxs, dtype=np.int64)])
            m_try = len(c_try)
            th_init = np.zeros((3, 5, m_try + 1), dtype=np.float64)
            th_init[:, :, :177] = lr_177["theta"][:, :, :177]
            th_init[:, :, m_try] = lr_177["theta"][:, :, 177]
            lr_try = p4.fit_15fold_lowmem(oof_s1e3, None, m_tot, c_try, y, inner_folds, C=0.02, nonneg=False, theta_init=th_init, max_iter=4)
            rl_tmp = np.empty_like(lr_try["raw_oofs"])
            for si in range(len(SEEDS)):
                rs = (1.0 - gamma) * lr_try["raw_oofs"][si].astype(np.float64) + gamma * nn_177["raw_oofs"][si].astype(np.float64)
                for fi in range(5):
                    vm = inner_folds[si] == fi
                    uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                    rl_tmp[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
                del rs
            rc_r = p4.score_z12_only(f"GateCheck_Regime + {r_label}", rl_tmp, y, folds, z12_tr, ref=rc_177)
            reg_records.append(rc_r)
            del rl_tmp, lr_try
            gc.collect()
            if (
                rc_r["seeds_up_vs_sub6"] == 3
                and rc_r["folds_up_vs_sub6"] >= 4
                and (rc_r["z12_auc"] - rc_177["z12_auc"]) > 1.5e-6
                and (rc_r["min_3seed"] - rc_177["min_3seed"]) > 1.0e-6
            ):
                if best_reg is None or rc_r["z12_auc"] > best_reg[2]["z12_auc"]:
                    best_reg = (r_label, r_idxs, rc_r)

        if best_reg is not None:
            r_label, r_idxs, _ = best_reg
            print(f"  >>> ADMITTING `{r_label}` into Config 1 Anchor Bank!", flush=True)
            cols_c1 = np.concatenate([cols_177, np.array(r_idxs, dtype=np.int64)])
            mc = len(cols_c1)
            nn_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
            nn_init[:, :, :177] = nn_177["theta"][:, :, :177]
            nn_init[:, :, mc] = nn_177["theta"][:, :, 177]
            lr_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
            lr_init[:, :, :177] = lr_177["theta"][:, :, :177]
            lr_init[:, :, mc] = lr_177["theta"][:, :, 177]
            del nn_177, lr_177, rl_177
            gc.collect()
            nn_c1 = p4.fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_c1, y, inner_folds, C=0.01, nonneg=True, theta_init=nn_init, max_iter=4)
            lr_c1 = p4.fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_c1, y, inner_folds, C=0.02, nonneg=False, theta_init=lr_init, max_iter=5)
            rl_c1 = np.empty_like(lr_c1["raw_oofs"])
            for si in range(len(SEEDS)):
                rs = (1.0 - gamma) * lr_c1["raw_oofs"][si].astype(np.float64) + gamma * nn_c1["raw_oofs"][si].astype(np.float64)
                for fi in range(5):
                    vm = inner_folds[si] == fi
                    uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                    rl_c1[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
                del rs
            rc_c1 = p4.score_z12_only(f"C1_Anchor{mc}_SoftRL_92LR_08NNLR_Z12", rl_c1, y, folds, z12_tr, ref=p4.SUB6_REF)
        else:
            print("  --- Regime Specialists did not beat Bank177 on strict gate; locking clean Bank177!", flush=True)
            cols_c1 = cols_177
            nn_c1 = nn_177
            lr_c1 = lr_177
            rl_c1 = rl_177
            rc_c1 = rc_177

    models_c1 = [models_all[int(c)] for c in cols_c1]
    assert_no_blacklisted_models(models_c1)

    te_raw_c1 = (1.0 - gamma) * lr_c1["test_score"] + gamma * nn_c1["test_score"]
    te_rl_c1 = p4.to_test_nref_rl(te_raw_c1)

    # Save Config 1 OOF/Test + NN/LR raw arrays for Config 3 reuse
    np.save(SPRINT_DIR / "config1_oof_rl_f32.npy", rl_c1)
    np.save(SPRINT_DIR / "config1_test_rl_f64.npy", te_rl_c1)
    np.save(SPRINT_DIR / "config1_nn_raw_oof_f32.npy", nn_c1["raw_oofs"])
    np.save(SPRINT_DIR / "config1_nn_raw_te_f64.npy", nn_c1["test_score"])
    np.save(SPRINT_DIR / "config1_cols_champ.npy", cols_c1)

    s_fl = p4.apply_order_preserving_zone_floor(te_rl_c1, z12_te)
    p_c1 = (rankdata(s_fl, method="average") - 0.5) / float(len(s_fl))
    np.save(SPRINT_DIR / "p_sub7.npy", p_c1)

    out_csv = SUBMISSIONS_DIR / "iter_sub07_v4_tpu_lm_anchor177_z12.csv"
    notes = (
        f"R7 Config1 V4 TPU-LM Anchor ({len(cols_c1)} models: Bank174 + davut_gpt2_tpu_s2027_8ep_lse + Sov Wave6) "
        f"SoftRL(1e-3) 92LR(C=0.02)+8NNLR(C=0.01) + Z1|Z2 ONLY | OOF={rc_c1['z12_auc']:.6f} "
        f"(+{rc_c1['delta_vs_sub6']:.6f} vs R6, +{rc_c1['delta_vs_sub3']:.6f} vs R3)"
    )
    audit = write_and_validate_submission(
        out_csv, aux["test_ids"], p_c1, rc_c1["z12_auc"], notes, aux["p_sub3"], aux["p_sub6"]
    )
    _, pk = p4.get_memory_mb()
    res = {
        "stage": "config1",
        "csv_path": str(out_csv),
        "bank_size": int(len(cols_c1)),
        "admitted_beyond_bank174": [mm["name"] for mm in models_c1[174:]],
        "metrics": rc_c1,
        "regime_gate_records": reg_records,
        "sanity_diff": audit["sanity_diff"],
        "validation_sha256": audit["validation"]["sha256"],
        "peak_rss_mb": round(pk, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (SUBMISSIONS_DIR / "sprint_config1_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[CONFIG 1 READY]: {out_csv.name} | Z12 CV={rc_c1['z12_auc']:.6f} | Peak RSS={pk:.1f} MB | SHA256={audit['validation']['sha256'][:16]}...", flush=True)
    return res


def run_config2() -> dict[str, Any]:
    t0 = time.perf_counter()
    SPRINT_DIR.mkdir(parents=True, exist_ok=True)
    aux = load_aux_data()
    y, folds, z12_tr, z12_te = aux["y"], aux["folds"], aux["z12_tr"], aux["z12_te"]
    inner_folds = build_inner_folds(y)

    # Load 204-model v4 cache to test strictly clean Nov-26 candidates on top of Bank177!
    meta_v4 = json.loads((CACHE_V4_SRC / "bank_manifest.json").read_text(encoding="utf-8"))
    models_v4 = meta_v4["models"]
    m_v4 = meta_v4["n_models"]  # 204
    v4_name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_v4}

    base177_v4 = np.array(
        list(range(174))
        + [
            v4_name_to_idx["davut_gpt2_tpu_s2027_8ep_lse"],
            v4_name_to_idx["spec3w_lgb_l5_bag4"],
            v4_name_to_idx["spec3w_gated_res_mlp_bag4"],
        ],
        dtype=np.int64,
    )

    oof_v4_s1 = CACHE_V4_SRC / "oof_soft1e3_f32.bin"
    test_v4_s1 = CACHE_V4_SRC / "test_soft1e3_f32.bin"
    oof_v4_rl = CACHE_V4_SRC / "oof_rl_f32.bin"
    test_v4_nr = CACHE_V4_SRC / "test_nref_rl_f32.bin"

    print("\n=== CONFIG 2 (`Sub #8`): Gate-Check Clean Nov-26 Candidates & Fit 4-Branch Multi-Geom + Camp-Noise-Damped Hedge (10% NN_LR) ===", flush=True)
    nn_base = p4.fit_15fold_lowmem(oof_v4_s1, test_v4_s1, m_v4, base177_v4, y, inner_folds, C=0.01, nonneg=True, max_iter=5)
    lr_base = p4.fit_15fold_lowmem(oof_v4_s1, test_v4_s1, m_v4, base177_v4, y, inner_folds, C=0.02, nonneg=False, max_iter=6)

    gamma = 0.10
    rl_base = np.empty_like(lr_base["raw_oofs"])
    for si in range(len(SEEDS)):
        rs = (1.0 - gamma) * lr_base["raw_oofs"][si].astype(np.float64) + gamma * nn_base["raw_oofs"][si].astype(np.float64)
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
            rl_base[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
        del rs
    rc_base = p4.score_z12_only("C2_Base_Bank177_SoftRL_90LR_10NNLR_Z12", rl_base, y, folds, z12_tr, ref=p4.SUB6_REF)
    del rl_base
    gc.collect()

    # Screen clean Nov-26 candidates individually + as a clean pack
    cand_groups = [
        ("megayak_v18_foldavg_6", [v4_name_to_idx[n] for n in NOV26_CLEAN_CANDIDATES if n.startswith("megayak_v18_")]),
        ("davut_xgb_glm_bag", [v4_name_to_idx["davut_xgb_glm_bag"]]),
        ("alex_tabm_realmlp_2", [v4_name_to_idx["alex_tabm_fe"], v4_name_to_idx["alex_realmlp_digits"]]),
        ("PACK_nov26_clean_all9", [v4_name_to_idx[n] for n in NOV26_CLEAN_CANDIDATES]),
    ]
    cand_gate_records = []
    admitted_extra_idxs: list[int] = []
    best_pack = None

    for c_label, c_idxs in cand_groups:
        c_try = np.concatenate([base177_v4, np.array(c_idxs, dtype=np.int64)])
        m_try = len(c_try)
        th_init = np.zeros((3, 5, m_try + 1), dtype=np.float64)
        th_init[:, :, :177] = lr_base["theta"][:, :, :177]
        th_init[:, :, m_try] = lr_base["theta"][:, :, 177]
        lr_try = p4.fit_15fold_lowmem(oof_v4_s1, None, m_v4, c_try, y, inner_folds, C=0.02, nonneg=False, theta_init=th_init, max_iter=4)
        rl_tmp = np.empty_like(lr_try["raw_oofs"])
        for si in range(len(SEEDS)):
            rs = (1.0 - gamma) * lr_try["raw_oofs"][si].astype(np.float64) + gamma * nn_base["raw_oofs"][si].astype(np.float64)
            for fi in range(5):
                vm = inner_folds[si] == fi
                uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                rl_tmp[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del rs
        rc_c = p4.score_z12_only(f"GateCheck_Nov26 + {c_label}", rl_tmp, y, folds, z12_tr, ref=rc_base)
        cand_gate_records.append(rc_c)
        del rl_tmp, lr_try
        gc.collect()
        if (
            rc_c["seeds_up_vs_sub6"] == 3
            and rc_c["folds_up_vs_sub6"] >= 4
            and (rc_c["z12_auc"] - rc_base["z12_auc"]) > 2.0e-6
            and (rc_c["min_3seed"] - rc_base["min_3seed"]) > 1.5e-6
        ):
            if best_pack is None or rc_c["z12_auc"] > best_pack[2]["z12_auc"]:
                best_pack = (c_label, c_idxs, rc_c)

    if best_pack is not None:
        c_label, c_idxs, _ = best_pack
        print(f"  >>> ADMITTING clean Nov-26 arm `{c_label}` (+{len(c_idxs)} models) into Config 2 Bank!", flush=True)
        admitted_extra_idxs = list(c_idxs)
        cols_c2 = np.concatenate([base177_v4, np.array(admitted_extra_idxs, dtype=np.int64)])
        mc = len(cols_c2)
        nn_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
        nn_init[:, :, :177] = nn_base["theta"][:, :, :177]
        nn_init[:, :, mc] = nn_base["theta"][:, :, 177]
        lr_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
        lr_init[:, :, :177] = lr_base["theta"][:, :, :177]
        lr_init[:, :, mc] = lr_base["theta"][:, :, 177]
        del nn_base, lr_base
        gc.collect()
        nn_c2 = p4.fit_15fold_lowmem(oof_v4_s1, test_v4_s1, m_v4, cols_c2, y, inner_folds, C=0.01, nonneg=True, theta_init=nn_init, max_iter=4)
        lr_b1 = p4.fit_15fold_lowmem(oof_v4_s1, test_v4_s1, m_v4, cols_c2, y, inner_folds, C=0.02, nonneg=False, theta_init=lr_init, max_iter=5)
    else:
        print("  --- Clean Nov-26 candidates did not beat Bank177 on strict 3/3-seed gate; locking Bank177!", flush=True)
        cols_c2 = base177_v4
        nn_c2 = nn_base
        lr_b1 = lr_base

    models_c2 = [models_v4[int(c)] for c in cols_c2]
    assert_no_blacklisted_models(models_c2)

    # Ensure family tags for davut_gpt2_tpu_s2027_8ep_lse
    for mm in models_v4:
        if mm["name"] == "davut_gpt2_tpu_s2027_8ep_lse":
            mm["family"] = "Family_A_LM"
            mm["subfamily"] = "A2_Natural_GPT2"

    raw_nn = nn_c2["raw_oofs"]
    te_nn = nn_c2["test_score"]
    b1_theta = lr_b1["theta"].copy()

    def _save_branch(tag: str, res_lr: dict[str, Any]) -> tuple[Path, Path]:
        rl_h = np.empty_like(res_lr["raw_oofs"])
        for si in range(len(SEEDS)):
            rs = (1.0 - gamma) * res_lr["raw_oofs"][si].astype(np.float64) + gamma * raw_nn[si].astype(np.float64)
            for fi in range(5):
                vm = inner_folds[si] == fi
                uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                rl_h[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del rs
        te_h = p4.to_test_nref_rl((1.0 - gamma) * res_lr["test_score"] + gamma * te_nn)
        po = SPRINT_DIR / f"c2_branch_{tag}_oof.npy"
        pt = SPRINT_DIR / f"c2_branch_{tag}_te.npy"
        np.save(po, rl_h)
        np.save(pt, te_h)
        del rl_h, te_h
        gc.collect()
        return po, pt

    # Branch 1: SoftRL(1e-3) + 10% NN_LogReg
    b1_po, b1_pt = _save_branch("b1_softrl", lr_b1)
    del lr_b1
    gc.collect()
    rc_b1 = p4.score_z12_only("C2_B1_SoftRL1e3_90LR_10NNLR_Z12", np.load(b1_po, mmap_mode="r"), y, folds, z12_tr, ref=p4.SUB6_REF)

    # Branch 2: AsymRL(0.012, 8e-4) + 10% NN_LogReg
    lr_b2 = p4.fit_15fold_lowmem(oof_v4_rl, test_v4_nr, m_v4, cols_c2, y, inner_folds, C=0.02, nonneg=False, use_asym=True, theta_init=b1_theta, max_iter=5)
    del b1_theta
    b2_po, b2_pt = _save_branch("b2_asymrl", lr_b2)
    del lr_b2
    gc.collect()
    rc_b2 = p4.score_z12_only("C2_B2_AsymRL_90LR_10NNLR_Z12", np.load(b2_po, mmap_mode="r"), y, folds, z12_tr, ref=p4.SUB6_REF)

    must_keep = {
        v4_name_to_idx["davut_gpt2_tpu_s2027_8ep_lse"],
        v4_name_to_idx["sov_compact_lm_poe"],
        v4_name_to_idx["tabpfn35_350k"],
        v4_name_to_idx["tabiclv2_strat_ens"],
        v4_name_to_idx["tabiclv2_100k_s0"],
        v4_name_to_idx["xiffly_10_xgb_freq_block"],
        v4_name_to_idx["xiffly_01_xgb_token_plan_v0"],
    }

    # Branch 3: Pruned(r < 0.998) + 10% NN_LogReg
    cols_pr998 = p4.select_pruned_strided_lowmem(oof_v4_s1, m_v4, cols_c2, models_v4, must_keep, corr_threshold=0.998, protect_minority_fams=False)
    lr_b3 = p4.fit_15fold_lowmem(oof_v4_s1, test_v4_s1, m_v4, cols_pr998, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
    b3_po, b3_pt = _save_branch("b3_pr998", lr_b3)
    del lr_b3
    gc.collect()
    rc_b3 = p4.score_z12_only(f"C2_B3_Pruned{len(cols_pr998)}_r0.998_90LR_10NNLR_Z12", np.load(b3_po, mmap_mode="r"), y, folds, z12_tr, ref=p4.SUB6_REF)

    # Branch 4: Pruned(r < 0.995) Camp-Noise-Damping + 10% NN_LogReg
    cols_pr995 = p4.select_pruned_strided_lowmem(oof_v4_s1, m_v4, cols_c2, models_v4, must_keep, corr_threshold=0.995, protect_minority_fams=True)
    lr_b4 = p4.fit_15fold_lowmem(oof_v4_s1, test_v4_s1, m_v4, cols_pr995, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
    b4_po, b4_pt = _save_branch("b4_pr995", lr_b4)
    del lr_b4
    gc.collect()
    rc_b4 = p4.score_z12_only(f"C2_B4_CampPruned{len(cols_pr995)}_r0.995_90LR_10NNLR_Z12", np.load(b4_po, mmap_mode="r"), y, folds, z12_tr, ref=p4.SUB6_REF)

    # Save NN_LogReg raw arrays & cols for Config 3 reuse
    np.save(SPRINT_DIR / "config2_nn_raw_oof_f32.npy", raw_nn)
    np.save(SPRINT_DIR / "config2_nn_raw_te_f64.npy", te_nn)
    np.save(SPRINT_DIR / "config2_cols_v4.npy", cols_c2)
    del nn_c2, raw_nn, te_nn
    gc.collect()

    # Exact Multi-Geometry Blend: 35% SoftRL + 30% AsymRL + 20% Pruned(r<0.998) + 15% Pruned(r<0.995)
    b1_mm = np.load(b1_po, mmap_mode="r")
    b2_mm = np.load(b2_po, mmap_mode="r")
    b3_mm = np.load(b3_po, mmap_mode="r")
    b4_mm = np.load(b4_po, mmap_mode="r")
    oof_c2 = (
        np.float32(0.35) * b1_mm
        + np.float32(0.30) * b2_mm
        + np.float32(0.20) * b3_mm
        + np.float32(0.15) * b4_mm
    ).astype(np.float32)
    te_c2 = (
        0.35 * np.load(b1_pt)
        + 0.30 * np.load(b2_pt)
        + 0.20 * np.load(b3_pt)
        + 0.15 * np.load(b4_pt)
    )
    del b1_mm, b2_mm, b3_mm, b4_mm
    gc.collect()

    rc_c2 = p4.score_z12_only("C2_MultiGeom_35Soft_30Asym_20Pr998_15Pr995_10NN_Z12", oof_c2, y, folds, z12_tr, ref=p4.SUB6_REF)
    np.save(SPRINT_DIR / "config2_oof_rl_f32.npy", oof_c2)
    np.save(SPRINT_DIR / "config2_test_rl_f64.npy", te_c2)

    s_fl = p4.apply_order_preserving_zone_floor(te_c2, z12_te)
    p_c2 = (rankdata(s_fl, method="average") - 0.5) / float(len(s_fl))
    np.save(SPRINT_DIR / "p_sub8.npy", p_c2)

    p_sub7 = np.load(SPRINT_DIR / "p_sub7.npy") if (SPRINT_DIR / "p_sub7.npy").is_file() else None
    out_csv = SUBMISSIONS_DIR / "iter_sub08_v4_multigeom_campdamp_z12.csv"
    notes = (
        f"R8 Config2 V4 MultiGeom+CampDamp ({len(cols_c2)} models: 35Soft+30Asym+20Pr998[{len(cols_pr998)}]+15Pr995[{len(cols_pr995)}], "
        f"10% NN_LR Hedge) + Z1|Z2 ONLY | OOF={rc_c2['z12_auc']:.6f} (+{rc_c2['delta_vs_sub6']:.6f} vs R6)"
    )
    audit = write_and_validate_submission(
        out_csv,
        aux["test_ids"],
        p_c2,
        rc_c2["z12_auc"],
        notes,
        aux["p_sub3"],
        aux["p_sub6"],
        p_extra_ref=("sub7", p_sub7) if p_sub7 is not None else None,
    )
    _, pk = p4.get_memory_mb()
    res = {
        "stage": "config2",
        "csv_path": str(out_csv),
        "bank_size": int(len(cols_c2)),
        "admitted_beyond_bank174": [mm["name"] for mm in models_c2[174:]],
        "pruned_r998_size": int(len(cols_pr998)),
        "pruned_r995_size": int(len(cols_pr995)),
        "metrics": rc_c2,
        "branch_metrics": [rc_b1, rc_b2, rc_b3, rc_b4],
        "nov26_gate_records": cand_gate_records,
        "sanity_diff": audit["sanity_diff"],
        "validation_sha256": audit["validation"]["sha256"],
        "peak_rss_mb": round(pk, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (SUBMISSIONS_DIR / "sprint_config2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[CONFIG 2 READY]: {out_csv.name} | Z12 CV={rc_c2['z12_auc']:.6f} | Peak RSS={pk:.1f} MB | SHA256={audit['validation']['sha256'][:16]}...", flush=True)
    return res


def run_config3(base_choice: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    aux = load_aux_data()
    y, folds, z12_tr, z3_tr, z12_te, z3_te = (
        aux["y"], aux["folds"], aux["z12_tr"], aux["z3_tr"], aux["z12_te"], aux["z3_te"]
    )
    inner_folds = build_inner_folds(y)

    if base_choice == "config1":
        base_oof = np.load(SPRINT_DIR / "config1_oof_rl_f32.npy")
        base_te = np.load(SPRINT_DIR / "config1_test_rl_f64.npy")
        nn_oof = np.load(SPRINT_DIR / "config1_nn_raw_oof_f32.npy")
        nn_te = np.load(SPRINT_DIR / "config1_nn_raw_te_f64.npy")
        cols_base = np.load(SPRINT_DIR / "config1_cols_champ.npy")
        cache_dir = CACHE_CHAMP
        meta = json.loads((CACHE_CHAMP / "bank_manifest.json").read_text(encoding="utf-8"))
        base_res = json.loads((SUBMISSIONS_DIR / "sprint_config1_results.json").read_text(encoding="utf-8"))
    elif base_choice == "config2":
        base_oof = np.load(SPRINT_DIR / "config2_oof_rl_f32.npy")
        base_te = np.load(SPRINT_DIR / "config2_test_rl_f64.npy")
        nn_oof = np.load(SPRINT_DIR / "config2_nn_raw_oof_f32.npy")
        nn_te = np.load(SPRINT_DIR / "config2_nn_raw_te_f64.npy")
        cols_base = np.load(SPRINT_DIR / "config2_cols_v4.npy")
        cache_dir = CACHE_V4_SRC
        meta = json.loads((CACHE_V4_SRC / "bank_manifest.json").read_text(encoding="utf-8"))
        base_res = json.loads((SUBMISSIONS_DIR / "sprint_config2_results.json").read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Invalid --base {base_choice}; expected 'config1' or 'config2'")

    models_all = meta["models"]
    m_tot = meta["n_models"]
    for mm in models_all:
        if mm["name"] == "davut_gpt2_tpu_s2027_8ep_lse":
            mm["family"] = "Family_A_LM"
            mm["subfamily"] = "A2_Natural_GPT2"
    models_base = [models_all[int(c)] for c in cols_base]
    assert_no_blacklisted_models(models_base)

    ref_base = base_res["metrics"]
    print(f"\n=== CONFIG 3 (`Sub #9`): Building on winning base `{base_choice}` (CV={ref_base['z12_auc']:.6f}, {len(cols_base)} models) ===", flush=True)

    # Normalize NN_LogReg to inner-fold rank-logit so we can test Conservative High-Hedge cleanly
    nn_rl_oof = np.empty_like(nn_oof)
    for si in range(len(SEEDS)):
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(nn_oof[si, vm], method="average") - 0.5) / float(np.sum(vm))
            nn_rl_oof[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
    nn_rl_te = p4.to_test_nref_rl(nn_te)
    del nn_oof, nn_te
    gc.collect()

    # Compute 5-Family Empirical-Bayes Calibrated MoE OR-Gate Fusion on winning base
    print("  [1/2] Computing 5-Family Empirical-Bayes Calibrated MoE OR-Gate Fusion (<230 MB RAM)...", flush=True)
    moe_oof, moe_te = compute_moe_5fam_lowmem(
        cache_dir / "oof_soft1e3_f32.bin",
        cache_dir / "test_soft1e3_f32.bin",
        m_tot,
        cols_base,
        models_base,
        y,
        inner_folds,
    )

    # Compute base Z12 test probs for strict max |p - p_z12| < 0.02 verification
    s_base_z12 = p4.apply_order_preserving_zone_floor(base_te, z12_te)
    p_base_z12 = (rankdata(s_base_z12, method="average") - 0.5) / float(len(s_base_z12))

    candidates: list[tuple[str, np.ndarray, np.ndarray, float]] = [
        ("C3A_Base_Plus_BoundedSafeZ3_0.014", base_oof, base_te, 0.014),
        (
            "C3B_HighHedge_92Base_08NNLR_BoundedSafeZ3_0.014",
            (np.float32(0.92) * base_oof + np.float32(0.08) * nn_rl_oof).astype(np.float32),
            0.92 * base_te + 0.08 * nn_rl_te,
            0.014,
        ),
        (
            "C3C_94Base_06EmpBayesMoE_Z12Only",
            (np.float32(0.94) * base_oof + np.float32(0.06) * moe_oof).astype(np.float32),
            0.94 * base_te + 0.06 * moe_te,
            0.0,
        ),
        (
            "C3D_94Base_06EmpBayesMoE_BoundedSafeZ3_0.014",
            (np.float32(0.94) * base_oof + np.float32(0.06) * moe_oof).astype(np.float32),
            0.94 * base_te + 0.06 * moe_te,
            0.014,
        ),
        (
            "C3E_88Base_06MoE_06NNLR_BoundedSafeZ3_0.014",
            (np.float32(0.88) * base_oof + np.float32(0.06) * moe_oof + np.float32(0.06) * nn_rl_oof).astype(np.float32),
            0.88 * base_te + 0.06 * moe_te + 0.06 * nn_rl_te,
            0.014,
        ),
    ]

    print("  [2/2] Evaluating Config 3 variants on Nested 3-Seed CV + Test Safe-Z3 Bound (<0.02)...", flush=True)
    records = []
    best_cand = None
    for cname, coof, cte, z3_shift in candidates:
        rc = score_with_bounded_safe_z3(cname, coof, y, folds, z12_tr, z3_tr, max_shift=z3_shift, ref=ref_base)
        p_te, dp_te_z12 = apply_bounded_safe_z3(cte, z12_te, z3_te, max_shift=z3_shift)
        dp_vs_base_z12 = float(np.max(np.abs(p_te - p_base_z12)))
        rc["max_dp_vs_own_z12_test"] = round(dp_te_z12, 6)
        rc["max_dp_vs_base_z12_test"] = round(dp_vs_base_z12, 6)
        rc["z3_shift"] = z3_shift
        print(f"      -> test max|p - p_own_z12|={dp_te_z12:.5f} | max|p - p_base_z12|={dp_vs_base_z12:.5f}", flush=True)
        records.append(rc)

        # Enforce strict Safe-Z3 constraint (< 0.02 vs own z12)
        if z3_shift > 0.0 and dp_te_z12 >= 0.02:
            continue
        key = (round(rc["z12_auc"], 6), round(rc["min_3seed"], 6), rc["folds_up_vs_ref"])
        if best_cand is None or key > best_cand[0]:
            best_cand = (key, rc, p_te)

    assert best_cand is not None, "No Config 3 variant passed safety constraints!"
    _, best_rc, best_probs = best_cand

    p_sub7 = np.load(SPRINT_DIR / "p_sub7.npy") if (SPRINT_DIR / "p_sub7.npy").is_file() else None
    p_sub8 = np.load(SPRINT_DIR / "p_sub8.npy") if (SPRINT_DIR / "p_sub8.npy").is_file() else None
    out_csv = SUBMISSIONS_DIR / "iter_sub09_v4_pruned_nn_pure_hedge_z123safe.csv"
    notes = (
        f"R9 Config3 {best_rc['name']} (base={base_choice}, {len(cols_base)} models, "
        f"max_dp_z12={best_rc['max_dp_vs_own_z12_test']:.5f}) | OOF={best_rc['z12_auc']:.6f} "
        f"(dBase={best_rc['delta_vs_ref']:+.6f}, dR6={best_rc['delta_vs_sub6']:+.6f})"
    )
    audit = write_and_validate_submission(
        out_csv,
        aux["test_ids"],
        best_probs,
        best_rc["z12_auc"],
        notes,
        aux["p_sub3"],
        aux["p_sub6"],
        p_extra_ref=("sub8", p_sub8) if p_sub8 is not None else (("sub7", p_sub7) if p_sub7 is not None else None),
    )
    _, pk = p4.get_memory_mb()
    res = {
        "stage": "config3",
        "base_choice": base_choice,
        "csv_path": str(out_csv),
        "winner": best_rc,
        "all_candidates": records,
        "sanity_diff": audit["sanity_diff"],
        "validation_sha256": audit["validation"]["sha256"],
        "peak_rss_mb": round(pk, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (SUBMISSIONS_DIR / "sprint_config3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[CONFIG 3 READY]: {out_csv.name} | Winner={best_rc['name']} | CV={best_rc['z12_auc']:.6f} | Peak RSS={pk:.1f} MB", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Final-Day 3-Config Rapid Sprint")
    parser.add_argument("--stage", required=True, choices=["config1", "config2", "config3"])
    parser.add_argument("--base", default="config2", choices=["config1", "config2"])
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args()

    if args.stage == "config1":
        run_config1(skip_gate=args.skip_gate)
    elif args.stage == "config2":
        run_config2()
    elif args.stage == "config3":
        run_config3(args.base)


if __name__ == "__main__":
    main()
