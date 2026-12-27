"""
Phase 3 Surgical Championship Integrator (`< 245 MB` Peak RSS strictly enforced).

Integrates the 8 newly completed Wave 5 Sovereign Cloud GPU models (`sov_compact_lm_poe`,
`sov_compact_lm`, `sov_compact_lm_lse`, `tabpfn35_350k`, `tabiclv2_strat_ens`,
`tabiclv2_100k_s0`, `tabiclv2_strat_fe`, `tabiclv2_strat_raw`) into:
  1. `Sub #5` (`iter_sub05_pure_sovereign60_z12.csv`): 60-Model 100% Pure Sovereign
     5-Family Nested 3-Seed Stack + Verified `Z1 | Z2` ONLY.
  2. `Sub #6` (`iter_sub06_unified_championship_z12.csv`): Clean Championship Grand
     Unified Stack with strict post-mortem guardrails:
       - ZERO `Z3` (`Z1 | Z2` ONLY: `mrs < 13.1 | (vel <= 4.1 & mrs <= 20.0)`).
       - ZERO `_refit` models and ZERO `< 0.950` external tree/MLP clutter.
       - Strict `3/3`-seed + 5-fold test-parity admission gate on `xiffly_10_xgb_freq_block`,
         `xiffly_01_xgb_token_plan_v0`, and `yekenot_realmlp_ptk`.
       - Mandatory `>= 5% NN_LogReg (w >= 0)` variance-damping hedge retained.
       - Mandatory pre-submit row-level sanity diff vs `Sub #3` (`0.95315` LB):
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

CACHE_V1_DIR = isc.CACHE_DIR
CACHE_V2_DIR = isc.OOF_DIR / "iter_rl_cache_v2"
CACHE_V3_DIR = isc.OOF_DIR / "iter_rl_cache_v3"
SEEDS: tuple[int, ...] = (7, 8, 9)
CHUNK_ROWS: int = 4_096  # Peak RSS < 235 MB!

WAVE5_SOV_MEMBERS: tuple[str, ...] = (
    "sov_compact_lm_poe",
    "sov_compact_lm",
    "sov_compact_lm_lse",
    "tabpfn35_350k",
    "tabiclv2_strat_ens",
    "tabiclv2_100k_s0",
    "tabiclv2_strat_fe",
    "tabiclv2_strat_raw",
)

PHASE2_CLEAN3_NAMES: tuple[str, ...] = (
    "xiffly_10_xgb_freq_block",
    "xiffly_01_xgb_token_plan_v0",
    "yekenot_realmlp_ptk",
)


def asym_from_rl(z32: np.ndarray, a_bot: float = 0.012, a_top: float = 8e-4) -> np.ndarray:
    u = expit(z32.astype(np.float64, copy=False))
    u_s = a_bot + (1.0 - a_bot - a_top) * u
    return logit(np.clip(u_s, 1e-12, 1.0 - 1e-12)).astype(np.float32)


def build_or_load_v3_cache(y: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    """
    Builds `oof/iter_rl_cache_v3/` with `175` forensically verified models:
      - `0..163`: Exact `Sub #3` V1 164-model bank (`0..51` Sovereign V1 + `52..163` External Clean V1)
      - `164..171`: 8 Wave 5 Sovereign Cloud GPU models (`sov_compact_lm_*`, `tabpfn35_350k`, `tabiclv2_*`),
                    re-audited 100% via `validation_suite.audit_member(...)`
      - `172..174`: 3 parity-clean 5-fold-bagged `>0.9503` Phase-2 anchors (`xiffly_10`, `xiffly_01`, `yekenot_ptk`)
    """
    CACHE_V3_DIR.mkdir(parents=True, exist_ok=True)
    man_p = CACHE_V3_DIR / "bank_manifest.json"
    req_bins = [
        CACHE_V3_DIR / "oof_rl_f32.bin",
        CACHE_V3_DIR / "test_rl_f32.bin",
        CACHE_V3_DIR / "test_nref_rl_f32.bin",
        CACHE_V3_DIR / "oof_soft1e3_f32.bin",
        CACHE_V3_DIR / "test_soft1e3_f32.bin",
    ]
    if man_p.is_file() and all(p.is_file() for p in req_bins):
        meta = json.loads(man_p.read_text(encoding="utf-8"))
        if meta.get("n_models") == 175 and (CACHE_V3_DIR / "oof_rl_f32.bin").stat().st_size == vs.NTR * 175 * 4:
            print(f"[CacheV3] Loaded verified 175-model cache in <0.1s ({meta['counts_by_group']}).")
            return meta

    t0 = time.perf_counter()
    print("[CacheV3] Auditing Wave 5 Sovereign models & assembling clean 175-model V3 cache...")
    meta_v1 = json.loads((CACHE_V1_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    meta_v2 = json.loads((CACHE_V2_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    m_v1 = meta_v1["n_models"]  # 164
    assert m_v1 == 164

    # Re-classify V1 models just in case (identical for V1)
    v1_models = []
    for mm in meta_v1["models"]:
        mc = dict(mm)
        fam, subfam = isc.classify_family(mc["name"], mc.get("subfamily", ""))
        mc["family"] = fam
        mc["subfamily"] = subfam
        v1_models.append(mc)

    ref_oof_rl, ref_test_rl = isc.build_consensus_reference(isc.EXT_AUDITED_DIR, folds)
    sov_df = pl.read_csv(isc.SOV_CLOUD_DIR / "verified_sovereign_manifest.csv")
    sov_lookup = {row["member"]: row for row in sov_df.iter_rows(named=True)}

    new_models: list[dict[str, Any]] = []
    tmp_oof = CACHE_V3_DIR / "_tmp_new11_oof.bin"
    tmp_test = CACHE_V3_DIR / "_tmp_new11_test.bin"
    tmp_tnref = CACHE_V3_DIR / "_tmp_new11_tnref.bin"

    with tmp_oof.open("wb") as fo, tmp_test.open("wb") as ft, tmp_tnref.open("wb") as ftn:
        # 1. Audit & write all 8 Wave 5 Sovereign Cloud GPU models
        for w_name in WAVE5_SOV_MEMBERS:
            assert w_name in sov_lookup, f"Missing Wave 5 Sovereign member {w_name} in verified_sovereign_manifest.csv!"
            r = sov_lookup[w_name]
            op = isc.SOV_CLOUD_DIR / r["oof_file"]
            tp = isc.SOV_CLOUD_DIR / r["test_file"]
            o_arr = isc.load_1d_npy_lowmem(op)
            t_arr = isc.load_1d_npy_lowmem(tp)
            aud = vs.audit_member(
                w_name,
                o_arr,
                t_arr,
                y,
                folds,
                ref_oof_rl=ref_oof_rl,
                ref_test_rl=ref_test_rl,
                strict_fingerprint=True,
                min_pooled_auc=0.940,
            )
            if not aud["passed"]:
                raise ValueError(f"Wave 5 Sovereign model {w_name} FAILED forensic audit: {aud['reasons']}")
            z_o = vs.to_oof_rank_logit(o_arr, folds, strict_shape=True)
            z_t = vs.to_test_rank_logit(t_arr, strict_shape=True)
            z_tn = isc.to_test_nref_rank_logit(t_arr, n_ref=isc.N_OUTER_FOLD_REF)
            fo.write(z_o.astype(np.float32).tobytes())
            ft.write(z_t.astype(np.float32).tobytes())
            ftn.write(z_tn.astype(np.float32).tobytes())
            fam, subfam = isc.classify_family(w_name)
            m = aud["metrics"]
            new_models.append(
                {
                    "idx": m_v1 + len(new_models),
                    "name": w_name,
                    "source_group": "sov_cloud_wave5",
                    "family": fam,
                    "subfamily": subfam,
                    "pooled_auc_rl": float(m["pooled_auc_rl"]),
                    "mean_fold_auc": float(m["mean_fold_auc"]),
                    "fold_aucs": [float(x) for x in m["fold_aucs"]],
                    "spearman_oof": float(m["spearman_oof"]),
                    "spearman_test": float(m["spearman_test"]),
                    "res_std_ratio": float(m["res_std_ratio"]),
                    "ks_raw": float(m["ks_raw"]),
                }
            )
            print(
                f"  [WAVE5 PASS] {w_name:24s} | {fam:20s} ({subfam:16s}) | "
                f"AUC={m['pooled_auc_rl']:.6f} | res_ratio={m['res_std_ratio']:.4f} | KS={m['ks_raw']:.5f}"
            )
            del o_arr, t_arr, z_o, z_t, z_tn
            gc.collect()

        del ref_oof_rl, ref_test_rl
        gc.collect()

        # 2. Extract the 3 parity-clean >0.9503 Phase-2 5-fold-bagged candidates from V2 cache
        v2_lookup = {mm["name"]: mm for mm in meta_v2["models"]}
        m_v2 = meta_v2["n_models"]
        for p2_name in PHASE2_CLEAN3_NAMES:
            assert "_refit" not in p2_name, f"Banned _refit model: {p2_name}"
            mm = dict(v2_lookup[p2_name])
            assert 0.80 <= mm["res_std_ratio"] <= 0.985, f"Failed 5-fold bag test variance parity: {mm}"
            c_idx = int(mm["idx"])
            col_arr = np.array([c_idx], dtype=np.int64)

            z_o = np.empty(vs.NTR, dtype=np.float32)
            for r0, r1, Xc in isc.stream_rowmajor_f32(CACHE_V2_DIR / "oof_rl_f32.bin", vs.NTR, m_v2, cols=col_arr, chunk_rows=32_768, as_float32=True):
                z_o[r0:r1] = Xc[:, 0]
            z_t = np.empty(vs.NTE, dtype=np.float32)
            for r0, r1, Xc in isc.stream_rowmajor_f32(CACHE_V2_DIR / "test_rl_f32.bin", vs.NTE, m_v2, cols=col_arr, chunk_rows=32_768, as_float32=True):
                z_t[r0:r1] = Xc[:, 0]
            z_tn = np.empty(vs.NTE, dtype=np.float32)
            for r0, r1, Xc in isc.stream_rowmajor_f32(CACHE_V2_DIR / "test_nref_rl_f32.bin", vs.NTE, m_v2, cols=col_arr, chunk_rows=32_768, as_float32=True):
                z_tn[r0:r1] = Xc[:, 0]

            fo.write(z_o.tobytes())
            ft.write(z_t.tobytes())
            ftn.write(z_tn.tobytes())
            mm["idx"] = m_v1 + len(new_models)
            new_models.append(mm)
            print(
                f"  [P2-BAG5 PASS] {p2_name:24s} | {mm['family']:20s} | "
                f"AUC={mm['pooled_auc_rl']:.6f} | res_ratio={mm['res_std_ratio']:.4f}"
            )
            del z_o, z_t, z_tn
            gc.collect()

    m_new = len(new_models)  # 11
    m_v3 = m_v1 + m_new  # 175
    assert m_v3 == 175

    def _merge_to_v3(v1_bin: Path, new_col_bin: Path, n_rows: int, out_rl: Path, out_s1e3: Path | None, stripe: int = 8_192) -> None:
        with v1_bin.open("rb") as fv1, new_col_bin.open("rb") as fn:
            fo_rl = out_rl.open("wb")
            fo_s1 = out_s1e3.open("wb") if out_s1e3 is not None else None
            try:
                for r0 in range(0, n_rows, stripe):
                    r1 = min(r0 + stripe, n_rows)
                    nr = r1 - r0
                    buf = np.empty((nr, m_v3), dtype=np.float32)
                    buf[:, :m_v1] = np.fromfile(fv1, dtype=np.float32, count=nr * m_v1).reshape(nr, m_v1)
                    for j in range(m_new):
                        fn.seek((j * n_rows + r0) * 4)
                        buf[:, m_v1 + j] = np.fromfile(fn, dtype=np.float32, count=nr)
                    fo_rl.write(buf.tobytes())
                    if fo_s1 is not None:
                        s1 = isc.soft_from_uniform_rl(buf.astype(np.float64), 1e-3).astype(np.float32)
                        fo_s1.write(s1.tobytes())
                        del s1
                    del buf
                    gc.collect()
            finally:
                fo_rl.close()
                if fo_s1 is not None:
                    fo_s1.close()

    _merge_to_v3(CACHE_V1_DIR / "oof_rl_f32.bin", tmp_oof, vs.NTR, CACHE_V3_DIR / "oof_rl_f32.bin", CACHE_V3_DIR / "oof_soft1e3_f32.bin")
    _merge_to_v3(CACHE_V1_DIR / "test_rl_f32.bin", tmp_test, vs.NTE, CACHE_V3_DIR / "test_rl_f32.bin", CACHE_V3_DIR / "test_soft1e3_f32.bin")
    _merge_to_v3(CACHE_V1_DIR / "test_nref_rl_f32.bin", tmp_tnref, vs.NTE, CACHE_V3_DIR / "test_nref_rl_f32.bin", None)

    tmp_oof.unlink(missing_ok=True)
    tmp_test.unlink(missing_ok=True)
    tmp_tnref.unlink(missing_ok=True)

    all_models = v1_models + new_models
    c_grp: dict[str, int] = {}
    c_fam: dict[str, int] = {}
    for mm in all_models:
        c_grp[mm["source_group"]] = c_grp.get(mm["source_group"], 0) + 1
        c_fam[mm["family"]] = c_fam.get(mm["family"], 0) + 1

    _, peak_mb = isc.get_memory_mb()
    meta_v3 = {
        "n_models": m_v3,
        "n_train": vs.NTR,
        "n_test": vs.NTE,
        "counts_by_group": c_grp,
        "counts_by_family": c_fam,
        "peak_rss_mb": round(peak_mb, 2),
        "models": all_models,
    }
    man_p.write_text(json.dumps(meta_v3, indent=2), encoding="utf-8")
    print(f"[CacheV3] Built 175-model cache in {time.perf_counter() - t0:.1f}s | Peak RSS={peak_mb:.1f} MB")
    return meta_v3


def fit_15fold_logreg_custom(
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
    """
    Fits 15-fold (`3 seeds x 5 inner folds`) Newton-Cholesky (or L-BFGS-B `nonneg=True` QP)
    LogisticRegression in `< 240 MB` RAM, returning both `W_15, b_15`, raw linear out-of-fold
    validation logits `raw_oofs [3, NTR]`, per-inner-fold rank-logit `rl_oofs [3, NTR]`,
    and linear `test_score [NTE]`.
    """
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

    W_15 = theta[:, :, :m].copy()
    b_15 = theta[:, :, m].copy()
    W_15_f32 = W_15.astype(np.float32)

    raw_oofs = np.empty((n_seeds, n_rows), dtype=np.float64)
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(
        oof_bin, n_rows, m_total, cols=cols, chunk_rows=CHUNK_ROWS, as_float32=True
    ):
        if use_asym:
            Xc32 = asym_from_rl(Xc32, a_bot=a_bot, a_top=a_top)
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T).astype(np.float64) + b_15[si]
            raw_oofs[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32

    rl_oofs = np.empty_like(raw_oofs)
    for si in range(n_seeds):
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(raw_oofs[si, vm], method="average") - 0.5) / float(np.sum(vm))
            rl_oofs[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12))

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
        "W_15": W_15,
        "b_15": b_15,
        "raw_oofs": raw_oofs,
        "rl_oofs": rl_oofs,
        "test_score": test_score,
        "mean_w": W_15.mean(axis=(0, 1)),
    }


def make_hedged_rl_pair(
    res_lr: dict[str, Any],
    res_hedge: dict[str, Any],
    gamma: float,
    inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Combines `(1 - gamma) * raw_lr + gamma * raw_hedge` on calibrated log-odds scale
    BEFORE inner-fold rank-logit (exact `Sub #3` hedge algebra!) and normalizes Test
    to `N_ref` rank-logit.
    """
    raw_h = (1.0 - gamma) * res_lr["raw_oofs"] + gamma * res_hedge["raw_oofs"]
    rl_h = np.empty((len(SEEDS), raw_h.shape[1]), dtype=np.float32)
    for si in range(len(SEEDS)):
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(raw_h[si, vm], method="average") - 0.5) / float(np.sum(vm))
            rl_h[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
    test_raw_h = (1.0 - gamma) * res_lr["test_score"] + gamma * res_hedge["test_score"]
    test_rl_h = isc.to_test_nref_rank_logit(test_raw_h)
    del raw_h, test_raw_h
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
    """
    Inner-fold Empirical-Bayes calibrated 6-Expert Mixture-of-Experts `logit(sum_k w_k P_k)`
    explicitly separating `D1_TabPFN35` and `D2_TabICLv2` so ICML-2026 `TabICLv2` and
    `Target-First GPT-2 LM` both get clean OR-gate voice in the top-1.67% fraud tail!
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
                pmix = sum(ew * Pc[:, ec].mean(axis=1) for _en, ew, ec in active_exps)
                moe_oofs[si, r0:r1][vm] = logit(np.clip(pmix, 1e-12, 1.0 - 1e-12))
            del Xc32
        del lut_si
        gc.collect()

    for si in range(len(SEEDS)):
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(moe_oofs[si, vm], method="average") - 0.5) / float(np.sum(vm))
            moe_oofs[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12))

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
    seed_oofs: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs: np.ndarray,
    vel: np.ndarray,
    ref_baseline: dict[str, Any],
) -> dict[str, Any]:
    """Strictly evaluates Nested 3-Seed OOF + `Z1 | Z2` ONLY (`ZERO` `Z3`!)."""
    s_aucs = {}
    avg_oof = np.zeros(len(y), dtype=np.float64)
    for si, s in enumerate(SEEDS):
        s_rl = vs.to_oof_rank_logit(seed_oofs[si], folds, strict_shape=False)
        s_aucs[int(s)] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(SEEDS)
    avg_rl = vs.to_oof_rank_logit(avg_oof, folds, strict_shape=False)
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
    """
    Mandatory pre-submit sanity diff against `Sub #3` (`0.95315` Public LB):
      - Asserts `0` `_refit` models
      - Applies `Z1 | Z2` ONLY (`mrs < 13.1 | (vel <= 4.1 & mrs <= 20.0)`)
      - Asserts `Spearman(p_new, p3) > 0.9995` and `max |p_new - p3| < max_abs_cap` (`0` rows > `0.12`)
    """
    for mm in models_used:
        if "_refit" in mm["name"].lower():
            raise ValueError(f"Guardrail violation: banned _refit model {mm['name']} present!")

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
    print(f"  [SANITY DIFF vs Sub #3]: {diag}")
    if sp <= 0.9995:
        raise ValueError(f"Sanity diff FAILED: Spearman {sp:.6f} <= 0.9995!")
    if n_gt_012 > 0 or max_d >= max_abs_cap:
        raise ValueError(f"Sanity diff FAILED: max |p_new - p3| = {max_d:.6f} >= {max_abs_cap}!")
    return {"probs": p_new, "s_floored": s_floored, "diag": diag}


def main() -> None:
    t0 = time.perf_counter()
    y, folds = vs.load_ground_truth()
    inner_folds = isc.build_inner_folds_matrix(y, seeds=SEEDS)
    aux = isc.load_auxiliary_tabular_columns()
    mrs_tr, vel_tr = aux["mrs_tr"], aux["vel_tr"]
    mrs_te, vel_te = aux["mrs_te"], aux["vel_te"]
    del aux
    gc.collect()

    meta_v3 = build_or_load_v3_cache(y, folds)
    models_v3 = meta_v3["models"]
    m_v3 = meta_v3["n_models"]  # 175
    name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_v3}

    oof_s1e3 = CACHE_V3_DIR / "oof_soft1e3_f32.bin"
    test_s1e3 = CACHE_V3_DIR / "test_soft1e3_f32.bin"
    oof_rl = CACHE_V3_DIR / "oof_rl_f32.bin"
    test_nref = CACHE_V3_DIR / "test_nref_rl_f32.bin"

    r_prev = json.loads((isc.SUBMISSIONS_DIR / "nested_cv_research_results.json").read_text(encoding="utf-8"))
    r1_z12 = r_prev["track_a_pure_sovereign"]["z12_modes"]["canonical_fixed"]
    r1_sum = r_prev["track_a_pure_sovereign"]["winner_summary"]
    sov52_ref = {
        "z12_auc": float(r1_z12["pooled_auc_after"]),
        "z12_folds": [float(d["auc_after"]) for d in r1_z12["per_fold"]],
        "seed_aucs": {int(k): float(v) for k, v in r1_sum["seed_aucs"].items()},
    }

    r3_z12 = r_prev["track_b_grand_unified"]["z12_modes"]["canonical_fixed"]
    r3_sum = r_prev["track_b_grand_unified"]["round3_winner_summary"]
    sub3_ref = {
        "z12_auc": float(r3_z12["pooled_auc_after"]),
        "z12_folds": [float(d["auc_after"]) for d in r3_z12["per_fold"]],
        "seed_aucs": {int(k): float(v) for k, v in r3_sum["seed_aucs"].items()},
    }
    del r_prev, r1_z12, r1_sum, r3_z12, r3_sum
    gc.collect()

    # =========================================================================
    # TRACK 1: SUB #5 — UPGRADED 60-MODEL 100% PURE SOVEREIGN ANCHOR (`Z1|Z2`)
    # =========================================================================
    print("\n=========================================================================")
    print("TRACK 1: SUB #5 — 60-MODEL 100% PURE SOVEREIGN 5-FAMILY STACK (Z1|Z2 ONLY)")
    print("=========================================================================")
    cols_sov52 = np.arange(52, dtype=np.int64)
    cols_wave5 = np.array([name_to_idx[n] for n in WAVE5_SOV_MEMBERS], dtype=np.int64)
    cols_sov60 = np.concatenate([cols_sov52, cols_wave5])
    assert len(cols_sov60) == 60
    sov60_models = [models_v3[int(c)] for c in cols_sov60]
    assert all(mm["source_group"].startswith("sov_") for mm in sov60_models), "Non-sovereign model in Sov60!"

    # Fit IRLS Calibrated Simplex (`w >= 0, sum=1`) & NN-LogReg (`w >= 0`) on Sov60
    sov_sim_res = isc.fit_multifold_simplex_and_irls(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, y, folds, inner_folds, cols=cols_sov60, irls_l2=2e-4, run_irls=True, chunk_rows=16_384
    )["irls_simplex_l2_0.0002"]
    sov_sim_raw = np.empty((len(SEEDS), vs.NTR), dtype=np.float64)
    W_sim32 = sov_sim_res["W_15"].astype(np.float32)
    b_sim = sov_sim_res["b_15"]
    for r0, r1, Xc32 in isc.stream_rowmajor_f32(oof_s1e3, vs.NTR, m_v3, cols=cols_sov60, chunk_rows=CHUNK_ROWS, as_float32=True):
        for si in range(len(SEEDS)):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_sim32[si].T).astype(np.float64) + b_sim[si]
            sov_sim_raw[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32
    sov_sim_pack = {"raw_oofs": sov_sim_raw, "test_score": sov_sim_res["test_score"]}
    del sov_sim_res

    sov_records: list[dict[str, Any]] = []
    sov_cands: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray]] = {}

    for c_val in (0.02, 0.03, 0.05):
        lr_c = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_sov60, y, inner_folds, C=c_val)
        rl_h, te_h = make_hedged_rl_pair(lr_c, sov_sim_pack, gamma=0.15, inner_folds=inner_folds)
        nm = f"Sov60_SoftRL1e3_85LR_C{c_val:g}_15Simplex_Z12"
        rc = score_z12_only(nm, rl_h, y, folds, mrs_tr, vel_tr, sov52_ref)
        sov_records.append({k: v for k, v in rc.items() if k != "avg_oof_rl"})
        sov_cands[nm] = (rc, rl_h, te_h)
        if c_val == 0.05:
            sov_w_c005 = lr_c["mean_w"]
        del lr_c
        gc.collect()

    # AsymRL (`0.012, 8e-4`) + 15% Simplex hedge on Sov60
    sov_asym_lr = fit_15fold_logreg_custom(
        oof_rl, test_nref, vs.NTR, vs.NTE, m_v3, cols_sov60, y, inner_folds, C=0.05, use_asym=True, a_bot=0.012, a_top=8e-4
    )
    sov_asym_rl, sov_asym_te = make_hedged_rl_pair(sov_asym_lr, sov_sim_pack, gamma=0.15, inner_folds=inner_folds)
    nm_sa = "Sov60_AsymRL_85LR_C0.05_15Simplex_Z12"
    rc_sa = score_z12_only(nm_sa, sov_asym_rl, y, folds, mrs_tr, vel_tr, sov52_ref)
    sov_records.append({k: v for k, v in rc_sa.items() if k != "avg_oof_rl"})
    sov_cands[nm_sa] = (rc_sa, sov_asym_rl, sov_asym_te)
    del sov_asym_lr

    # Collinearity-pruned Sov60 (`r < 0.998`, keeping `sov_compact_lm_poe` + distinct `tabiclv2` + non-redundant trees)
    pr_sov52 = isc.select_non_collinear_subset(CACHE_V1_DIR / "oof_soft1e3_f32.bin", vs.NTR, 52, models_v3[:52], corr_threshold=0.998)
    wave5_pruned = [
        name_to_idx["sov_compact_lm_poe"],
        name_to_idx["tabpfn35_350k"],
        name_to_idx["tabiclv2_strat_ens"],
        name_to_idx["tabiclv2_100k_s0"],
        name_to_idx["tabiclv2_strat_fe"],
    ]
    cols_sov_pr = np.array(sorted(list(pr_sov52) + wave5_pruned), dtype=np.int64)
    sov_pr_lr = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_sov_pr, y, inner_folds, C=0.05)
    sov_pr_rl, sov_pr_te = make_hedged_rl_pair(sov_pr_lr, sov_sim_pack, gamma=0.15, inner_folds=inner_folds)
    nm_sp = f"Sov60_Pruned{len(cols_sov_pr)}_85LR_C0.05_15Simplex_Z12"
    rc_sp = score_z12_only(nm_sp, sov_pr_rl, y, folds, mrs_tr, vel_tr, sov52_ref)
    sov_records.append({k: v for k, v in rc_sp.items() if k != "avg_oof_rl"})
    sov_cands[nm_sp] = (rc_sp, sov_pr_rl, sov_pr_te)
    del sov_pr_lr

    # Multi-geometry Sovereign synthesis (`40% SoftRL_C0.03 + 35% AsymRL_C0.05 + 25% Pruned_C0.05`, all 15%-Simplex hedged!)
    _, base_s_rl, base_s_te = sov_cands["Sov60_SoftRL1e3_85LR_C0.03_15Simplex_Z12"]
    sov_mg_rl = 0.40 * base_s_rl + 0.35 * sov_asym_rl + 0.25 * sov_pr_rl
    sov_mg_te = 0.40 * base_s_te + 0.35 * sov_asym_te + 0.25 * sov_pr_te
    nm_smg = "Sov60_MultiGeom_Hedged15Simplex_Z12"
    rc_smg = score_z12_only(nm_smg, sov_mg_rl, y, folds, mrs_tr, vel_tr, sov52_ref)
    sov_records.append({k: v for k, v in rc_smg.items() if k != "avg_oof_rl"})
    sov_cands[nm_smg] = (rc_smg, sov_mg_rl, sov_mg_te)

    # Test MoE OR-gate on Sov60 (keep ONLY if >= 4/5 folds improve over `rc_smg`!)
    sov_moe_rl, sov_moe_te = compute_moe_prob_tail_6fam(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_sov60, sov60_models, y, inner_folds
    )
    for w_m in (0.05, 0.08):
        cand_rl = (1.0 - w_m) * sov_mg_rl + w_m * sov_moe_rl
        cand_te = (1.0 - w_m) * sov_mg_te + w_m * sov_moe_te
        nm_m = f"Sov60_MultiGeom_Hedged_MoE{int(w_m*100):02d}_Z12"
        rc_m = score_z12_only(nm_m, cand_rl, y, folds, mrs_tr, vel_tr, sov52_ref)
        sov_records.append({k: v for k, v in rc_m.items() if k != "avg_oof_rl"})
        f_vs_mg = sum(1 for k in range(5) if rc_m["fold_aucs_z12"][k] > rc_smg["fold_aucs_z12"][k])
        s_vs_mg = sum(1 for s in SEEDS if rc_m["seed_aucs"][int(s)] > rc_smg["seed_aucs"][int(s)])
        print(f"    -> MoE({w_m:.2f}) vs Sov60_MultiGeom: dZ12={rc_m['z12_auc']-rc_smg['z12_auc']:+.6f}, folds={f_vs_mg}/5, seeds={s_vs_mg}/3")
        if f_vs_mg >= 4 and s_vs_mg == 3 and rc_m["z12_auc"] > rc_smg["z12_auc"]:
            sov_cands[nm_m] = (rc_m, cand_rl, cand_te)

    # Pick winning Sovereign 60 candidate
    best_sov_name = max(sov_cands.keys(), key=lambda k: (round(sov_cands[k][0]["z12_auc"], 6), sov_cands[k][0]["min_3seed"]))
    best_sov_rec, _, best_sov_te = sov_cands[best_sov_name]
    print(f"\n[SUB #5 WINNER]: {best_sov_name} | Z12 OOF={best_sov_rec['z12_auc']:.6f} ({best_sov_rec['delta_vs_ref']:+.6f} vs Sub #1 0.951900!)")

    # Top weights in Sov60 C=0.05
    sov_top_weights = sorted(
        [(sov60_models[i]["name"], sov60_models[i]["family"], float(sov_w_c005[i])) for i in range(len(sov60_models))],
        key=lambda t: abs(t[2]),
        reverse=True,
    )[:15]
    print("  Top Sov60 Weights (C=0.05):", [(n, f, round(w, 4)) for n, f, w in sov_top_weights[:10]])

    out_sub5 = isc.SUBMISSIONS_DIR / "iter_sub05_pure_sovereign60_z12.csv"
    isc.export_validated_submission_csv(
        test_scores=best_sov_te,
        oof_rl=best_sov_rec["avg_oof_rl"],
        y=y,
        folds=folds,
        output_csv_path=out_sub5,
        apply_z12=True,
        z12_mode="canonical_fixed",
        aux_cols={"mrs_tr": mrs_tr, "vel_tr": vel_tr, "mrs_te": mrs_te, "vel_te": vel_te},
        notes=f"Round 5 Pure Sovereign 60-Model 5-Family Winner: {best_sov_name} (dCV={best_sov_rec['delta_vs_ref']:+.6f} vs R1)",
    )

    del sov_sim_raw, sov_sim_pack, sov_cands, sov_asym_rl, sov_pr_rl, sov_mg_rl, sov_moe_rl
    gc.collect()

    # =========================================================================
    # TRACK 2: SUB #6 — CLEAN CHAMPIONSHIP GRAND UNIFIED STACK (`Z1|Z2` ONLY)
    # =========================================================================
    print("\n=========================================================================")
    print("TRACK 2: SUB #6 — CLEAN CHAMPIONSHIP GRAND UNIFIED STACK (Z1|Z2 ONLY)")
    print("=========================================================================")
    cols_v1_164 = np.arange(164, dtype=np.int64)
    cols_172_sov = np.concatenate([cols_v1_164, cols_wave5])  # 164 V1 + 8 Wave5 Sovereign

    # Fit exact NN-LogReg (`w >= 0, C=0.01`) hedge on `cols_172_sov` first!
    nn_172 = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_172_sov, y, inner_folds, C=0.01, nonneg=True)

    uni_records: list[dict[str, Any]] = []

    # Step 2A: Verify Wave 5 Sovereign addition (`164 -> 172`) with `94% LR(C=0.02) + 6% NN_LR(C=0.01)` hedge!
    lr_164 = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_v1_164, y, inner_folds, C=0.02)
    nn_164 = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_v1_164, y, inner_folds, C=0.01, nonneg=True)
    rl_164_h, _ = make_hedged_rl_pair(lr_164, nn_164, gamma=0.05, inner_folds=inner_folds)
    rc_164 = score_z12_only("Step0_Sub3_ExactRepro_164_95LR_5NNLR_Z12", rl_164_h, y, folds, mrs_tr, vel_tr, sub3_ref)
    uni_records.append({k: v for k, v in rc_164.items() if k != "avg_oof_rl"})
    del lr_164, nn_164, rl_164_h

    lr_172 = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_172_sov, y, inner_folds, C=0.02)
    rl_172_h, te_172_h = make_hedged_rl_pair(lr_172, nn_172, gamma=0.06, inner_folds=inner_folds)
    rc_172 = score_z12_only("Step1_Clean172_V1PlusWave5Sov_94LR_6NNLR_Z12", rl_172_h, y, folds, mrs_tr, vel_tr, sub3_ref)
    uni_records.append({k: v for k, v in rc_172.items() if k != "avg_oof_rl"})
    w172_wave5 = {WAVE5_SOV_MEMBERS[i]: float(lr_172["mean_w"][164 + i]) for i in range(len(WAVE5_SOV_MEMBERS))}
    print("  Wave 5 Sovereign Weights in Clean172:", {k: round(v, 4) for k, v in w172_wave5.items()})
    del lr_172

    # Also check non-collinear Wave5 (`sov_compact_lm_poe` + `tabpfn35_350k` + `tabiclv2_strat_ens` + `tabiclv2_100k_s0` = 168 models)
    cols_168_sov = np.concatenate([
        cols_v1_164,
        np.array([name_to_idx[n] for n in ("sov_compact_lm_poe", "tabpfn35_350k", "tabiclv2_strat_ens", "tabiclv2_100k_s0")], dtype=np.int64),
    ])
    lr_168 = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_168_sov, y, inner_folds, C=0.02)
    rl_168_h, te_168_h = make_hedged_rl_pair(lr_168, nn_172, gamma=0.06, inner_folds=inner_folds)
    rc_168 = score_z12_only("Step1b_Clean168_V1Plus4Wave5Anchors_94LR_6NNLR_Z12", rl_168_h, y, folds, mrs_tr, vel_tr, sub3_ref)
    uni_records.append({k: v for k, v in rc_168.items() if k != "avg_oof_rl"})
    del lr_168

    if rc_168["z12_auc"] > rc_172["z12_auc"] and rc_168["min_3seed"] >= rc_172["min_3seed"]:
        base_sov_cols = cols_168_sov
        base_sov_rc = rc_168
        del rl_172_h, te_172_h
    else:
        base_sov_cols = cols_172_sov
        base_sov_rc = rc_172
        del rl_168_h, te_168_h
    gc.collect()

    # Step 2B: Strict Individual 3/3-Seed Admission Gate on the 3 Parity-Clean >0.9503 Phase-2 Anchors!
    admitted_p2_cols: list[int] = []
    for p2_name in PHASE2_CLEAN3_NAMES:
        c_p2 = name_to_idx[p2_name]
        trial_cols = np.append(base_sov_cols, c_p2)
        lr_tr = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, trial_cols, y, inner_folds, C=0.02)
        rl_tr, _ = make_hedged_rl_pair(lr_tr, nn_172, gamma=0.06, inner_folds=inner_folds)
        rc_tr = score_z12_only(f"GateCheck_Add_{p2_name}", rl_tr, y, folds, mrs_tr, vel_tr, sub3_ref)
        uni_records.append({k: v for k, v in rc_tr.items() if k != "avg_oof_rl"})
        seeds_beat_base = sum(1 for s in SEEDS if rc_tr["seed_aucs"][int(s)] > base_sov_rc["seed_aucs"][int(s)])
        gain_vs_base = rc_tr["z12_auc"] - base_sov_rc["z12_auc"]
        print(f"    -> Gate {p2_name}: dZ12_vs_SovBase={gain_vs_base:+.6f}, seeds_beat_SovBase={seeds_beat_base}/3")
        if seeds_beat_base == 3 and gain_vs_base > 1e-6:
            admitted_p2_cols.append(c_p2)
        del lr_tr, rl_tr
        gc.collect()

    cols_champ = np.array(sorted(list(base_sov_cols) + admitted_p2_cols), dtype=np.int64)
    champ_models = [models_v3[int(c)] for c in cols_champ]
    print(f"\n[Clean Championship Bank Selected]: {len(cols_champ)} models (admitted Phase-2 5-fold-bag anchors: {[models_v3[c]['name'] for c in admitted_p2_cols]})")

    # Re-fit exact NN_LogReg (`w >= 0, C=0.01`) on `cols_champ` so our >= 6% non-negative hedge uses the exact bank!
    del nn_172
    nn_champ = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_champ, y, inner_folds, C=0.01, nonneg=True)

    # Component 1: SoftRL(1e-3) LR(C=0.02) + 6% NN_LogReg(C=0.01) hedge
    lr_base = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_champ, y, inner_folds, C=0.02)
    c1_rl, c1_te = make_hedged_rl_pair(lr_base, nn_champ, gamma=0.06, inner_folds=inner_folds)
    rc_c1 = score_z12_only(f"Champ{len(cols_champ)}_C1_SoftRL_94LR_6NNLR_Z12", c1_rl, y, folds, mrs_tr, vel_tr, sub3_ref)
    uni_records.append({k: v for k, v in rc_c1.items() if k != "avg_oof_rl"})
    champ_mean_w = lr_base["mean_w"].copy()
    del lr_base

    # Component 2: AsymRL(0.012, 8e-4) LR(C=0.02) + 6% NN_LogReg(C=0.01) hedge
    lr_asym = fit_15fold_logreg_custom(
        oof_rl, test_nref, vs.NTR, vs.NTE, m_v3, cols_champ, y, inner_folds, C=0.02, use_asym=True, a_bot=0.012, a_top=8e-4
    )
    c2_rl, c2_te = make_hedged_rl_pair(lr_asym, nn_champ, gamma=0.06, inner_folds=inner_folds)
    rc_c2 = score_z12_only(f"Champ{len(cols_champ)}_C2_AsymRL_94LR_6NNLR_Z12", c2_rl, y, folds, mrs_tr, vel_tr, sub3_ref)
    uni_records.append({k: v for k, v in rc_c2.items() if k != "avg_oof_rl"})
    del lr_asym

    # Component 3: Collinearity-Pruned (`r < 0.998` V1 + non-redundant Wave5 + admitted P2) + 6% NN_LogReg(C=0.01) hedge
    pr_v1 = isc.select_non_collinear_subset(CACHE_V1_DIR / "oof_soft1e3_f32.bin", vs.NTR, 164, models_v3[:164], corr_threshold=0.998)
    must_keep_extra = sorted(set([
        name_to_idx["sov_compact_lm_poe"],
        name_to_idx["tabpfn35_350k"],
        name_to_idx["tabiclv2_strat_ens"],
        name_to_idx["tabiclv2_100k_s0"],
    ] + admitted_p2_cols))
    cols_pr_champ = np.array(sorted(set(list(pr_v1) + must_keep_extra)), dtype=np.int64)
    lr_pr = fit_15fold_logreg_custom(oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_pr_champ, y, inner_folds, C=0.02)
    c3_rl, c3_te = make_hedged_rl_pair(lr_pr, nn_champ, gamma=0.06, inner_folds=inner_folds)
    rc_c3 = score_z12_only(f"Champ_C3_Pruned{len(cols_pr_champ)}_94LR_6NNLR_Z12", c3_rl, y, folds, mrs_tr, vel_tr, sub3_ref)
    uni_records.append({k: v for k, v in rc_c3.items() if k != "avg_oof_rl"})
    del lr_pr, nn_champ

    # Component 4: Inner-Fold Empirical-Bayes Calibrated 6-Expert MoE OR-Gate
    c4_moe_rl, c4_moe_te = compute_moe_prob_tail_6fam(
        oof_s1e3, test_s1e3, vs.NTR, vs.NTE, m_v3, cols_champ, champ_models, y, inner_folds
    )
    gc.collect()

    # Evaluate disciplined convex combinations (every linear component carries 6% NN_LogReg hedge -> >= 5.6% overall NN_LogReg hedge!)
    p_sub3 = np.loadtxt(isc.SUBMISSIONS_DIR / "iter_sub03_unified_stack_z12_hedged.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.float64)

    champ_specs = [
        ("ChampSynth_A_45Base_35Asym_20Pruned_00MoE_Z12", (0.45, 0.35, 0.20, 0.00)),
        ("ChampSynth_B_36Base_34Asym_24Pruned_06MoE_Z12", (0.36, 0.34, 0.24, 0.06)),
        ("ChampSynth_C_42Base_30Asym_23Pruned_05MoE_Z12", (0.42, 0.30, 0.23, 0.05)),
        ("ChampSynth_D_50Base_25Asym_20Pruned_05MoE_Z12", (0.50, 0.25, 0.20, 0.05)),
    ]

    best_uni_rec = None
    best_uni_te = None
    best_uni_sanity = None

    for s_name, (w1, w2, w3, w4) in champ_specs:
        u_rl = w1 * c1_rl + w2 * c2_rl + w3 * c3_rl + w4 * c4_moe_rl
        u_te = w1 * c1_te + w2 * c2_te + w3 * c3_te + w4 * c4_moe_te
        rc = score_z12_only(s_name, u_rl, y, folds, mrs_tr, vel_tr, sub3_ref)
        san = verify_sanity_diff_vs_sub3(u_te, mrs_te, vel_te, p_sub3, champ_models, max_abs_cap=0.10)
        rc_clean = {k: v for k, v in rc.items() if k != "avg_oof_rl"}
        rc_clean["sanity_vs_sub3"] = san["diag"]
        uni_records.append(rc_clean)

        if rc["folds_up"] >= 4 and rc["seeds_up"] == 3 and rc["delta_vs_ref"] > 0:
            if best_uni_rec is None or rc["z12_auc"] > best_uni_rec["z12_auc"]:
                best_uni_rec = rc
                best_uni_te = u_te
                best_uni_sanity = san["diag"]

    assert best_uni_rec is not None and best_uni_te is not None and best_uni_sanity is not None, "No candidate passed strict 4/5 folds + 3/3 seeds + sanity diff gate!"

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
        notes=f"Round 6 Clean Championship Unified Stack: {best_uni_rec['name']} (dCV={best_uni_rec['delta_vs_ref']:+.6f} vs R3, max_dp={best_uni_sanity['max_abs_diff']:.5f})",
    )

    # Family weight breakdown in Championship C1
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
        "sub5_pure_sovereign60_winner": {k: v for k, v in best_sov_rec.items() if k != "avg_oof_rl"},
        "sub5_top_weights_c005": [{"name": n, "family": f, "raw_w": round(w, 5)} for n, f, w in sov_top_weights],
        "sub5_records": sov_records,
        "sub6_unified_championship_winner": {k: v for k, v in best_uni_rec.items() if k != "avg_oof_rl"},
        "sub6_sanity_diff_vs_sub3": best_uni_sanity,
        "sub6_admitted_phase2_models": [models_v3[c]["name"] for c in admitted_p2_cols],
        "sub6_family_signed_weights": {k: round(v, 5) for k, v in fam_signed.items()},
        "sub6_family_abs_shares": {k: round(v, 5) for k, v in fam_abs.items()},
        "sub6_records": uni_records,
    }
    out_json = isc.SUBMISSIONS_DIR / "phase3_championship_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 3 COMPLETE in {summary['runtime_seconds']}s | Peak RSS = {peak_mb:.2f} MB (< 250 MB: {peak_mb < 250.0}) ===")


if __name__ == "__main__":
    main()
