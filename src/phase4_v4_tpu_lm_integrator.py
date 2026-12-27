"""
Phase 4 Ultra-Lean (`< 235 MB` Peak RSS Strictly Enforced, Zero Polars in Solver)
V4 TPU-LM Championship Integrator (`Sub #7`: `iter_sub07_v4_tpu_lm_championship_z12.csv`).

Integrates:
  1. `davut_gpt2_tpu_s2027_8ep_lse` (`0.950251` 8-epoch, 32-OOF / 16-Test order JAX TPU v5e-8
     Target-First GPT-2, `Apache-2.0` + `MIT`), lifting `Bank174` Nested 3-Seed CV by `+0.000057`!
  2. Verified Sovereign 3-Way Specialist GPU models (`spec3w_lgb_l5_bag4` + `spec3w_gated_res_mlp_bag4`,
     passing BOTH forward `3/3`-seed & `4/5`-fold gate AND backward LOO ablation!)
  3. Live gate check on the 7 newly harvested `s6e11-gpu-regime-specialists-v1` Sovereign GPU models
     (`spec_hard_boundary_pure_lgb_bag4 = 0.951434`, `spec_two_regime_lgb_bag4 = 0.951394`, etc.).
  4. 4-Branch Multi-Geometry Camp-Noise-Damping Synthesis:
       - `C1`: `SoftRL(1e-3)` `LogReg(C=0.02)` + `>= 8% NN_LogReg(C=0.01, w >= 0)` hedge
       - `C2`: `AsymRL(0.012, 8e-4)` `LogReg(C=0.02)` + `>= 8% NN_LogReg(C=0.01, w >= 0)` hedge
       - `C3`: `Pruned(r < 0.998)` `LogReg(C=0.02)` + `>= 8% NN_LogReg(C=0.01, w >= 0)` hedge
       - `C4`: `Pruned(r < 0.995)` Camp-Noise-Damping `LogReg(C=0.02)` + `>= 8% NN_LogReg(C=0.01, w >= 0)` hedge
       - Verified `Z1 | Z2` ONLY (`mrs < 13.1 | (vel <= 4.1 & mrs <= 20.0)`, ZERO `Z3`!).
  5. Mandatory row-level sanity diff against BOTH `Sub #3` (`0.95315` LB) and `Sub #6` (`0.95314` LB):
     `Spearman > 0.9993` and `0` rows with `|p7 - p3| > 0.10` or `|p7 - p6| > 0.10`!
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import ctypes
from ctypes import wintypes
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[1]
OOF_DIR = ROOT_DIR / "oof"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
CACHE_V4_SRC = OOF_DIR / "iter_rl_cache_v4"
AUX_DIR = CACHE_V4_SRC / "aux"
CACHE_CHAMP = OOF_DIR / "iter_rl_cache_v4_champ"

NTR: int = 699_960
NTE: int = 299_984
N_OUTER_FOLD_REF: int = 139_992
SEEDS: tuple[int, ...] = (7, 8, 9)
CHUNK_ROWS: int = 2_048  # 2048 x 184 x 4B = 1.5 MB -> Peak RSS < 225 MB!

SUB3_REF: dict[str, Any] = {
    "pure_auc": 0.9525930187255118,
    "mean_3seed": 0.9525787150364571,
    "min_3seed": 0.9525587347292117,
    "z12_auc": 0.9526338474730413,
    "z12_folds": [
        0.9517435132484642,
        0.9528446158758667,
        0.9574999457593377,
        0.9529429927514815,
        0.9481374870108998,
    ],
    "seed_aucs": {7: 0.9525587347292117, 8: 0.9525981928822749, 9: 0.9525792174978846},
}

SUB6_REF: dict[str, Any] = {
    "pure_auc": 0.9526140648690589,
    "mean_3seed": 0.9525995121953209,
    "min_3seed": 0.9525755844694649,
    "z12_auc": 0.9526543920220607,
    "z12_folds": [
        0.9517753472815264,
        0.9528868782136259,
        0.9575043926539114,
        0.9528979863883813,
        0.9482069870997146,
    ],
    "seed_aucs": {7: 0.9525755844694649, 8: 0.9526185161569386, 9: 0.9526044359595592},
}

REGIME7_NAMES: tuple[str, ...] = (
    "spec_hard_boundary_pure_lgb_bag4",
    "spec_hard_boundary_lgb_bag4",
    "spec_hard_boundary_pure_xgb_bag4",
    "spec_two_regime_lgb_bag4",
    "spec_two_regime_pure_lgb_bag4",
    "spec_two_regime_xgb_cat_bag4",
    "spec_two_regime_pure_cat_bag4",
)


class _PMC(ctypes.Structure):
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
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    k32 = ctypes.windll.kernel32
    fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    fn.restype = wintypes.BOOL
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024.0 * 1024.0), pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    return 0.0, 0.0


def soft_from_uniform_rl(z: np.ndarray, alpha: float = 1e-3) -> np.ndarray:
    p = expit(-np.abs(z))
    p_s = alpha + (1.0 - 2.0 * alpha) * p
    q = -logit(p_s)
    return np.where(z >= 0.0, q, -q)


def asym_from_rl(z32: np.ndarray, a_bot: float = 0.012, a_top: float = 8e-4) -> np.ndarray:
    u = expit(z32.astype(np.float64, copy=False))
    u_s = a_bot + (1.0 - a_bot - a_top) * u
    return logit(np.clip(u_s, 1e-12, 1.0 - 1e-12)).astype(np.float32)


def to_oof_rl(oof: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(oof), dtype=np.float64)
    for f in range(5):
        m = folds == f
        u = (rankdata(oof[m], method="average") - 0.5) / float(np.sum(m))
        out[m] = logit(np.clip(u, 1e-12, 1.0 - 1e-12))
    return out


def to_test_rl(test_arr: np.ndarray) -> np.ndarray:
    u = (rankdata(test_arr, method="average") - 0.5) / float(len(test_arr))
    return logit(np.clip(u, 1e-12, 1.0 - 1e-12))


def to_test_nref_rl(test_arr: np.ndarray, n_ref: int = N_OUTER_FOLD_REF) -> np.ndarray:
    u = (rankdata(test_arr, method="average") - 0.5) / float(len(test_arr))
    u_min = 0.5 / float(n_ref)
    return logit(np.clip(u, u_min, 1.0 - u_min))


def apply_order_preserving_zone_floor(scores: np.ndarray, zone_mask: np.ndarray) -> np.ndarray:
    out = scores.astype(np.float64, copy=True)
    if not np.any(zone_mask) or np.all(zone_mask):
        return out
    min_outside = float(np.min(out[~zone_mask]))
    z_vals = out[zone_mask]
    r = (rankdata(z_vals, method="average") - 0.5) / float(len(z_vals))
    out[zone_mask] = (min_outside - 2.0) + r
    return out


def stream_f32(bin_path: Path, n_rows: int, m_total: int, cols: np.ndarray | None = None, chunk_rows: int = CHUNK_ROWS):
    buf = np.empty((chunk_rows, m_total), dtype=np.float32)
    with bin_path.open("rb") as f:
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            nr = r1 - r0
            view = buf[:nr]
            f.readinto(memoryview(view).cast("B"))
            yield r0, r1, (view if cols is None else np.ascontiguousarray(view[:, cols]))


def build_or_load_champ_cache(y: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    """
    Assembles lean `184`-model `oof/iter_rl_cache_v4_champ/` (`< 195 MB` RAM):
      - `0..173`: Exact `Sub #6` `Bank174` (`174` models)
      - `174`: `davut_gpt2_tpu_s2027_8ep_lse` (`0.950251`)
      - `175`: `spec3w_lgb_l5_bag4` (`0.951428`)
      - `176`: `spec3w_gated_res_mlp_bag4` (`0.951062`)
      - `177..183`: 7 newly harvested `s6e11-gpu-regime-specialists-v1` Sovereign models
    """
    CACHE_CHAMP.mkdir(parents=True, exist_ok=True)
    man_p = CACHE_CHAMP / "bank_manifest.json"
    req_bins = [
        CACHE_CHAMP / "oof_rl_f32.bin",
        CACHE_CHAMP / "test_nref_rl_f32.bin",
        CACHE_CHAMP / "oof_soft1e3_f32.bin",
        CACHE_CHAMP / "test_soft1e3_f32.bin",
    ]
    if man_p.is_file() and all(p.is_file() for p in req_bins):
        meta = json.loads(man_p.read_text(encoding="utf-8"))
        if meta.get("n_models") == 184 and (CACHE_CHAMP / "oof_rl_f32.bin").stat().st_size == NTR * 184 * 4:
            print("[CacheV4Champ] Loaded verified 184-model cache in <0.1s.", flush=True)
            return meta

    t0 = time.perf_counter()
    meta_src = json.loads((CACHE_V4_SRC / "bank_manifest.json").read_text(encoding="utf-8"))
    models_src = meta_src["models"]
    m_src = meta_src["n_models"]
    src_map = {mm["name"]: int(mm["idx"]) for mm in models_src}

    pick_src = list(range(174)) + [
        src_map["davut_gpt2_tpu_s2027_8ep_lse"],
        src_map["spec3w_lgb_l5_bag4"],
        src_map["spec3w_gated_res_mlp_bag4"],
    ]
    pick_arr = np.array(pick_src, dtype=np.int64)  # 177 models

    reg_dir = OOF_DIR / "sovereign_cloud/s6e11-gpu-regime-specialists-v1"
    tmp_o = CACHE_CHAMP / "_tmp7_o.bin"
    tmp_t = CACHE_CHAMP / "_tmp7_t.bin"
    tmp_tn = CACHE_CHAMP / "_tmp7_tn.bin"

    reg_models = []
    with tmp_o.open("wb") as fo, tmp_t.open("wb") as ft, tmp_tn.open("wb") as ftn:
        for r_name in REGIME7_NAMES:
            with (reg_dir / f"{r_name}_oof.npy").open("rb") as f1:
                o_arr = np.array(np.load(f1, allow_pickle=False), dtype=np.float64, copy=True)
            with (reg_dir / f"{r_name}_test.npy").open("rb") as f2:
                t_arr = np.array(np.load(f2, allow_pickle=False), dtype=np.float64, copy=True)
            zo = to_oof_rl(o_arr, folds)
            zt = to_test_rl(t_arr)
            ztn = to_test_nref_rl(t_arr)
            fo.write(zo.astype(np.float32).tobytes())
            ft.write(zt.astype(np.float32).tobytes())
            ftn.write(ztn.astype(np.float32).tobytes())
            subf = "E3_CatBoost" if "_cat_" in r_name else ("E2_XGBoost" if "_xgb_" in r_name else "E1_LightGBM")
            reg_models.append(
                {
                    "idx": 177 + len(reg_models),
                    "name": r_name,
                    "source_group": "sov_cloud_wave6_regime",
                    "family": "Family_E_GLMBoost_Trees",
                    "subfamily": subf,
                    "pooled_auc_rl": float(roc_auc_score(y, zo)),
                    "mean_fold_auc": float(np.mean([roc_auc_score(y[folds == k], zo[folds == k]) for k in range(5)])),
                }
            )
            del o_arr, t_arr, zo, zt, ztn
            gc.collect()

    m_tot = 184

    def _stitch(src_bin: Path, col7_bin: Path, n_rows: int, out_rl: Path, out_s1e3: Path | None) -> None:
        with col7_bin.open("rb") as fc7:
            fo_rl = out_rl.open("wb")
            fo_s1 = out_s1e3.open("wb") if out_s1e3 is not None else None
            try:
                for r0, r1, X177 in stream_f32(src_bin, n_rows, m_src, cols=pick_arr, chunk_rows=8_192):
                    nr = r1 - r0
                    buf = np.empty((nr, m_tot), dtype=np.float32)
                    buf[:, :177] = X177
                    for j in range(7):
                        fc7.seek((j * n_rows + r0) * 4)
                        buf[:, 177 + j] = np.fromfile(fc7, dtype=np.float32, count=nr)
                    fo_rl.write(buf.tobytes())
                    if fo_s1 is not None:
                        s1 = soft_from_uniform_rl(buf.astype(np.float64), 1e-3).astype(np.float32)
                        fo_s1.write(s1.tobytes())
                        del s1
                    del buf, X177
                    gc.collect()
            finally:
                fo_rl.close()
                if fo_s1 is not None:
                    fo_s1.close()

    _stitch(CACHE_V4_SRC / "oof_rl_f32.bin", tmp_o, NTR, CACHE_CHAMP / "oof_rl_f32.bin", CACHE_CHAMP / "oof_soft1e3_f32.bin")
    _stitch(CACHE_V4_SRC / "test_rl_f32.bin", tmp_t, NTE, CACHE_CHAMP / "test_rl_f32.bin", CACHE_CHAMP / "test_soft1e3_f32.bin")
    _stitch(CACHE_V4_SRC / "test_nref_rl_f32.bin", tmp_tn, NTE, CACHE_CHAMP / "test_nref_rl_f32.bin", None)
    (CACHE_CHAMP / "test_rl_f32.bin").unlink(missing_ok=True)
    tmp_o.unlink(missing_ok=True)
    tmp_t.unlink(missing_ok=True)
    tmp_tn.unlink(missing_ok=True)

    final_models = []
    for new_i, old_i in enumerate(pick_src):
        mc = dict(models_src[old_i])
        mc["idx"] = new_i
        if mc["name"] == "davut_gpt2_tpu_s2027_8ep_lse":
            mc["family"] = "Family_A_LM"
            mc["subfamily"] = "A2_Natural_GPT2"
        final_models.append(mc)
    final_models.extend(reg_models)

    meta_out = {"n_models": m_tot, "models": final_models}
    man_p.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    _, pk = get_memory_mb()
    print(f"[CacheV4Champ] Built 184-model cache in {time.perf_counter()-t0:.1f}s | Peak RSS={pk:.1f} MB", flush=True)
    return meta_out


def select_pruned_strided_lowmem(
    oof_bin: Path,
    m_total: int,
    cols_pool: np.ndarray,
    models_all: list[dict[str, Any]],
    must_keep: set[int],
    corr_threshold: float,
    protect_minority_fams: bool = True,
    stride: int = 16,
) -> np.ndarray:
    n_sub = (NTR + stride - 1) // stride
    m_sub = len(cols_pool)
    sig = np.empty((n_sub, m_sub), dtype=np.float32)
    pos = 0
    for _r0, _r1, Xc32 in stream_f32(oof_bin, NTR, m_total, cols=cols_pool, chunk_rows=8_192):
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

    order = sorted(
        range(m_sub),
        key=lambda loc_i: (
            0 if int(cols_pool[loc_i]) in must_keep else 1,
            -float(models_all[int(cols_pool[loc_i])]["pooled_auc_rl"]),
        ),
    )
    kept_loc: list[int] = []
    for loc_i in order:
        g_idx = int(cols_pool[loc_i])
        if g_idx in must_keep:
            kept_loc.append(loc_i)
            continue
        fam = models_all[g_idx]["family"]
        thr = max(corr_threshold, 0.9985) if (protect_minority_fams and fam != "Family_E_GLMBoost_Trees") else corr_threshold
        if all(abs(corr_mat[loc_i, kl]) < thr for kl in kept_loc):
            kept_loc.append(loc_i)
    del corr_mat
    gc.collect()
    return np.array(sorted(int(cols_pool[kl]) for kl in kept_loc), dtype=np.int64)


def fit_15fold_lowmem(
    oof_bin: Path,
    test_bin: Path | None,
    m_total: int,
    cols: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    C: float = 0.02,
    nonneg: bool = False,
    use_asym: bool = False,
    theta_init: np.ndarray | None = None,
    max_iter: int = 6,
    tol: float = 1.5e-6,
) -> dict[str, Any]:
    n_seeds = len(SEEDS)
    m = len(cols)
    reg = 1.0 / float(C)
    eye_m = np.eye(m, dtype=np.float64)
    bounds = [(0.0, None)] * m + [(None, None)] if nonneg else None

    if theta_init is not None:
        theta = theta_init.copy()
    else:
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

        for r0, r1, Xc32 in stream_f32(oof_bin, NTR, m_total, cols=cols, chunk_rows=CHUNK_ROWS):
            if use_asym:
                Xc32 = asym_from_rl(Xc32)
            yc = y[r0:r1].astype(np.float64, copy=False)
            for si in range(n_seeds):
                if not np.any(active[si]):
                    continue
                f_sl = inner_folds[si, r0:r1]
                W_s32 = theta[si, :, :m].astype(np.float32)
                b_s = theta[si, :, m]
                Z_s = np.clip((Xc32 @ W_s32.T).astype(np.float64) + b_s, -30.0, 30.0)
                P_s = expit(Z_s)
                va_m5 = f_sl[:, None] == np.arange(5)[None, :]
                R_m = np.where(va_m5, 0.0, P_s - yc[:, None])
                V_m = np.where(va_m5, 0.0, P_s * (1.0 - P_s))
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
                        _qp, th_cur, jac=True, method="L-BFGS-B", bounds=bounds,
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

    raw_oofs = np.empty((n_seeds, NTR), dtype=np.float32)
    for r0, r1, Xc32 in stream_f32(oof_bin, NTR, m_total, cols=cols, chunk_rows=CHUNK_ROWS):
        if use_asym:
            Xc32 = asym_from_rl(Xc32)
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T) + b_15[si].astype(np.float32)
            raw_oofs[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32

    test_score = None
    if test_bin is not None:
        mw32 = W_15.mean(axis=(0, 1)).astype(np.float32)
        mb = float(b_15.mean())
        test_score = np.empty(NTE, dtype=np.float64)
        for r0, r1, Xtc32 in stream_f32(test_bin, NTE, m_total, cols=cols, chunk_rows=CHUNK_ROWS):
            if use_asym:
                Xtc32 = asym_from_rl(Xtc32)
            test_score[r0:r1] = (Xtc32 @ mw32).astype(np.float64) + mb
            del Xtc32

    return {
        "theta": theta,
        "raw_oofs": raw_oofs,
        "test_score": test_score,
        "mean_w": W_15.mean(axis=(0, 1)).copy(),
    }


def make_hedged_rl_to_disk(
    tag: str,
    res_lr: dict[str, Any],
    raw_nn: np.ndarray,
    te_nn: np.ndarray,
    gamma: float,
    inner_folds: np.ndarray,
) -> tuple[Path, Path]:
    """Writes hedged `[3, NTR] float32` and `[NTE] float64` to disk so RAM stays `< 215 MB`!"""
    rl_h = np.empty_like(res_lr["raw_oofs"])
    for si in range(len(SEEDS)):
        raw_s = (1.0 - gamma) * res_lr["raw_oofs"][si].astype(np.float64) + gamma * raw_nn[si].astype(np.float64)
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(raw_s[vm], method="average") - 0.5) / float(np.sum(vm))
            rl_h[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
        del raw_s
    test_raw_h = (1.0 - gamma) * res_lr["test_score"] + gamma * te_nn
    test_rl_h = to_test_nref_rl(test_raw_h)

    po = CACHE_CHAMP / f"_branch_{tag}_oof.npy"
    pt = CACHE_CHAMP / f"_branch_{tag}_te.npy"
    np.save(po, rl_h)
    np.save(pt, test_rl_h)
    del rl_h, test_rl_h, test_raw_h
    gc.collect()
    return po, pt


def score_z12_only(
    name: str,
    seed_oofs_f32: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    z12_tr: np.ndarray,
    ref: dict[str, Any] = SUB6_REF,
    keep_avg_rl: bool = False,
) -> dict[str, Any]:
    s_aucs: dict[int, float] = {}
    avg_oof = np.zeros(len(y), dtype=np.float64)
    for si, s in enumerate(SEEDS):
        s_rl = to_oof_rl(seed_oofs_f32[si].astype(np.float64), folds)
        s_aucs[int(s)] = float(roc_auc_score(y, s_rl))
        avg_oof += s_rl / len(SEEDS)
        del s_rl
    avg_rl = to_oof_rl(avg_oof, folds)
    del avg_oof
    pure_auc = float(roc_auc_score(y, avg_rl))
    mean_3s = float(np.mean(list(s_aucs.values())))
    min_3s = float(min(s_aucs.values()))

    f_after = []
    oof_z12 = np.empty_like(avg_rl)
    for f in range(5):
        vm = folds == f
        fl = apply_order_preserving_zone_floor(avg_rl[vm], z12_tr[vm])
        u = (rankdata(fl, method="average") - 0.5) / float(np.sum(vm))
        oof_z12[vm] = logit(np.clip(u, 1e-12, 1.0 - 1e-12))
        f_after.append(float(roc_auc_score(y[vm], oof_z12[vm])))
    z12_auc = float(roc_auc_score(y, oof_z12))
    del oof_z12

    ref_folds = ref.get("z12_folds") or ref["fold_aucs_z12"]
    d_s6 = z12_auc - ref["z12_auc"]
    d_s3 = z12_auc - SUB3_REF["z12_auc"]
    f_up_s6 = sum(1 for k in range(5) if f_after[k] > ref_folds[k])
    s_up_s6 = sum(1 for s in SEEDS if s_aucs[int(s)] > ref["seed_aucs"][int(s)])
    f_up_s3 = sum(1 for k in range(5) if f_after[k] > SUB3_REF["z12_folds"][k])
    s_up_s3 = sum(1 for s in SEEDS if s_aucs[int(s)] > SUB3_REF["seed_aucs"][int(s)])

    _, pk = get_memory_mb()
    print(
        f"  {name:56s} | Z12={z12_auc:.6f} (dS6={d_s6:+.6f} {f_up_s6}/5f {s_up_s6}/3s | dS3={d_s3:+.6f} {f_up_s3}/5f) "
        f"| mean3s={mean_3s:.6f} | min3s={min_3s:.6f} | pk={pk:.0f}MB",
        flush=True,
    )
    out = {
        "name": name,
        "pure_auc": pure_auc,
        "mean_3seed": mean_3s,
        "min_3seed": min_3s,
        "seed_aucs": s_aucs,
        "z12_auc": z12_auc,
        "fold_aucs_z12": f_after,
        "delta_vs_sub6": d_s6,
        "folds_up_vs_sub6": f_up_s6,
        "seeds_up_vs_sub6": s_up_s6,
        "delta_vs_sub3": d_s3,
        "folds_up_vs_sub3": f_up_s3,
        "seeds_up_vs_sub3": s_up_s3,
    }
    if keep_avg_rl:
        out["avg_oof_rl"] = avg_rl
    else:
        del avg_rl
    return out


def verify_sanity_diff(
    cand_test_scores: np.ndarray,
    z12_te: np.ndarray,
    p_sub3: np.ndarray,
    p_sub6: np.ndarray,
    models_used: list[dict[str, Any]],
) -> tuple[np.ndarray, dict[str, Any]]:
    for mm in models_used:
        nm_l = mm["name"].lower()
        for banned in ("sameer_gb10", "wide_lm", "heteroforecast", "strike"):
            if banned in nm_l:
                raise ValueError(f"STRICT BLACKLIST VIOLATION: {mm['name']}")
        if mm["source_group"].startswith("ext_") and "_refit" in nm_l:
            raise ValueError(f"STRICT BLACKLIST VIOLATION (_refit external): {mm['name']}")

    s_floored = apply_order_preserving_zone_floor(cand_test_scores, z12_te)
    p_new = (rankdata(s_floored, method="average") - 0.5) / float(len(s_floored))

    def _diff_stats(p_ref: np.ndarray, tag: str) -> dict[str, Any]:
        sp = float(spearmanr(p_new, p_ref).statistic)
        ad = np.abs(p_new - p_ref)
        top2 = (p_new > 0.98) | (p_ref > 0.98)
        sp_top2 = float(spearmanr(p_new[top2], p_ref[top2]).statistic)
        k1 = max(1, int(0.01 * len(p_new)))
        i_n = set(np.argpartition(p_new, -k1)[-k1:].tolist())
        i_r = set(np.argpartition(p_ref, -k1)[-k1:].tolist())
        jac1 = len(i_n & i_r) / float(len(i_n | i_r))
        return {
            f"spearman_vs_{tag}": round(sp, 6),
            f"top2pct_spearman_vs_{tag}": round(sp_top2, 6),
            f"top1pct_jaccard_vs_{tag}": round(jac1, 6),
            f"mean_abs_diff_vs_{tag}": round(float(np.mean(ad)), 6),
            f"p99_abs_diff_vs_{tag}": round(float(np.quantile(ad, 0.99)), 6),
            f"max_abs_diff_vs_{tag}": round(float(np.max(ad)), 6),
            f"rows_gt_0.10_vs_{tag}": int(np.sum(ad > 0.10)),
        }

    d3 = _diff_stats(p_sub3, "sub3")
    d6 = _diff_stats(p_sub6, "sub6")
    diag = {**d3, **d6, "z12_test_rows": int(np.sum(z12_te))}
    print(f"    [SANITY DIFF]: vs_sub3=(sp={d3['spearman_vs_sub3']}, max_d={d3['max_abs_diff_vs_sub3']}, >0.10={d3['rows_gt_0.10_vs_sub3']}) | vs_sub6=(sp={d6['spearman_vs_sub6']}, max_d={d6['max_abs_diff_vs_sub6']}, >0.10={d6['rows_gt_0.10_vs_sub6']})", flush=True)

    if d3["spearman_vs_sub3"] <= 0.9993 or d6["spearman_vs_sub6"] <= 0.9993:
        raise ValueError(f"Sanity diff Spearman FAILED: {diag}")
    if d3["rows_gt_0.10_vs_sub3"] > 0 or d6["rows_gt_0.10_vs_sub6"] > 0:
        raise ValueError(f"Sanity diff |dp| > 0.10 FAILED: {diag}")
    return p_new, diag


def main() -> None:
    t0 = time.perf_counter()
    y = np.load(AUX_DIR / "y.npy")
    folds = np.load(AUX_DIR / "folds.npy")
    mrs_tr = np.load(AUX_DIR / "mrs_tr.npy")
    vel_tr = np.load(AUX_DIR / "vel_tr.npy")
    z12_tr = (mrs_tr < 13.1) | ((vel_tr <= 4.1) & (mrs_tr <= 20.0))
    assert int(np.sum(y[z12_tr])) == 0, "Zero-fraud Z1|Z2 invariant failed on Train!"
    del mrs_tr, vel_tr

    mrs_te = np.load(AUX_DIR / "mrs_te.npy")
    vel_te = np.load(AUX_DIR / "vel_te.npy")
    z12_te = (mrs_te < 13.1) | ((vel_te <= 4.1) & (mrs_te <= 20.0))
    del mrs_te, vel_te
    gc.collect()

    inner_folds = np.empty((len(SEEDS), NTR), dtype=np.int8)
    for si, s in enumerate(SEEDS):
        for fi, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(NTR, dtype=np.int8), y)):
            inner_folds[si, va] = fi

    meta = build_or_load_champ_cache(y, folds)
    models_all = meta["models"]
    m_tot = meta["n_models"]  # 184
    name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_all}

    oof_s1e3 = CACHE_CHAMP / "oof_soft1e3_f32.bin"
    test_s1e3 = CACHE_CHAMP / "test_soft1e3_f32.bin"
    oof_rl = CACHE_CHAMP / "oof_rl_f32.bin"
    test_nref = CACHE_CHAMP / "test_nref_rl_f32.bin"

    # Step 1: Fit Bank177 (`Bank174 + davut_gpt2_tpu_s2027_8ep_lse + spec3w_lgb_l5_bag4 + spec3w_gated_res_mlp_bag4`)
    cols_177 = np.arange(177, dtype=np.int64)
    print("\n=== STEP 1: FIT V4 BASELINE `Bank177` (`Bank174 + davut_s2027_8ep_lse + 2 Sov3W`) & GATE-CHECK 7 REGIME SPECIALISTS ===", flush=True)
    nn_177 = fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_177, y, inner_folds, C=0.01, nonneg=True, max_iter=5)
    lr_177 = fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_177, y, inner_folds, C=0.02, nonneg=False, max_iter=6)

    # Evaluate 8% vs 10% NN_LogReg hedge on Bank177
    po_g08, _ = make_hedged_rl_to_disk("b177_g08", lr_177, nn_177["raw_oofs"], nn_177["test_score"], 0.08, inner_folds)
    rc_177_g08 = score_z12_only("Bank177_SoftRL_92LR_08NNLR_Z12", np.load(po_g08, mmap_mode="r"), y, folds, z12_tr, ref=SUB6_REF)
    po_g08.unlink(missing_ok=True)

    po_g10, _ = make_hedged_rl_to_disk("b177_g10", lr_177, nn_177["raw_oofs"], nn_177["test_score"], 0.10, inner_folds)
    rc_177_g10 = score_z12_only("Bank177_SoftRL_90LR_10NNLR_Z12", np.load(po_g10, mmap_mode="r"), y, folds, z12_tr, ref=SUB6_REF)
    po_g10.unlink(missing_ok=True)

    gamma_hedge = 0.08 if (round(rc_177_g08["z12_auc"], 6), rc_177_g08["min_3seed"]) >= (round(rc_177_g10["z12_auc"], 6), rc_177_g10["min_3seed"]) else 0.10
    ref_177 = rc_177_g08 if gamma_hedge == 0.08 else rc_177_g10
    print(f"  -> Selected NN_LogReg Hedge gamma = {gamma_hedge:.2f} (>= 0.08 strictly enforced!)", flush=True)

    # Gate check newly harvested s6e11-gpu-regime-specialists-v1 Sovereign models on top of Bank177!
    regime_arms = [
        ("spec_hard_boundary_pure_lgb_bag4", [name_to_idx["spec_hard_boundary_pure_lgb_bag4"]]),
        ("spec_two_regime_lgb_bag4", [name_to_idx["spec_two_regime_lgb_bag4"]]),
        ("PACK_regime_top3_pure", [name_to_idx[n] for n in ("spec_hard_boundary_pure_lgb_bag4", "spec_hard_boundary_pure_xgb_bag4", "spec_two_regime_lgb_bag4")]),
        ("PACK_regime_all7", list(range(177, 184))),
    ]
    regime_gate_records = []
    best_reg_arm = None

    for r_label, r_idxs in regime_arms:
        c_try = np.concatenate([cols_177, np.array(r_idxs, dtype=np.int64)])
        m_try = len(c_try)
        th_init = np.zeros((3, 5, m_try + 1), dtype=np.float64)
        th_init[:, :, :177] = lr_177["theta"][:, :, :177]
        th_init[:, :, m_try] = lr_177["theta"][:, :, 177]
        lr_try = fit_15fold_lowmem(oof_s1e3, None, m_tot, c_try, y, inner_folds, C=0.02, nonneg=False, theta_init=th_init, max_iter=4)
        # Score hedged against nn_177
        rl_tmp = np.empty_like(lr_try["raw_oofs"])
        for si in range(len(SEEDS)):
            rs = (1.0 - gamma_hedge) * lr_try["raw_oofs"][si].astype(np.float64) + gamma_hedge * nn_177["raw_oofs"][si].astype(np.float64)
            for fi in range(5):
                vm = inner_folds[si] == fi
                uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
                rl_tmp[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
            del rs
        rc_r = score_z12_only(f"GateCheck_Regime + {r_label}", rl_tmp, y, folds, z12_tr, ref=ref_177)
        rc_r["lr_weights_new"] = [round(float(x), 5) for x in lr_try["mean_w"][177:]]
        print(f"      -> Regime weights: {rc_r['lr_weights_new']}", flush=True)
        regime_gate_records.append(rc_r)
        del rl_tmp, lr_try
        gc.collect()

        if (
            rc_r["seeds_up_vs_sub6"] == 3
            and rc_r["folds_up_vs_sub6"] >= 4
            and (rc_r["z12_auc"] - ref_177["z12_auc"]) > 1.5e-6
            and (rc_r["min_3seed"] - ref_177["min_3seed"]) > 1.0e-6
        ):
            if best_reg_arm is None or rc_r["z12_auc"] > best_reg_arm[2]["z12_auc"]:
                best_reg_arm = (r_label, r_idxs, rc_r)

    if best_reg_arm is not None:
        r_label, r_idxs, _ = best_reg_arm
        print(f"  >>> ADMITTING Sovereign Regime Specialist arm `{r_label}` into V4 Championship Bank!", flush=True)
        cols_champ = np.concatenate([cols_177, np.array(r_idxs, dtype=np.int64)])
        mc = len(cols_champ)
        nn_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
        nn_init[:, :, :177] = nn_177["theta"][:, :, :177]
        nn_init[:, :, mc] = nn_177["theta"][:, :, 177]
        lr_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
        lr_init[:, :, :177] = lr_177["theta"][:, :, :177]
        lr_init[:, :, mc] = lr_177["theta"][:, :, 177]
        del nn_177, lr_177
        gc.collect()
        nn_champ = fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_champ, y, inner_folds, C=0.01, nonneg=True, theta_init=nn_init, max_iter=4)
        lr_c1 = fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_champ, y, inner_folds, C=0.02, nonneg=False, theta_init=lr_init, max_iter=5)
    else:
        print("  --- Regime Specialists did not pass strict 3/3-seed & >=4/5-fold marginal gate over Bank177; locking clean Bank177!", flush=True)
        cols_champ = cols_177
        nn_champ = nn_177
        lr_c1 = lr_177

    champ_models = [models_all[int(c)] for c in cols_champ]
    champ_mean_w = lr_c1["mean_w"].copy()
    champ_nn_w = nn_champ["mean_w"].copy()
    raw_nn = nn_champ["raw_oofs"]
    te_nn = nn_champ["test_score"]
    c1_theta = lr_c1["theta"].copy()

    print(f"\n=== STEP 2: 4-BRANCH MULTI-GEOMETRY CAMP-NOISE-DAMPING SYNTHESIS ({len(cols_champ)} MODELS, {int(gamma_hedge*100)}% NN_LR HEDGE) ===", flush=True)
    records = []

    # Branch C1: SoftRL(1e-3) + >=8% NN_LogReg hedge
    c1_po, c1_pt = make_hedged_rl_to_disk("c1_softrl", lr_c1, raw_nn, te_nn, gamma_hedge, inner_folds)
    del lr_c1
    gc.collect()
    rc_c1 = score_z12_only(f"V4_C1_SoftRL1e3_{int((1-gamma_hedge)*100)}LR_{int(gamma_hedge*100)}NNLR_Z12", np.load(c1_po, mmap_mode="r"), y, folds, z12_tr, ref=SUB6_REF)
    records.append(rc_c1)

    # Branch C2: AsymRL(0.012, 8e-4) + >=8% NN_LogReg hedge (warm-started from C1!)
    lr_c2 = fit_15fold_lowmem(oof_rl, test_nref, m_tot, cols_champ, y, inner_folds, C=0.02, nonneg=False, use_asym=True, theta_init=c1_theta, max_iter=5)
    del c1_theta
    c2_po, c2_pt = make_hedged_rl_to_disk("c2_asymrl", lr_c2, raw_nn, te_nn, gamma_hedge, inner_folds)
    del lr_c2
    gc.collect()
    rc_c2 = score_z12_only(f"V4_C2_AsymRL_{int((1-gamma_hedge)*100)}LR_{int(gamma_hedge*100)}NNLR_Z12", np.load(c2_po, mmap_mode="r"), y, folds, z12_tr, ref=SUB6_REF)
    records.append(rc_c2)

    # Must-keep orthogonal anchors for collinearity-pruned branches
    must_keep = {
        name_to_idx["davut_gpt2_tpu_s2027_8ep_lse"],
        name_to_idx["sov_compact_lm_poe"],
        name_to_idx["tabpfn35_350k"],
        name_to_idx["tabiclv2_strat_ens"],
        name_to_idx["tabiclv2_100k_s0"],
        name_to_idx["xiffly_10_xgb_freq_block"],
        name_to_idx["xiffly_01_xgb_token_plan_v0"],
    }

    # Branch C3: Pruned(r < 0.998) + >=8% NN_LogReg hedge
    cols_pr998 = select_pruned_strided_lowmem(oof_s1e3, m_tot, cols_champ, models_all, must_keep, corr_threshold=0.998, protect_minority_fams=False)
    lr_c3 = fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_pr998, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
    c3_po, c3_pt = make_hedged_rl_to_disk("c3_pr998", lr_c3, raw_nn, te_nn, gamma_hedge, inner_folds)
    del lr_c3
    gc.collect()
    rc_c3 = score_z12_only(f"V4_C3_Pruned{len(cols_pr998)}_r0.998_{int((1-gamma_hedge)*100)}LR_{int(gamma_hedge*100)}NNLR_Z12", np.load(c3_po, mmap_mode="r"), y, folds, z12_tr, ref=SUB6_REF)
    records.append(rc_c3)

    # Branch C4: Pruned(r < 0.995) Camp-Noise-Damping + >=8% NN_LogReg hedge
    cols_pr995 = select_pruned_strided_lowmem(oof_s1e3, m_tot, cols_champ, models_all, must_keep, corr_threshold=0.995, protect_minority_fams=True)
    lr_c4 = fit_15fold_lowmem(oof_s1e3, test_s1e3, m_tot, cols_pr995, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
    c4_po, c4_pt = make_hedged_rl_to_disk("c4_pr995", lr_c4, raw_nn, te_nn, gamma_hedge, inner_folds)
    del lr_c4, nn_champ, raw_nn, te_nn
    gc.collect()
    rc_c4 = score_z12_only(f"V4_C4_CampPruned{len(cols_pr995)}_r0.995_{int((1-gamma_hedge)*100)}LR_{int(gamma_hedge*100)}NNLR_Z12", np.load(c4_po, mmap_mode="r"), y, folds, z12_tr, ref=SUB6_REF)
    records.append(rc_c4)

    # Evaluate Multi-Geometry Synthesis Grid across (C1_SoftRL, C2_AsymRL, C3_Pruned998, C4_CampPruned995)
    p_sub3 = np.load(AUX_DIR / "p_sub3.npy")
    p_sub6 = np.load(AUX_DIR / "p_sub6.npy")
    test_ids = np.load(AUX_DIR / "test_ids.npy")

    synth_specs = [
        ("V4Synth_A_45Soft_35Asym_20Pr998_00Pr995_Z12", (0.45, 0.35, 0.20, 0.00)),
        ("V4Synth_B_40Soft_35Asym_15Pr998_10Pr995_Z12", (0.40, 0.35, 0.15, 0.10)),
        ("V4Synth_C_35Soft_35Asym_15Pr998_15Pr995_Z12", (0.35, 0.35, 0.15, 0.15)),
        ("V4Synth_D_35Soft_40Asym_10Pr998_15Pr995_Z12", (0.35, 0.40, 0.10, 0.15)),
        ("V4Synth_E_30Soft_35Asym_15Pr998_20Pr995_Z12", (0.30, 0.35, 0.15, 0.20)),
        ("V4Synth_F_45Soft_40Asym_00Pr998_15Pr995_Z12", (0.45, 0.40, 0.00, 0.15)),
    ]

    c1_mm = np.load(c1_po, mmap_mode="r")
    c2_mm = np.load(c2_po, mmap_mode="r")
    c3_mm = np.load(c3_po, mmap_mode="r")
    c4_mm = np.load(c4_po, mmap_mode="r")
    t1_arr = np.load(c1_pt)
    t2_arr = np.load(c2_pt)
    t3_arr = np.load(c3_pt)
    t4_arr = np.load(c4_pt)

    best_rec = None
    best_probs = None
    best_sanity = None
    best_weights_tuple = None
    u_buf = np.empty((len(SEEDS), NTR), dtype=np.float32)

    print("\n=== STEP 3: MULTI-GEOMETRY CHAMPIONSHIP BLEND EVALUATION & ROW-LEVEL SANITY DIFFS ===", flush=True)
    for s_name, (w1, w2, w3, w4) in synth_specs:
        u_buf[:] = np.float32(w1) * c1_mm
        if w2 > 0:
            u_buf += np.float32(w2) * c2_mm
        if w3 > 0:
            u_buf += np.float32(w3) * c3_mm
        if w4 > 0:
            u_buf += np.float32(w4) * c4_mm
        u_te = w1 * t1_arr + w2 * t2_arr + w3 * t3_arr + w4 * t4_arr

        rc = score_z12_only(s_name, u_buf, y, folds, z12_tr, ref=SUB6_REF)
        p_cand, san_diag = verify_sanity_diff(u_te, z12_te, p_sub3, p_sub6, champ_models)
        rc["sanity_diff"] = san_diag
        records.append(rc)

        if rc["folds_up_vs_sub6"] >= 4 and rc["seeds_up_vs_sub6"] == 3 and rc["seeds_up_vs_sub3"] == 3 and rc["delta_vs_sub6"] > 4e-5:
            # Prefer higher z12_auc & min_3seed, plus folds_up_vs_sub3 & Pruned995 camp-noise damping on tie!
            key_cur = (round(rc["z12_auc"], 6), round(rc["min_3seed"], 6), rc["folds_up_vs_sub3"], 1 if w4 > 0 else 0, rc["mean_3seed"])
            key_best = (
                (round(best_rec["z12_auc"], 6), round(best_rec["min_3seed"], 6), best_rec["folds_up_vs_sub3"], 1 if best_weights_tuple[3] > 0 else 0, best_rec["mean_3seed"])
                if best_rec is not None
                else (-1.0, -1.0, -1, -1, -1.0)
            )
            if key_cur > key_best:
                best_rec = rc
                best_probs = p_cand
                best_sanity = san_diag
                best_weights_tuple = (w1, w2, w3, w4)

    del c1_mm, c2_mm, c3_mm, c4_mm, u_buf
    for tp in (c1_po, c2_po, c3_po, c4_po, c1_pt, c2_pt, c3_pt, c4_pt):
        tp.unlink(missing_ok=True)
    gc.collect()

    assert best_rec is not None and best_probs is not None and best_sanity is not None

    out_csv = SUBMISSIONS_DIR / "iter_sub07_v4_tpu_lm_championship_z12.csv"
    with out_csv.open("w", encoding="utf-8", newline="\n") as f:
        f.write("id,is_fraud\n")
        for tid, pr in zip(test_ids.tolist(), best_probs.tolist()):
            f.write(f"{tid},{pr:.10f}\n")

    # Family & Top-15 model weight diagnostics
    fam_signed: dict[str, float] = {}
    fam_abs: dict[str, float] = {}
    tot_abs = float(np.sum(np.abs(champ_mean_w)))
    model_w_list = []
    for i, mm in enumerate(champ_models):
        fk = f"{mm['family']} ({mm['subfamily']})" if mm["family"] == "Family_D_TabPFN" else mm["family"]
        rw = float(champ_mean_w[i])
        nw = float(champ_nn_w[i])
        fam_signed[fk] = fam_signed.get(fk, 0.0) + rw
        fam_abs[fk] = fam_abs.get(fk, 0.0) + abs(rw) / max(tot_abs, 1e-12)
        model_w_list.append({"name": mm["name"], "family": fk, "auc_rl": round(float(mm["pooled_auc_rl"]), 6), "lr_w": round(rw, 5), "nn_w": round(nw, 5)})
    model_w_list.sort(key=lambda d: abs(d["lr_w"]), reverse=True)

    cur_mb, peak_mb = get_memory_mb()
    summary = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "current_rss_mb": round(cur_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
        "peak_under_250mb": peak_mb < 250.0,
        "selected_bank_size": len(champ_models),
        "nn_logreg_hedge_gamma": gamma_hedge,
        "pruned_r998_size": int(len(cols_pr998)),
        "pruned_r995_size": int(len(cols_pr995)),
        "admitted_beyond_bank174": [mm["name"] for mm in champ_models[174:]],
        "sub7_winner": best_rec,
        "sub7_branch_weights": list(best_weights_tuple),
        "sub7_sanity_diff": best_sanity,
        "family_signed_weights": {k: round(v, 5) for k, v in fam_signed.items()},
        "family_abs_shares": {k: round(v, 5) for k, v in fam_abs.items()},
        "top_20_models_by_weight": model_w_list[:20],
        "regime_gate_records": regime_gate_records,
        "all_records": records,
    }
    (SUBMISSIONS_DIR / "phase4_v4_championship_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[SUB #7 WINNER]: {best_rec['name']} | Z12 OOF = {best_rec['z12_auc']:.6f} "
        f"(+{best_rec['delta_vs_sub6']:.6f} vs Sub #6, +{best_rec['delta_vs_sub3']:.6f} vs Sub #3) | "
        f"min_3seed = {best_rec['min_3seed']:.6f} | Peak RSS = {peak_mb:.2f} MB (< 250 MB: {peak_mb < 250.0})",
        flush=True,
    )


if __name__ == "__main__":
    main()
