"""
Final Championship Wave (`Sub #10` & `Sub #11` on `tanluu` ONLY, `< 275 MB` Peak RSS).

Strictly starts from `Anchor180` (`Sub #7` = `0.952713` Nested CV / `0.95343` Live Public LB),
ZERO `PACK_nov26_clean_all9`, `Z1 | Z2 ONLY`:

  - `--stage sub10` (`iter_sub10_anchor180_nov30_pure_z12.csv`):
      Screens 12 verified Nov 27-30 + Tuan GPU clean 5-fold single models on top of `Anchor180`
      (`3/3`-seed & `>= 4/5`-fold gate), then compares pure `SoftRL(1e-3)` vs clean Multi-Geometry
      (`SoftRL + AsymRL + Pruned r<0.998`) on the winning `Anchor180+` bank.
      Verifies `Spearman > 0.9994` & `max |dp| < 0.05` vs `Sub #7`.

  - `--stage sub11` (`iter_sub11_anchor180_plus_monya_gpt2med_z12.csv`):
      Isolated test of `monya1_34m_lm_stack.npz` (STRICTLY `['oof_logit']` / `['test_logit']` ONLY!)
      via both `LogReg` meta-inclusion and conservative `85-94% Sub10 + 6-15% monya1_34m_lm` rank-logit blend.
      Verifies `3/3`-seed & `>= 4/5`-fold lift AND `max |dp| < 0.06` vs `Sub #7`.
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
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import final_day_3config_sprint as sprint
import phase4_v4_tpu_lm_integrator as p4
import validation_suite as vs

ROOT_DIR = Path(__file__).resolve().parents[1]
OOF_DIR = ROOT_DIR / "oof"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
CACHE_CHAMP = OOF_DIR / "iter_rl_cache_v4_champ"
CACHE_V5 = OOF_DIR / "iter_rl_cache_v5"
SPRINT_DIR = OOF_DIR / "iter_rl_cache_v4_sprint"
NOV30_DIR = ROOT_DIR / "notebooks_ref_nov30" / "candidate_oofs"
TUAN_DIR = OOF_DIR / "sovereign_cloud_tuan" / "s6e11-gpu-lm5ep-tabicl-te-v1"

NTR: int = p4.NTR
NTE: int = p4.NTE
SEEDS: tuple[int, ...] = p4.SEEDS


def _load_nov30_candidate(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kind = spec["kind"]
    if kind == "npy":
        o = np.array(np.load(spec["oof_path"], allow_pickle=False), dtype=np.float64, copy=True).ravel()
        t = np.array(np.load(spec["test_path"], allow_pickle=False), dtype=np.float64, copy=True).ravel()
    elif kind == "csv":
        df_o = pd.read_csv(spec["oof_path"], usecols=["id", spec["oof_col"]])
        df_t = pd.read_csv(spec["test_path"], usecols=["id", spec["test_col"]])
        df_o = df_o.sort_values("id").reset_index(drop=True)
        df_t = df_t.sort_values("id").reset_index(drop=True)
        assert int(df_o["id"].iloc[0]) == 0 and int(df_o["id"].iloc[-1]) == NTR - 1
        assert int(df_t["id"].iloc[0]) == NTR and int(df_t["id"].iloc[-1]) == NTR + NTE - 1
        o = df_o[spec["oof_col"]].to_numpy(dtype=np.float64, copy=True)
        t = df_t[spec["test_col"]].to_numpy(dtype=np.float64, copy=True)
        del df_o, df_t
    elif kind == "npz_logit":
        with np.load(spec["npz_path"], allow_pickle=False) as z:
            tid_tr = z["train_id"]
            tid_te = z["test_id"]
            assert int(tid_tr[0]) == 0 and int(tid_tr[-1]) == NTR - 1
            assert int(tid_te[0]) == NTR and int(tid_te[-1]) == NTR + NTE - 1
            # CRITICAL: ONLY oof_logit / test_logit, NEVER test_prob!
            o = np.array(z["oof_logit"], dtype=np.float64, copy=True).ravel()
            t = np.array(z["test_logit"], dtype=np.float64, copy=True).ravel()
    else:
        raise ValueError(f"Unknown candidate kind: {kind}")

    assert len(o) == NTR and len(t) == NTE, f"Shape mismatch for {spec['name']}: {o.shape}, {t.shape}"
    assert np.all(np.isfinite(o)) and np.all(np.isfinite(t)), f"Non-finite values in {spec['name']}"
    return o, t


NOV30_SPECS: list[dict[str, Any]] = [
    {
        "name": "sov_tabiclv2_digte",
        "kind": "npy",
        "oof_path": TUAN_DIR / "sov_tabiclv2_digte_oof.npy",
        "test_path": TUAN_DIR / "sov_tabiclv2_digte_test.npy",
        "source_group": "sov_cloud_tuan_nov30",
        "family": "Family_D_TabPFN",
        "subfamily": "D2_TabICLv2",
    },
    {
        "name": "yekenot_realmlp_nov29",
        "kind": "csv",
        "oof_path": NOV30_DIR / "yekenot__ps-s6-e11-realmlp-pytabkit" / "oof_preds.csv",
        "test_path": NOV30_DIR / "yekenot__ps-s6-e11-realmlp-pytabkit" / "submission.csv",
        "oof_col": "is_fraud",
        "test_col": "is_fraud",
        "source_group": "ext_nov30_clean",
        "family": "Family_C_TabNN",
        "subfamily": "C1_RealMLP",
    },
    {
        "name": "dimitrios_m058_tabm_official_j1_k3",
        "kind": "npy",
        "oof_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "oof_m058_tabm_official_j1_k3.npy",
        "test_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "test_m058_tabm_official_j1_k3.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_C_TabNN",
        "subfamily": "C2_TabM",
    },
    {
        "name": "dimitrios_m055_realmlp_s6e8_mste_k3",
        "kind": "npy",
        "oof_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "oof_m055_realmlp_s6e8_mste_k3.npy",
        "test_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "test_m055_realmlp_s6e8_mste_k3.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_C_TabNN",
        "subfamily": "C1_RealMLP",
    },
    {
        "name": "dimitrios_m053_tabm_official_mste_k3",
        "kind": "npy",
        "oof_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "oof_m053_tabm_official_mste_k3.npy",
        "test_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "test_m053_tabm_official_mste_k3.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_C_TabNN",
        "subfamily": "C2_TabM",
    },
    {
        "name": "dimitrios_m025_fm_hires_v1",
        "kind": "npy",
        "oof_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "oof_m025_fm_hires_v1.npy",
        "test_path": NOV30_DIR / "dimitriostsiakoulias__s6e11-fraud-stack-oof-test-predictions" / "test_m025_fm_hires_v1.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_B_SeqPool",
        "subfamily": "B2_FM_HiRes",
    },
    {
        "name": "next2060_glmboost_pair_cnt",
        "kind": "csv",
        "oof_path": NOV30_DIR / "next2060__s6e11-next2060-oof" / "oof.csv",
        "test_path": NOV30_DIR / "next2060__s6e11-next2060-oof" / "test.csv",
        "oof_col": "glmboost_pair_cnt",
        "test_col": "glmboost_pair_cnt",
        "source_group": "ext_nov30_clean",
        "family": "Family_E_GLMBoost_Trees",
        "subfamily": "E6_Regularized_GLM",
    },
    {
        "name": "next2060_glmboost_cnt",
        "kind": "csv",
        "oof_path": NOV30_DIR / "next2060__s6e11-next2060-oof" / "oof.csv",
        "test_path": NOV30_DIR / "next2060__s6e11-next2060-oof" / "test.csv",
        "oof_col": "glmboost_cnt",
        "test_col": "glmboost_cnt",
        "source_group": "ext_nov30_clean",
        "family": "Family_E_GLMBoost_Trees",
        "subfamily": "E6_Regularized_GLM",
    },
    {
        "name": "sametsssx_cat_token27_d3",
        "kind": "npy",
        "oof_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "oof_cat_token27_d3.npy",
        "test_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "test_cat_token27_d3.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_E_GLMBoost_Trees",
        "subfamily": "E3_CatBoost",
    },
    {
        "name": "sametsssx_cat_token27_d4",
        "kind": "npy",
        "oof_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "oof_cat_token27_d4.npy",
        "test_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "test_cat_token27_d4.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_E_GLMBoost_Trees",
        "subfamily": "E3_CatBoost",
    },
    {
        "name": "sametsssx_lgb_r4_gpt2_token_parts_d2",
        "kind": "npy",
        "oof_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "oof_lgb_r4_gpt2_token_parts_d2.npy",
        "test_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "test_lgb_r4_gpt2_token_parts_d2.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_E_GLMBoost_Trees",
        "subfamily": "E1_LightGBM",
    },
    {
        "name": "sametsssx_lgb_full51_nested_basemargin_v1",
        "kind": "npy",
        "oof_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "oof_lgb_full51_nested_basemargin_v1.npy",
        "test_path": NOV30_DIR / "sametsssx__s6e11-own-oof-members" / "test_lgb_full51_nested_basemargin_v1.npy",
        "source_group": "ext_nov30_clean",
        "family": "Family_E_GLMBoost_Trees",
        "subfamily": "E1_LightGBM",
    },
    {
        "name": "monya1_34m_lm_logit",
        "kind": "npz_logit",
        "npz_path": NOV30_DIR / "monya1__s6e11-34m-lm-oof-pack" / "monya1_34m_lm_stack.npz",
        "source_group": "ext_nov30_tpu_lm",
        "family": "Family_A_LM",
        "subfamily": "A2_Natural_GPT2_Medium",
    },
]


def build_or_load_v5_cache(y: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    """
    Assembles lean `193`-model `oof/iter_rl_cache_v5/` (`< 210 MB` RAM):
      - `0..179`: Exact `Anchor180` (`Sub #7` = `0.95343` LB)
      - `180..191`: 12 verified clean Nov 27-30 + Tuan GPU 5-fold single models
      - `192`: `monya1_34m_lm_logit` (isolated TPU GPT-2 Medium `oof_logit`/`test_logit` ONLY)
    """
    CACHE_V5.mkdir(parents=True, exist_ok=True)
    man_p = CACHE_V5 / "bank_manifest.json"
    m_tot = 180 + len(NOV30_SPECS)  # 193
    req_bins = [
        CACHE_V5 / "oof_rl_f32.bin",
        CACHE_V5 / "test_nref_rl_f32.bin",
        CACHE_V5 / "oof_soft1e3_f32.bin",
        CACHE_V5 / "test_soft1e3_f32.bin",
    ]
    if man_p.is_file() and all(p.is_file() for p in req_bins):
        meta = json.loads(man_p.read_text(encoding="utf-8"))
        if meta.get("n_models") == m_tot and (CACHE_V5 / "oof_rl_f32.bin").stat().st_size == NTR * m_tot * 4:
            print(f"[CacheV5] Loaded verified {m_tot}-model cache in <0.1s.", flush=True)
            return meta

    t0 = time.perf_counter()
    meta_champ = json.loads((CACHE_CHAMP / "bank_manifest.json").read_text(encoding="utf-8"))
    models_champ = meta_champ["models"]
    m_champ = meta_champ["n_models"]  # 184
    cols_anchor180 = np.load(SPRINT_DIR / "config1_cols_champ.npy").astype(np.int64)
    assert len(cols_anchor180) == 180

    tmp_o = CACHE_V5 / "_tmp13_o.bin"
    tmp_t = CACHE_V5 / "_tmp13_t.bin"
    tmp_tn = CACHE_V5 / "_tmp13_tn.bin"

    new_models: list[dict[str, Any]] = []
    print(f"[CacheV5] Extracting & rank-logit normalizing {len(NOV30_SPECS)} Nov 27-30 + Tuan models...", flush=True)
    with tmp_o.open("wb") as fo, tmp_t.open("wb") as ft, tmp_tn.open("wb") as ftn:
        for spec in NOV30_SPECS:
            o_arr, t_arr = _load_nov30_candidate(spec)
            zo = p4.to_oof_rl(o_arr, folds)
            zt = p4.to_test_rl(t_arr)
            ztn = p4.to_test_nref_rl(t_arr)
            fo.write(zo.astype(np.float32).tobytes())
            ft.write(zt.astype(np.float32).tobytes())
            ftn.write(ztn.astype(np.float32).tobytes())
            p_auc = float(roc_auc_score(y, zo))
            f_aucs = [float(roc_auc_score(y[folds == k], zo[folds == k])) for k in range(5)]
            print(f"    + {spec['name']:44s} | RL_AUC={p_auc:.6f} | fam={spec['family']}", flush=True)
            new_models.append(
                {
                    "idx": 180 + len(new_models),
                    "name": spec["name"],
                    "source_group": spec["source_group"],
                    "family": spec["family"],
                    "subfamily": spec["subfamily"],
                    "pooled_auc_rl": p_auc,
                    "mean_fold_auc": float(np.mean(f_aucs)),
                    "fold_aucs": f_aucs,
                }
            )
            del o_arr, t_arr, zo, zt, ztn
            gc.collect()

    n_new = len(NOV30_SPECS)

    def _stitch(src_bin: Path, col_new_bin: Path, n_rows: int, out_rl: Path, out_s1e3: Path | None) -> None:
        with col_new_bin.open("rb") as fcn:
            fo_rl = out_rl.open("wb")
            fo_s1 = out_s1e3.open("wb") if out_s1e3 is not None else None
            try:
                for r0, r1, X180 in p4.stream_f32(src_bin, n_rows, m_champ, cols=cols_anchor180, chunk_rows=8_192):
                    nr = r1 - r0
                    buf = np.empty((nr, m_tot), dtype=np.float32)
                    buf[:, :180] = X180
                    for j in range(n_new):
                        fcn.seek((j * n_rows + r0) * 4)
                        buf[:, 180 + j] = np.fromfile(fcn, dtype=np.float32, count=nr)
                    fo_rl.write(buf.tobytes())
                    if fo_s1 is not None:
                        s1 = p4.soft_from_uniform_rl(buf.astype(np.float64), 1e-3).astype(np.float32)
                        fo_s1.write(s1.tobytes())
                        del s1
                    del buf, X180
                    gc.collect()
            finally:
                fo_rl.close()
                if fo_s1 is not None:
                    fo_s1.close()

    _stitch(CACHE_CHAMP / "oof_rl_f32.bin", tmp_o, NTR, CACHE_V5 / "oof_rl_f32.bin", CACHE_V5 / "oof_soft1e3_f32.bin")
    _stitch(CACHE_CHAMP / "test_nref_rl_f32.bin", tmp_tn, NTE, CACHE_V5 / "test_nref_rl_f32.bin", None)
    # Build test_soft1e3 from test_nref_rl + tmp_t (matching Anchor180's test_soft1e3 exactly!)
    with tmp_t.open("rb") as fct:
        with (CACHE_V5 / "test_soft1e3_f32.bin").open("wb") as fo_ts1:
            for r0, r1, X180_s1 in p4.stream_f32(CACHE_CHAMP / "test_soft1e3_f32.bin", NTE, m_champ, cols=cols_anchor180, chunk_rows=8_192):
                nr = r1 - r0
                buf = np.empty((nr, m_tot), dtype=np.float32)
                buf[:, :180] = X180_s1
                for j in range(n_new):
                    fct.seek((j * NTE + r0) * 4)
                    raw_zt = np.fromfile(fct, dtype=np.float32, count=nr).astype(np.float64)
                    buf[:, 180 + j] = p4.soft_from_uniform_rl(raw_zt, 1e-3).astype(np.float32)
                fo_ts1.write(buf.tobytes())
                del buf, X180_s1
                gc.collect()

    tmp_o.unlink(missing_ok=True)
    tmp_t.unlink(missing_ok=True)
    tmp_tn.unlink(missing_ok=True)

    final_models = []
    for new_i, old_i in enumerate(cols_anchor180.tolist()):
        mc = dict(models_champ[old_i])
        mc["idx"] = new_i
        final_models.append(mc)
    final_models.extend(new_models)

    meta_out = {"n_models": m_tot, "models": final_models}
    man_p.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    _, pk = p4.get_memory_mb()
    print(f"[CacheV5] Built {m_tot}-model cache in {time.perf_counter()-t0:.1f}s | Peak RSS={pk:.1f} MB", flush=True)
    return meta_out


def _hedge_rl(lr_raw: np.ndarray, nn_raw: np.ndarray, gamma: float, inner_folds: np.ndarray) -> np.ndarray:
    out = np.empty_like(lr_raw)
    for si in range(len(SEEDS)):
        rs = (1.0 - gamma) * lr_raw[si].astype(np.float64) + gamma * nn_raw[si].astype(np.float64)
        for fi in range(5):
            vm = inner_folds[si] == fi
            uv = (rankdata(rs[vm], method="average") - 0.5) / float(np.sum(vm))
            out[si, vm] = logit(np.clip(uv, 1e-12, 1.0 - 1e-12)).astype(np.float32)
        del rs
    return out


def _check_sub7_sanity(probs: np.ndarray, p_sub7: np.ndarray, min_sp: float, max_dp_limit: float) -> dict[str, Any]:
    sp = float(spearmanr(probs, p_sub7).statistic)
    ad = np.abs(probs - p_sub7)
    mx = float(np.max(ad))
    diag = {
        "spearman_vs_sub7": round(sp, 6),
        "mean_abs_diff_vs_sub7": round(float(np.mean(ad)), 6),
        "p99_abs_diff_vs_sub7": round(float(np.quantile(ad, 0.99)), 6),
        "max_abs_diff_vs_sub7": round(mx, 6),
        "rows_gt_0.05_vs_sub7": int(np.sum(ad > 0.05)),
        "passed": bool(sp > min_sp and mx < max_dp_limit),
    }
    return diag


def run_sub10() -> dict[str, Any]:
    t0 = time.perf_counter()
    aux = sprint.load_aux_data()
    y, folds, z12_tr, z12_te = aux["y"], aux["folds"], aux["z12_tr"], aux["z12_te"]
    p_sub7 = np.load(SPRINT_DIR / "p_sub7.npy")
    inner_folds = sprint.build_inner_folds(y)

    meta = build_or_load_v5_cache(y, folds)
    models_all = meta["models"]
    m_tot = meta["n_models"]  # 193
    name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_all}

    oof_s1 = CACHE_V5 / "oof_soft1e3_f32.bin"
    test_s1 = CACHE_V5 / "test_soft1e3_f32.bin"
    oof_rl = CACHE_V5 / "oof_rl_f32.bin"
    test_nr = CACHE_V5 / "test_nref_rl_f32.bin"

    cols_180 = np.arange(180, dtype=np.int64)
    gamma = 0.08

    print("\n=== SUB #10 STEP 1: ANCHOR180 BASELINE + SCREEN 12 CLEAN NOV 27-30 & TUAN SINGLE MODELS ===", flush=True)
    nn_180 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_180, y, inner_folds, C=0.01, nonneg=True, max_iter=5)
    lr_180 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_180, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
    rl_180 = _hedge_rl(lr_180["raw_oofs"], nn_180["raw_oofs"], gamma, inner_folds)
    rc_180 = p4.score_z12_only("Anchor180_Base_SoftRL_92LR_08NNLR_Z12", rl_180, y, folds, z12_tr, ref=p4.SUB6_REF)
    del rl_180
    gc.collect()

    screen_groups: list[tuple[str, list[int]]] = [
        ("G1_Sov_TabICLv2_DigTE", [name_to_idx["sov_tabiclv2_digte"]]),
        ("G2_Yekenot_RealMLP_Nov29", [name_to_idx["yekenot_realmlp_nov29"]]),
        ("G3a_Dimitrios_FM_HiRes", [name_to_idx["dimitrios_m025_fm_hires_v1"]]),
        ("G3b_Dimitrios_TabM_RealMLP_3", [name_to_idx[n] for n in ("dimitrios_m058_tabm_official_j1_k3", "dimitrios_m055_realmlp_s6e8_mste_k3", "dimitrios_m053_tabm_official_mste_k3")]),
        ("G4_Next2060_CntGLM_2", [name_to_idx["next2060_glmboost_pair_cnt"], name_to_idx["next2060_glmboost_cnt"]]),
        ("G5_Sametsssx_Clean5F_4", [name_to_idx[n] for n in ("sametsssx_cat_token27_d3", "sametsssx_cat_token27_d4", "sametsssx_lgb_r4_gpt2_token_parts_d2", "sametsssx_lgb_full51_nested_basemargin_v1")]),
    ]

    gate_records = []
    admitted_idxs: list[int] = []
    for g_name, g_idxs in screen_groups:
        c_try = np.concatenate([cols_180, np.array(g_idxs, dtype=np.int64)])
        m_try = len(c_try)
        th_init = np.zeros((3, 5, m_try + 1), dtype=np.float64)
        th_init[:, :, :180] = lr_180["theta"][:, :, :180]
        th_init[:, :, m_try] = lr_180["theta"][:, :, 180]
        lr_try = p4.fit_15fold_lowmem(oof_s1, None, m_tot, c_try, y, inner_folds, C=0.02, nonneg=False, theta_init=th_init, max_iter=4)
        rl_try = _hedge_rl(lr_try["raw_oofs"], nn_180["raw_oofs"], gamma, inner_folds)
        rc_g = p4.score_z12_only(f"Gate + {g_name}", rl_try, y, folds, z12_tr, ref=rc_180)
        rc_g["lr_weights_new"] = [round(float(x), 5) for x in lr_try["mean_w"][180:]]
        d_cv = rc_g["z12_auc"] - rc_180["z12_auc"]
        d_min = rc_g["min_3seed"] - rc_180["min_3seed"]
        s_up = sum(1 for s in SEEDS if rc_g["seed_aucs"][int(s)] > rc_180["seed_aucs"][int(s)])
        f_up = sum(1 for k in range(5) if rc_g["fold_aucs_z12"][k] > rc_180["fold_aucs_z12"][k])
        passed = (s_up == 3 and f_up >= 4 and d_cv > 1.5e-6 and d_min > 1.0e-6)
        rc_g["gate_vs_anchor180"] = {"d_cv": round(d_cv, 6), "d_min3s": round(d_min, 6), "seeds_up": s_up, "folds_up": f_up, "passed": passed}
        print(f"      -> vs Anchor180: dCV={d_cv:+.6f}, dMin3s={d_min:+.6f}, {s_up}/3s, {f_up}/5f, w={rc_g['lr_weights_new']} -> {'ADMIT' if passed else 'REJECT'}", flush=True)
        gate_records.append(rc_g)
        if passed:
            admitted_idxs.extend(g_idxs)
        del rl_try, lr_try
        gc.collect()

    admitted_idxs = sorted(set(admitted_idxs))
    if len(admitted_idxs) > 0:
        cols_v5 = np.concatenate([cols_180, np.array(admitted_idxs, dtype=np.int64)])
        print(f"\n  >>> ADMITTED {len(admitted_idxs)} clean Nov 27-30 / Tuan models into V5 Bank ({len(cols_v5)} total): {[models_all[i]['name'] for i in admitted_idxs]}", flush=True)
        mc = len(cols_v5)
        nn_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
        nn_init[:, :, :180] = nn_180["theta"][:, :, :180]
        nn_init[:, :, mc] = nn_180["theta"][:, :, 180]
        lr_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
        lr_init[:, :, :180] = lr_180["theta"][:, :, :180]
        lr_init[:, :, mc] = lr_180["theta"][:, :, 180]
        del nn_180, lr_180
        gc.collect()
        nn_v5 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_v5, y, inner_folds, C=0.01, nonneg=True, theta_init=nn_init, max_iter=4)
        lr_b1 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_v5, y, inner_folds, C=0.02, nonneg=False, theta_init=lr_init, max_iter=5)
    else:
        print("\n  --- No Nov 27-30 group passed strict 3/3-seed & >=4/5-fold gate over Anchor180; keeping clean Anchor180!", flush=True)
        cols_v5 = cols_180
        nn_v5 = nn_180
        lr_b1 = lr_180

    models_v5 = [models_all[int(c)] for c in cols_v5]
    sprint.assert_no_blacklisted_models(models_v5)

    # Save V5 bank cols + NN_LR raw arrays for Sub #11 reuse
    np.save(CACHE_V5 / "sub10_cols.npy", cols_v5)
    np.save(CACHE_V5 / "sub10_nn_raw_oof_f32.npy", nn_v5["raw_oofs"])
    np.save(CACHE_V5 / "sub10_nn_raw_te_f64.npy", nn_v5["test_score"])
    np.save(CACHE_V5 / "sub10_b1_theta.npy", lr_b1["theta"])

    raw_nn = nn_v5["raw_oofs"]
    te_nn = nn_v5["test_score"]
    b1_theta = lr_b1["theta"].copy()

    print(f"\n=== SUB #10 STEP 2: PURE SoftRL vs CLEAN MULTI-GEOMETRY ON {len(cols_v5)}-MODEL BANK (ZERO PACK_nov26!) ===", flush=True)
    # B1: Pure SoftRL(1e-3) + 8% NN_LR
    b1_oof = _hedge_rl(lr_b1["raw_oofs"], raw_nn, gamma, inner_folds)
    b1_te = p4.to_test_nref_rl((1.0 - gamma) * lr_b1["test_score"] + gamma * te_nn)
    np.save(CACHE_V5 / "v5_b1_oof.npy", b1_oof)
    np.save(CACHE_V5 / "v5_b1_te.npy", b1_te)
    rc_b1 = p4.score_z12_only("V5_B1_PureSoftRL_92LR_08NNLR_Z12", b1_oof, y, folds, z12_tr, ref=rc_180)
    del lr_b1, b1_oof
    gc.collect()

    # B2: AsymRL(0.012, 8e-4) + 8% NN_LR
    lr_b2 = p4.fit_15fold_lowmem(oof_rl, test_nr, m_tot, cols_v5, y, inner_folds, C=0.02, nonneg=False, use_asym=True, theta_init=b1_theta, max_iter=5)
    del b1_theta
    b2_oof = _hedge_rl(lr_b2["raw_oofs"], raw_nn, gamma, inner_folds)
    b2_te = p4.to_test_nref_rl((1.0 - gamma) * lr_b2["test_score"] + gamma * te_nn)
    np.save(CACHE_V5 / "v5_b2_oof.npy", b2_oof)
    np.save(CACHE_V5 / "v5_b2_te.npy", b2_te)
    rc_b2 = p4.score_z12_only("V5_B2_AsymRL_92LR_08NNLR_Z12", b2_oof, y, folds, z12_tr, ref=rc_180)
    del lr_b2, b2_oof
    gc.collect()

    # B3: Pruned(r < 0.998) + 8% NN_LR
    must_keep = {
        name_to_idx["davut_gpt2_tpu_s2027_8ep_lse"],
        name_to_idx["sov_compact_lm_poe"],
        name_to_idx["tabpfn35_350k"],
        name_to_idx["tabiclv2_strat_ens"],
        name_to_idx["tabiclv2_100k_s0"],
        name_to_idx["xiffly_10_xgb_freq_block"],
        name_to_idx["xiffly_01_xgb_token_plan_v0"],
    }
    for idx_new in admitted_idxs:
        must_keep.add(idx_new)
    cols_pr998 = p4.select_pruned_strided_lowmem(oof_s1, m_tot, cols_v5, models_all, must_keep, corr_threshold=0.998, protect_minority_fams=False)
    lr_b3 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_pr998, y, inner_folds, C=0.02, nonneg=False, max_iter=6)
    b3_oof = _hedge_rl(lr_b3["raw_oofs"], raw_nn, gamma, inner_folds)
    b3_te = p4.to_test_nref_rl((1.0 - gamma) * lr_b3["test_score"] + gamma * te_nn)
    np.save(CACHE_V5 / "v5_b3_oof.npy", b3_oof)
    np.save(CACHE_V5 / "v5_b3_te.npy", b3_te)
    rc_b3 = p4.score_z12_only(f"V5_B3_Pruned{len(cols_pr998)}_r0.998_92LR_08NNLR_Z12", b3_oof, y, folds, z12_tr, ref=rc_180)
    del lr_b3, b3_oof, nn_v5, raw_nn, te_nn
    gc.collect()

    b1_mm = np.load(CACHE_V5 / "v5_b1_oof.npy", mmap_mode="r")
    b2_mm = np.load(CACHE_V5 / "v5_b2_oof.npy", mmap_mode="r")
    b3_mm = np.load(CACHE_V5 / "v5_b3_oof.npy", mmap_mode="r")
    t1 = np.load(CACHE_V5 / "v5_b1_te.npy")
    t2 = np.load(CACHE_V5 / "v5_b2_te.npy")
    t3 = np.load(CACHE_V5 / "v5_b3_te.npy")

    arms = [
        ("V5_A_PureSoftRL_100_00_00_Z12", (1.00, 0.00, 0.00)),
        ("V5_B_MultiGeom_45Soft_35Asym_20Pr998_Z12", (0.45, 0.35, 0.20)),
        ("V5_C_MultiGeom_60Soft_25Asym_15Pr998_Z12", (0.60, 0.25, 0.15)),
        ("V5_D_SoftAsym_55Soft_45Asym_00Pr998_Z12", (0.55, 0.45, 0.00)),
    ]

    arm_records = []
    best_arm = None
    u_buf = np.empty((len(SEEDS), NTR), dtype=np.float32)

    for a_name, (w1, w2, w3) in arms:
        u_buf[:] = np.float32(w1) * b1_mm
        if w2 > 0:
            u_buf += np.float32(w2) * b2_mm
        if w3 > 0:
            u_buf += np.float32(w3) * b3_mm
        u_te = w1 * t1 + w2 * t2 + w3 * t3
        rc = p4.score_z12_only(a_name, u_buf, y, folds, z12_tr, ref=rc_180)
        s_fl = p4.apply_order_preserving_zone_floor(u_te, z12_te)
        p_te = (rankdata(s_fl, method="average") - 0.5) / float(len(s_fl))
        s7 = _check_sub7_sanity(p_te, p_sub7, min_sp=0.9994, max_dp_limit=0.05)
        rc["sub7_sanity"] = s7
        print(f"      -> vs Sub #7: sp={s7['spearman_vs_sub7']}, max_dp={s7['max_abs_diff_vs_sub7']}, passed={s7['passed']}", flush=True)
        arm_records.append(rc)

        key = (1 if s7["passed"] else 0, round(rc["z12_auc"], 6), round(rc["min_3seed"], 6), rc["mean_3seed"])
        if best_arm is None or key > best_arm[0]:
            best_arm = (key, a_name, (w1, w2, w3), rc, u_buf.copy(), u_te.copy(), p_te)

    del b1_mm, b2_mm, b3_mm, u_buf
    gc.collect()

    assert best_arm is not None
    _, win_name, win_w, win_rc, win_oof, win_te, win_probs = best_arm

    np.save(CACHE_V5 / "sub10_win_oof_rl_f32.npy", win_oof)
    np.save(CACHE_V5 / "sub10_win_te_rl_f64.npy", win_te)
    np.save(CACHE_V5 / "p_sub10.npy", win_probs)

    out_csv = SUBMISSIONS_DIR / "iter_sub10_anchor180_nov30_pure_z12.csv"
    notes = (
        f"R10 V5 {win_name} ({len(cols_v5)} models: Anchor180 + {len(admitted_idxs)} clean Nov27-30/Tuan single models, "
        f"ZERO PACK_nov26, Z1|Z2 ONLY) | OOF={win_rc['z12_auc']:.6f} (dR7={win_rc['z12_auc']-rc_180['z12_auc']:+.6f}, "
        f"sp_R7={win_rc['sub7_sanity']['spearman_vs_sub7']}, max_dp_R7={win_rc['sub7_sanity']['max_abs_diff_vs_sub7']})"
    )
    audit = sprint.write_and_validate_submission(
        out_csv, aux["test_ids"], win_probs, win_rc["z12_auc"], notes, aux["p_sub3"], aux["p_sub6"], p_extra_ref=("sub7", p_sub7)
    )
    _, pk = p4.get_memory_mb()
    res = {
        "stage": "sub10",
        "csv_path": str(out_csv),
        "bank_size": int(len(cols_v5)),
        "admitted_nov30_models": [models_all[i]["name"] for i in admitted_idxs],
        "anchor180_ref": rc_180,
        "winner_name": win_name,
        "winner_weights": list(win_w),
        "winner_metrics": win_rc,
        "gate_records": gate_records,
        "branch_metrics": [rc_b1, rc_b2, rc_b3],
        "arm_records": arm_records,
        "sanity_diff": audit["sanity_diff"],
        "validation_sha256": audit["validation"]["sha256"],
        "peak_rss_mb": round(pk, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (SUBMISSIONS_DIR / "wave_v5_sub10_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[SUB #10 READY]: {out_csv.name} | Winner={win_name} | CV={win_rc['z12_auc']:.6f} | Peak RSS={pk:.1f} MB", flush=True)
    return res


def run_sub11() -> dict[str, Any]:
    t0 = time.perf_counter()
    aux = sprint.load_aux_data()
    y, folds, z12_tr, z12_te = aux["y"], aux["folds"], aux["z12_tr"], aux["z12_te"]
    p_sub7 = np.load(SPRINT_DIR / "p_sub7.npy")
    p_sub10 = np.load(CACHE_V5 / "p_sub10.npy")
    inner_folds = sprint.build_inner_folds(y)

    meta = build_or_load_v5_cache(y, folds)
    models_all = meta["models"]
    m_tot = meta["n_models"]  # 193
    name_to_idx = {mm["name"]: int(mm["idx"]) for mm in models_all}
    idx_monya = name_to_idx["monya1_34m_lm_logit"]

    cols_sub10 = np.load(CACHE_V5 / "sub10_cols.npy").astype(np.int64)
    sub10_oof = np.load(CACHE_V5 / "sub10_win_oof_rl_f32.npy")
    sub10_te = np.load(CACHE_V5 / "sub10_win_te_rl_f64.npy")
    sub10_res = json.loads((SUBMISSIONS_DIR / "wave_v5_sub10_results.json").read_text(encoding="utf-8"))
    ref_sub10 = sub10_res["winner_metrics"]
    ref_sub10["seed_aucs"] = {int(k): float(v) for k, v in ref_sub10["seed_aucs"].items()}
    ref_180 = sub10_res["anchor180_ref"]
    ref_180["seed_aucs"] = {int(k): float(v) for k, v in ref_180["seed_aucs"].items()}

    oof_s1 = CACHE_V5 / "oof_soft1e3_f32.bin"
    test_s1 = CACHE_V5 / "test_soft1e3_f32.bin"
    gamma = 0.08

    print(f"\n=== SUB #11: ISOLATED `monya1_34m_lm_logit` (oof_logit/test_logit ONLY) ON TOP OF SUB #10 ({len(cols_sub10)} models, CV={ref_sub10['z12_auc']:.6f}) ===", flush=True)

    # Extract monya1_34m_lm rank-logit OOF & Test directly from V5 cache
    mon_oof_1d = np.empty(NTR, dtype=np.float32)
    for r0, r1, Xc in p4.stream_f32(CACHE_V5 / "oof_rl_f32.bin", NTR, m_tot, cols=np.array([idx_monya], dtype=np.int64), chunk_rows=8_192):
        mon_oof_1d[r0:r1] = Xc[:, 0]
    mon_te_1d = np.empty(NTE, dtype=np.float64)
    for r0, r1, Xc in p4.stream_f32(CACHE_V5 / "test_nref_rl_f32.bin", NTE, m_tot, cols=np.array([idx_monya], dtype=np.int64), chunk_rows=8_192):
        mon_te_1d[r0:r1] = Xc[:, 0].astype(np.float64)
    mon_oof_3s = np.broadcast_to(mon_oof_1d[None, :], (len(SEEDS), NTR)).copy()

    # M1: Direct LogReg + 8% NN_LR inclusion of monya1_34m_lm_logit into Sub #10 bank
    cols_m1 = np.concatenate([cols_sub10, np.array([idx_monya], dtype=np.int64)])
    mc = len(cols_m1)
    nn_sub10_raw_o = np.load(CACHE_V5 / "sub10_nn_raw_oof_f32.npy")
    nn_sub10_raw_t = np.load(CACHE_V5 / "sub10_nn_raw_te_f64.npy")
    b1_theta = np.load(CACHE_V5 / "sub10_b1_theta.npy")
    th_init = np.zeros((3, 5, mc + 1), dtype=np.float64)
    th_init[:, :, : len(cols_sub10)] = b1_theta[:, :, : len(cols_sub10)]
    th_init[:, :, mc] = b1_theta[:, :, len(cols_sub10)]
    del b1_theta

    nn_m1 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_m1, y, inner_folds, C=0.01, nonneg=True, max_iter=5)
    lr_m1 = p4.fit_15fold_lowmem(oof_s1, test_s1, m_tot, cols_m1, y, inner_folds, C=0.02, nonneg=False, theta_init=th_init, max_iter=5)
    m1_oof = _hedge_rl(lr_m1["raw_oofs"], nn_m1["raw_oofs"], gamma, inner_folds)
    m1_te = p4.to_test_nref_rl((1.0 - gamma) * lr_m1["test_score"] + gamma * nn_m1["test_score"])
    mon_lr_w = float(lr_m1["mean_w"][-1])
    mon_nn_w = float(nn_m1["mean_w"][-1])
    print(f"  [M1 Meta-Inclusion] monya1_34m_lm_logit weights: LR_w={mon_lr_w:.5f}, NN_w={mon_nn_w:.5f}", flush=True)
    del lr_m1, nn_m1, nn_sub10_raw_o, nn_sub10_raw_t
    gc.collect()

    candidates: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("M1_MetaIncluded_Sub10Bank_Plus_Monya34M_SoftRL_Z12", m1_oof, m1_te),
    ]
    for w_mon in (0.06, 0.08, 0.10, 0.12, 0.15):
        candidates.append(
            (
                f"M2_RLBlend_{int(round((1-w_mon)*100))}Sub10_{int(round(w_mon*100))}Monya34M_Z12",
                (np.float32(1.0 - w_mon) * sub10_oof + np.float32(w_mon) * mon_oof_3s).astype(np.float32),
                (1.0 - w_mon) * sub10_te + w_mon * mon_te_1d,
            )
        )
    # M3: 50/50 blend of MetaIncluded (M1) + 90/10 RLBlend
    candidates.append(
        (
            "M3_Hybrid_50MetaInc_50RLBlend90_10_Monya34M_Z12",
            (np.float32(0.50) * m1_oof + np.float32(0.45) * sub10_oof + np.float32(0.05) * mon_oof_3s).astype(np.float32),
            0.50 * m1_te + 0.45 * sub10_te + 0.05 * mon_te_1d,
        )
    )

    records = []
    best = None
    for cname, coof, cte in candidates:
        rc = p4.score_z12_only(cname, coof, y, folds, z12_tr, ref=ref_sub10)
        s_fl = p4.apply_order_preserving_zone_floor(cte, z12_te)
        p_te = (rankdata(s_fl, method="average") - 0.5) / float(len(s_fl))
        s7 = _check_sub7_sanity(p_te, p_sub7, min_sp=0.9990, max_dp_limit=0.06)
        d_s10 = rc["z12_auc"] - ref_sub10["z12_auc"]
        s_up = sum(1 for s in SEEDS if rc["seed_aucs"][int(s)] > ref_sub10["seed_aucs"][int(s)])
        f_up = sum(1 for k in range(5) if rc["fold_aucs_z12"][k] > ref_sub10["fold_aucs_z12"][k])
        rc["vs_sub10"] = {"d_cv": round(d_s10, 6), "seeds_up": s_up, "folds_up": f_up}
        rc["sub7_sanity"] = s7
        print(f"      -> vs Sub #10: dCV={d_s10:+.6f} ({s_up}/3s, {f_up}/5f) | vs Sub #7: sp={s7['spearman_vs_sub7']}, max_dp={s7['max_abs_diff_vs_sub7']} (pass<0.06={s7['passed']})", flush=True)
        records.append(rc)

        gate_ok = (s_up == 3 and f_up >= 4 and d_s10 > 0.0 and s7["passed"])
        key = (1 if gate_ok else 0, 1 if s7["passed"] else 0, round(rc["z12_auc"], 6), round(rc["min_3seed"], 6))
        if best is None or key > best[0]:
            best = (key, gate_ok, cname, rc, p_te)

    assert best is not None
    _, gate_ok, win_name, win_rc, win_probs = best

    out_csv = SUBMISSIONS_DIR / "iter_sub11_anchor180_plus_monya_gpt2med_z12.csv"
    notes = (
        f"R11 V5 {win_name} (monya1_34m_lm oof_logit/test_logit ONLY, Z1|Z2 ONLY, gate_ok={gate_ok}) "
        f"| OOF={win_rc['z12_auc']:.6f} (dR10={win_rc['vs_sub10']['d_cv']:+.6f}, max_dp_R7={win_rc['sub7_sanity']['max_abs_diff_vs_sub7']})"
    )
    audit = sprint.write_and_validate_submission(
        out_csv, aux["test_ids"], win_probs, win_rc["z12_auc"], notes, aux["p_sub3"], aux["p_sub6"], p_extra_ref=("sub10", p_sub10)
    )
    _, pk = p4.get_memory_mb()
    res = {
        "stage": "sub11",
        "csv_path": str(out_csv),
        "gate_ok": gate_ok,
        "monya_meta_weights": {"lr_w": round(mon_lr_w, 5), "nn_w": round(mon_nn_w, 5)},
        "winner_name": win_name,
        "winner_metrics": win_rc,
        "all_candidates": records,
        "sanity_diff": audit["sanity_diff"],
        "validation_sha256": audit["validation"]["sha256"],
        "peak_rss_mb": round(pk, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (SUBMISSIONS_DIR / "wave_v5_sub11_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[SUB #11 READY]: {out_csv.name} | Winner={win_name} | gate_ok={gate_ok} | CV={win_rc['z12_auc']:.6f} | Peak RSS={pk:.1f} MB", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Championship Wave V5 (Sub #10 & Sub #11)")
    parser.add_argument("--stage", required=True, choices=["sub10", "sub11"])
    args = parser.parse_args()
    if args.stage == "sub10":
        run_sub10()
    elif args.stage == "sub11":
        run_sub11()


if __name__ == "__main__":
    main()
