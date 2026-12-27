#!/usr/bin/env python3
"""
S6E11 Wave 6 Error-Pocket Specialist Kernel 2: Higher-Order 3-Way GAM, Depth-5/6 CatBoost, L5 LGB & Regime-Gated MoE NN
  - Targets Higher-Order 3-Way Non-Additive Fraud Patterns & Continuous Ratio Blind Spots (~30-35 min on Dual T4):
      1) High-Signal 3-Way Categorical/Flag/Quantized Keys, GPT-2 BPE Trigrams (`amount_usd`, `account_balance_usd`,
         `hours_since_last_txn`, `distance_from_home_km`), and Quantized Continuous Ratios:
           * Explicit domain candidates (`auth_x_channel_x_device`, `foreign_x_ip_x_vpn`, `cat_x_auth_x_cvv`,
             `cat_x_flag_pattern`, `BPE_trigram` on floats, quantized ratio crosses)
           * Exhaustive compact 3-way cube scan (`txn_bin x q8:hours_since_last_txn x q8:velocity_score`,
             `merchant_category x q8:amount_usd x q8:merchant_risk_score`, etc.)
         Screened STRICTLY inside each outer fold `a` via Deviance `G-test`:
           - `G_vs_1way - 2.0 * df_1way > 30.0` AND (for 3-way cubes) irreducible 3-way excess
             `min_{subpair} (G_vs_pair_plus_3rd - 2.0 * df_pair) > 20.0` so zero 2-way piggybackers or noisy keys enter!
      2) Exact Continuous Domain Ratios + Outer-Fold Piecewise-Linear GAM Splines:
           * `amount / (balance + 10.0)`, `log1p(amount) - log1p(balance)`, `amount / (hours_since_last_txn + 0.5)`,
             `velocity / (merchant_risk + 5.0)`, `txn_24h / (hours_since_last_txn + 1.0)`,
             `velocity * merchant_risk`, `distance / (hours_since_last_txn + 0.5)`, `cvv + prior_disputes`.
      3) True 1-Seed Coupled (`4` seeds `s_enc in 0..3` + `1.25x` 700k refits) Models:
           * `spec3w_glm`: 4-seed coupled 3-Way Generalized Additive Model (`Ze20_s + Zg_s + Zw3_s + Ratio GAM Splines`).
           * `spec3w_cat_d5d6_bag4`: Dual-T4 GPU CatBoost `depth=5` & `depth=6` residual boosters around `z_3w_glm`.
           * `spec3w_lgb_l5_bag4`: 4-seed `num_leaves=5` (allowing depth-3 / 3-way splits!) LightGBM residual booster.
           * `spec3w_gated_res_mlp_bag4`: Regime-Gated 4-Expert Mixture-of-Experts Residual Neural Network around `z_3w_glm`
             where a `CLEAN/ALERT + Continuous Ratio` gating router blends 4 GhostBatchNorm specialist residual MLPs!

Slug: tanluu/s6e11-gpu-3way-gam-nn-spec-v1
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import ks_2samp, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

T0 = time.time()
KERNEL_SLUG = "tanluu/s6e11-gpu-3way-gam-nn-spec-v1"
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", ".")
os.makedirs(OUT_DIR, exist_ok=True)
NJOBS = max(1, os.cpu_count() or 4)

NTR_EXPECTED = 699960
NTE_EXPECTED = 299984
POS_EXPECTED = 11689
EXPECTED_VAL_SUMS = [49084416611, 48964201180, 49022199286, 49005944928, 48894888815]

TARGET = "is_fraud"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]
INTS = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]
FLOATS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
SKEW_NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "account_balance_usd",
    "cvv_retry_count",
    "prior_disputes",
]
FEATS = NUMS + FLAGS + CATS
POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1 = ["velocity_score", "merchant_risk_score"]

MEGAYAK_JOINTS = [
    ("j_category_risk", ("merchant_category", "merchant_risk_score")),
    ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
    ("j_category_amount", ("merchant_category", "q:amount_usd")),
    ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
    ("j_category_age", ("merchant_category", "customer_age")),
    ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
    ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
    ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
]

EXCLUDED_PAIRS = {frozenset(cols) for _, cols in MEGAYAK_JOINTS} | {
    frozenset(("channel", "device_type")),
    frozenset(("auth_method", "cvv_retry_count")),
}

METRICS_REGISTRY = {
    "kernel_slug": KERNEL_SLUG,
    "models": {},
    "discovered_3way_keys_fold0": [],
}


def log(*args):
    print(f"[{time.time() - T0:7.1f}s]", *args, flush=True)


def locate_input_file(filename: str, required: bool = True) -> str:
    search_roots = ["/kaggle/input", os.environ.get("INPUT_DIR", ""), "data"]
    candidates = []
    for root in search_roots:
        if root and os.path.isdir(root):
            for dirpath, _, filenames in os.walk(root):
                if filename in filenames:
                    candidates.append(os.path.join(dirpath, filename))
    if not candidates:
        if required:
            raise FileNotFoundError(f"Could not locate {filename}")
        return ""
    comp_hits = [p for p in candidates if "playground-series-s6e11" in p.replace("\\", "/")]
    chosen = sorted(comp_hits)[0] if comp_hits else sorted(candidates)[0]
    log(f"Resolved {filename} -> {chosen}")
    return chosen


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    c = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def to_rank_logit_1d(x: np.ndarray) -> np.ndarray:
    n = len(x)
    u = (rankdata(x, method="average") - 0.5) / n
    u = np.clip(u, 1e-7, 1.0 - 1e-7)
    return np.log(u / (1.0 - u))


def standardize_logits(ba: np.ndarray, bb: np.ndarray, bt: np.ndarray):
    if ba.shape[1] == 0:
        return (
            np.empty((len(ba), 0), dtype=np.float32),
            np.empty((len(bb), 0), dtype=np.float32),
            np.empty((len(bt), 0), dtype=np.float32),
        )
    la = safe_logit(ba)
    mu = la.mean(axis=0, keepdims=True)
    sd = la.std(axis=0, keepdims=True) + 1e-7
    za = ((la - mu) / sd).astype(np.float32)
    zb = ((safe_logit(bb) - mu) / sd).astype(np.float32) if len(bb) > 0 else np.empty((0, ba.shape[1]), dtype=np.float32)
    zt = ((safe_logit(bt) - mu) / sd).astype(np.float32)
    return za, zb, zt


def build_gam_hinge_splines(
    Ra: np.ndarray,
    Rb: np.ndarray,
    Rt: np.ndarray,
    knots_q: tuple = (0.10, 0.30, 0.50, 0.70, 0.90),
):
    """
    Fits strictly leak-free outer-fold (`Ra`) standardized piecewise-linear GAM hinge splines
    on all continuous ratio columns so `spec3w_glm` and `spec3w_gated_res_mlp` capture smooth
    non-linear continuous ratio thresholds without tree discretization artifacts!
    """
    mu = Ra.mean(axis=0, keepdims=True)
    sd = Ra.std(axis=0, keepdims=True) + 1e-6
    Za = np.clip((Ra - mu) / sd, -8.0, 8.0)
    Zt = np.clip((Rt - mu) / sd, -8.0, 8.0)
    Zb = np.clip((Rb - mu) / sd, -8.0, 8.0) if len(Rb) > 0 else np.empty((0, Ra.shape[1]), dtype=np.float32)

    cols_a = [Za.astype(np.float32)]
    cols_t = [Zt.astype(np.float32)]
    cols_b = [Zb.astype(np.float32)] if len(Rb) > 0 else []

    for j in range(Za.shape[1]):
        qs = np.quantile(Za[:, j], knots_q)
        for kv in qs:
            ha = np.maximum(0.0, Za[:, j] - kv)
            hm = float(ha.mean())
            hs = float(ha.std()) + 1e-6
            cols_a.append(((ha - hm) / hs).astype(np.float32)[:, None])
            cols_t.append(((np.maximum(0.0, Zt[:, j] - kv) - hm) / hs).astype(np.float32)[:, None])
            if len(Rb) > 0:
                cols_b.append(((np.maximum(0.0, Zb[:, j] - kv) - hm) / hs).astype(np.float32)[:, None])

    Sa = np.hstack(cols_a).astype(np.float32)
    St = np.hstack(cols_t).astype(np.float32)
    Sb = np.hstack(cols_b).astype(np.float32) if len(Rb) > 0 else np.empty((0, Sa.shape[1]), dtype=np.float32)
    return Sa, Sb, St


def save_bagged_member_outputs(
    name: str,
    seed_oofs: list,
    seed_favgs: list,
    seed_refits: list,
    y: np.ndarray,
    folds: list,
    best_iters: list,
    refit_iter: int,
    elapsed_sec: float,
    smoke: bool = False,
):
    ntr = len(y)
    nte = len(seed_favgs[0])
    n_seeds = len(seed_oofs)

    oof_prob = np.zeros(ntr, dtype=np.float64)
    nat_pool_list = []

    for _, b in folds:
        nb = len(b)
        rl_b = np.mean([to_rank_logit_1d(o[b]) for o in seed_oofs], axis=0)
        nat_b = np.sort(np.mean([expit(np.clip(o[b].astype(np.float64), -30.0, 30.0)) for o in seed_oofs], axis=0))
        nat_pool_list.append(nat_b)
        oof_prob[b] = np.interp(
            (rankdata(rl_b, method="average") - 0.5) / nb,
            (np.arange(nb, dtype=np.float64) + 0.5) / nb,
            nat_b,
        )

    rl_favg = np.mean([to_rank_logit_1d(fa) for fa in seed_favgs], axis=0)
    rl_refit = np.mean([to_rank_logit_1d(rf) for rf in seed_refits], axis=0)
    r_test = 0.5 * ((rankdata(rl_favg, method="average") - 0.5) / nte) + 0.5 * (
        (rankdata(rl_refit, method="average") - 0.5) / nte
    )

    nat_global = np.sort(np.concatenate(nat_pool_list))
    test_prob = np.interp(
        (rankdata(r_test, method="average") - 0.5) / nte,
        (np.arange(len(nat_global), dtype=np.float64) + 0.5) / len(nat_global),
        nat_global,
    ).astype(np.float64)

    if not smoke:
        assert oof_prob.shape == (NTR_EXPECTED,), f"{name} OOF shape mismatch: {oof_prob.shape}"
        assert test_prob.shape == (NTE_EXPECTED,), f"{name} Test shape mismatch: {test_prob.shape}"
    assert oof_prob.dtype == np.float64 and test_prob.dtype == np.float64
    assert np.isfinite(oof_prob).all() and np.isfinite(test_prob).all()

    pooled_auc = float(roc_auc_score(y, oof_prob))
    fold_aucs = [float(roc_auc_score(y[b], oof_prob[b])) for _, b in folds]
    mean_fold_auc = float(np.mean(fold_aucs))
    ks_val = float(ks_2samp(oof_prob, test_prob).statistic)
    sp_refit = float(pd.Series(rl_favg).corr(pd.Series(rl_refit), method="spearman"))

    oof_path = os.path.join(OUT_DIR, f"{name}_oof.npy")
    test_path = os.path.join(OUT_DIR, f"{name}_test.npy")
    np.save(oof_path, oof_prob)
    np.save(test_path, test_prob)

    oof_sha = sha256_file(oof_path)
    test_sha = sha256_file(test_path)

    manifest = {
        "model_name": name,
        "n_seeds": n_seeds,
        "pooled_auc": round(pooled_auc, 7),
        "mean_fold_auc": round(mean_fold_auc, 7),
        "fold_aucs": [round(x, 7) for x in fold_aucs],
        "best_iterations": best_iters,
        "refit_iteration": refit_iter,
        "foldavg_vs_refit_spearman": round(sp_refit, 6),
        "ks_oof_vs_test": round(ks_val, 6),
        "runtime_sec": round(elapsed_sec, 2),
        "oof_file": f"{name}_oof.npy",
        "test_file": f"{name}_test.npy",
        "sha256": oof_sha,
        "sha256_test": test_sha,
        "oof_shape": list(oof_prob.shape),
        "test_shape": list(test_prob.shape),
    }
    with open(os.path.join(OUT_DIR, f"manifest_{name}.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    METRICS_REGISTRY["models"][name] = manifest
    METRICS_REGISTRY["total_runtime_sec"] = round(time.time() - T0, 2)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(METRICS_REGISTRY, f, indent=2)

    log(
        f"SAVED {name} (seeds={n_seeds}) | Pooled OOF AUC: {pooled_auc:.6f} | Mean Fold: {mean_fold_auc:.6f} | "
        f"KS: {ks_val:.5f} | Refit Spearman: {sp_refit:.5f} | Time: {elapsed_sec:.1f}s"
    )


def load_gpt2_tokenizer():
    try:
        from tokenizers import Tokenizer
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tokenizers"])
        from tokenizers import Tokenizer

    for attempt in range(3):
        try:
            return Tokenizer.from_pretrained("gpt2")
        except Exception as e:
            log(f"Tokenizer load attempt {attempt + 1} failed: {e}")
            time.sleep(2)
    raise RuntimeError("Could not load GPT-2 tokenizer")


def build_3way_static_cache(
    full: pd.DataFrame,
    train_path: str,
    test_path: str,
    ntr: int,
    nte: int,
    cache_dir: str,
    smoke: bool = False,
):
    n_tot = len(full)
    gpt2 = load_gpt2_tokenizer()

    read_kw = dict(usecols=FLOATS, dtype=str, keep_default_na=False)
    if smoke:
        str_tr = pd.read_csv(train_path, nrows=ntr, **read_kw)
        str_te = pd.read_csv(test_path, nrows=nte, **read_kw)
    else:
        str_tr = pd.read_csv(train_path, **read_kw)
        str_te = pd.read_csv(test_path, **read_kw)
    STR_FLOATS = pd.concat([str_tr, str_te], ignore_index=True)
    del str_tr, str_te

    kmat_std = np.empty((n_tot, 92), dtype=np.int32)
    ncat_std = np.zeros(92, dtype=np.int32)
    kmat_fmt = np.empty((n_tot, 15), dtype=np.int32)
    ncat_fmt = np.zeros(15, dtype=np.int32)

    rawv = np.empty((n_tot, 30), dtype=np.float32)
    kcnt_v24 = np.empty((n_tot, 24), dtype=np.float32)
    disc_pool = {}
    float_pool = {}
    bpe_trigram_pool = {}

    def set_std(pos: int, codes: np.ndarray, nc: int):
        kmat_std[:, pos] = codes
        ncat_std[pos] = nc
        if pos < 24:
            kcnt_v24[:, pos] = np.bincount(codes, minlength=nc)[codes].astype(np.float32)

    def set_fmt(pos: int, codes: np.ndarray, nc: int):
        kmat_fmt[:, pos] = codes
        ncat_fmt[pos] = nc

    for idx_num, c in enumerate(NUMS):
        arr = full[c].values
        rawv[:, idx_num] = arr.astype(np.float32)
        feat_pos = FEATS.index(c)
        codes, uniques = pd.factorize(pd.Series(arr), sort=False)
        codes32 = codes.astype(np.int32, copy=False)
        set_std(feat_pos, codes32, int(len(uniques)))

        if c in INTS or c == "merchant_risk_score":
            disc_pool[c] = codes32.copy()

        if c in FLOATS:
            xf = arr.astype(np.float64)
            float_pool[c] = arr.astype(np.float32)
            f_idx = FLOATS.index(c)
            cents = (np.round(xf * 100.0) % 100).astype(np.int64)
            int_v = np.floor(xf).astype(np.int64)
            ten_v = np.floor(xf / 10.0).astype(np.int64)
            dec_v = np.floor(xf * 10.0 + 1e-6).astype(np.int64)
            s_ser = pd.Series(np.abs(int_v)).astype(str)
            ilen = s_ser.str.len().to_numpy(dtype=np.int64)
            l1 = ilen * 10 + s_ser.str[0].astype(int).to_numpy(dtype=np.int64)
            l2 = ilen * 100 + s_ser.str[:2].astype(int).to_numpy(dtype=np.int64)

            rawv[:, 24 + f_idx] = cents.astype(np.float32)
            for arr_d, col_off in [
                (cents, 24 + 4 * f_idx + 0),
                (int_v, 24 + 4 * f_idx + 1),
                (ten_v, 24 + 4 * f_idx + 2),
                (dec_v, 24 + 4 * f_idx + 3),
                (l1, 48 + 2 * f_idx + 0),
                (l2, 48 + 2 * f_idx + 1),
            ]:
                dc, du = pd.factorize(pd.Series(arr_d), sort=False)
                set_std(col_off, dc.astype(np.int32, copy=False), int(len(du)))

    flags_mat = full[FLAGS].values.astype(np.int8)
    flag_pattern = np.zeros(n_tot, dtype=np.int32)
    for m, c in enumerate(FLAGS):
        arr_f = flags_mat[:, m]
        rawv[:, 13 + m] = arr_f.astype(np.float32)
        flag_pattern |= arr_f.astype(np.int32) << m
        feat_pos = FEATS.index(c)
        fc, fu = pd.factorize(pd.Series(arr_f), sort=False)
        fc32 = fc.astype(np.int32, copy=False)
        set_std(feat_pos, fc32, int(len(fu)))
        disc_pool[c] = fc32.copy()

    cvv_arr = full["cvv_retry_count"].values
    disp_arr = full["prior_disputes"].values
    is_clean = (cvv_arr == 0) & (disp_arr == 0) & (flag_pattern == 0)
    disc_pool["cvv_bin"] = np.clip(cvv_arr, 0, 3).astype(np.int32)
    disc_pool["disp_bin"] = np.clip(disp_arr, 0, 2).astype(np.int32)
    disc_pool["txn_bin"] = np.clip(full["txn_count_last_24h"].values, 0, 8).astype(np.int32)
    disc_pool["is_clean"] = is_clean.astype(np.int32)

    fpc, fpu = pd.factorize(pd.Series(flag_pattern), sort=False)
    fpc32 = fpc.astype(np.int32, copy=False)
    set_fmt(0, fpc32, int(len(fpu)))
    disc_pool["flag_pattern"] = fpc32.copy()

    onehot_list = []
    for m, c in enumerate(CATS):
        s_cat = full[c].astype(str)
        sort_codes, sort_uniques = pd.factorize(s_cat, sort=True)
        rawv[:, 19 + m] = sort_codes.astype(np.float32)
        feat_pos = FEATS.index(c)
        cc, cu = pd.factorize(s_cat, sort=False)
        cc32 = cc.astype(np.int32, copy=False)
        set_std(feat_pos, cc32, int(len(cu)))
        disc_pool[c] = cc32.copy()

        oh = np.zeros((n_tot, len(sort_uniques)), dtype=np.float32)
        oh[np.arange(n_tot), sort_codes] = 1.0
        onehot_list.append(oh)

    ONEHOT = np.hstack(onehot_list).astype(np.float32)
    BASE_GLM = np.hstack([flags_mat.astype(np.float32), ONEHOT]).astype(np.float32)

    # Exact Continuous Ratios (for GAM Hinge Splines, Trees, and MoE Router!)
    log_kc24 = np.log1p(kcnt_v24)
    amt_f = np.maximum(full["amount_usd"].values.astype(np.float64), 0.0)
    bal_f = np.maximum(full["account_balance_usd"].values.astype(np.float64), 0.0)
    hrs_f = np.maximum(full["hours_since_last_txn"].values.astype(np.float64), 0.0)
    vel_f = full["velocity_score"].values.astype(np.float64)
    mrs_f = full["merchant_risk_score"].values.astype(np.float64)
    txn_f = full["txn_count_last_24h"].values.astype(np.float64)
    dst_f = np.maximum(full["distance_from_home_km"].values.astype(np.float64), 0.0)

    r_amt_div_bal = np.log1p(amt_f / (bal_f + 10.0)).astype(np.float32)
    r_log_amt_bal = (np.log1p(amt_f) - np.log1p(bal_f)).astype(np.float32)
    r_amt_per_hr = np.log1p(amt_f / (hrs_f + 0.5)).astype(np.float32)
    r_vel_div_risk = (vel_f / (mrs_f + 5.0)).astype(np.float32)
    r_txn_per_hr = (txn_f / (hrs_f + 1.0)).astype(np.float32)
    r_vel_x_risk = ((vel_f * mrs_f) / 100.0).astype(np.float32)
    r_dst_per_hr = np.log1p(dst_f / (hrs_f + 0.5)).astype(np.float32)
    r_cvv_disp = (cvv_arr + disp_arr).astype(np.float32)

    CONT_RATIOS = np.column_stack([
        r_amt_div_bal,
        r_log_amt_bal,
        r_amt_per_hr,
        r_vel_div_risk,
        r_txn_per_hr,
        r_vel_x_risk,
        r_dst_per_hr,
        r_cvv_disp,
    ]).astype(np.float32)

    float_pool["r_amt_bal"] = r_amt_div_bal
    float_pool["r_amt_hr"] = r_amt_per_hr
    float_pool["r_vel_risk"] = r_vel_div_risk
    float_pool["r_txn_hr"] = r_txn_per_hr

    foreign_x_ip = (
        flags_mat[:, FLAGS.index("is_foreign_transaction")].astype(np.float32)
        * flags_mat[:, FLAGS.index("ip_country_mismatch")].astype(np.float32)
    )
    ROW_INNOV = np.column_stack([
        log_kc24.sum(axis=1, dtype=np.float32),
        log_kc24.min(axis=1),
        log_kc24.std(axis=1, dtype=np.float32),
        (kcnt_v24 <= 2).sum(axis=1).astype(np.float32),
        (kcnt_v24 <= 5).sum(axis=1).astype(np.float32),
        (kcnt_v24 <= 20).sum(axis=1).astype(np.float32),
        r_log_amt_bal,
        foreign_x_ip,
        flags_mat.astype(np.float32).sum(axis=1),
    ]).astype(np.float32)
    del log_kc24, kcnt_v24

    for fmt_pos, (dc1, dc2) in [(13, ("channel", "device_type")), (14, ("auth_method", "cvv_retry_count"))]:
        u1, u2 = disc_pool[dc1], disc_pool[dc2]
        kc, ku = pd.factorize(pd.Series(u1.astype(np.int64) * (int(u2.max()) + 1) + u2), sort=False)
        set_fmt(fmt_pos, kc.astype(np.int32, copy=False), int(len(ku)))

    u_meta = {}
    for f_idx, c in enumerate(FLOATS):
        u_idx, uniques = pd.factorize(STR_FLOATS[c], sort=False)
        u_idx = u_idx.astype(np.int32, copy=False)
        u_list = uniques.tolist()
        tok_lists = [gpt2.encode(" " + v).tokens for v in u_list]

        t1_u = [t[0] for t in tok_lists]
        t2_u = [t[1] if len(t) > 1 else "" for t in tok_lists]
        tl_u = [t[-1] for t in tok_lists]
        tn_u = [len(t) for t in tok_lists]
        slen_u = [len(v.encode("utf-8")) for v in u_list]
        tri_u = [f"{t[0]}|{t[1] if len(t) > 1 else ''}|{t[-1]}" for t in tok_lists]

        dec_u, dec1_u, lit_u, tzfmt_u = [], [], [], []
        for v, t in zip(u_list, tok_lists):
            ip_part, dec_part = v.split(".", 1) if "." in v else (v, "")
            dec_u.append(dec_part)
            dec1_u.append(dec_part[0] if len(dec_part) > 0 else "")
            lit_u.append(t[t.index(".") - 1] if "." in t else t[-1])
            ends0 = 1 if (len(dec_part) > 0 and dec_part.endswith("0")) else 0
            ends00 = 1 if dec_part == "00" else 0
            tzfmt_u.append(f"{len(dec_part)}_{ends0}_{ends00}_{len(ip_part)}")

        def map_u(vals_u):
            uc, ucats = pd.factorize(pd.Series(vals_u), sort=False)
            return uc.astype(np.int32)[u_idx], int(len(ucats))

        t1_c, _ = map_u(t1_u)
        t2_c, _ = map_u(t2_u)
        tl_c, _ = map_u(tl_u)
        tn_c, tn_n = map_u(tn_u)
        set_std(60 + 4 * f_idx + 0, t1_c, int(t1_c.max()) + 1)
        set_std(60 + 4 * f_idx + 1, t2_c, int(t2_c.max()) + 1)
        set_std(60 + 4 * f_idx + 2, tl_c, int(tl_c.max()) + 1)
        set_std(60 + 4 * f_idx + 3, tn_c, tn_n)

        if c in ("amount_usd", "account_balance_usd", "hours_since_last_txn", "distance_from_home_km"):
            tri_c, _ = map_u(tri_u)
            bpe_trigram_pool[c] = (tri_c, t1_c, t2_c, tl_c)

        sl_c, sl_n = map_u(slen_u)
        set_fmt(1 + f_idx, sl_c, sl_n)
        tz_c, tz_n = map_u(tzfmt_u)
        set_fmt(7 + f_idx, tz_c, tz_n)

        u_meta[c] = {
            "u_idx": u_idx,
            "dec_u": np.array(dec_u, dtype=object),
            "dec1_u": np.array(dec1_u, dtype=object),
            "lit_u": np.array(lit_u, dtype=object),
        }
    del STR_FLOATS

    GROUPS = []
    for mem_cols, u_field in [(POOL2, "dec_u"), (POOL2, "dec1_u"), (POOL1, "dec_u"), (POOL1, "lit_u")]:
        v_cat = pd.concat([pd.Series(u_meta[c][u_field][u_meta[c]["u_idx"]]) for c in mem_cols], ignore_index=True)
        g_codes = pd.factorize(v_cat, sort=False)[0].astype(np.int32).reshape(len(mem_cols), n_tot).T.copy()
        GROUPS.append(g_codes)

    MARKOV = []
    for c in POOL2:
        lit_arr = u_meta[c]["lit_u"][u_meta[c]["u_idx"]]
        dec_arr = u_meta[c]["dec_u"][u_meta[c]["u_idx"]]
        m_codes = pd.factorize(pd.Series(lit_arr) + "|" + pd.Series(dec_arr), sort=False)[0].astype(np.int32)
        MARKOV.append(m_codes)
    del u_meta

    q_global = {
        f"q:{c}": pd.qcut(float_pool[c], 10, labels=False, duplicates="drop").astype(np.int32)
        for c in FLOATS
    }
    for j_idx, (_, (c1, c2)) in enumerate(MEGAYAK_JOINTS):
        u1 = q_global[c1] if c1.startswith("q:") else disc_pool[c1]
        u2 = q_global[c2] if c2.startswith("q:") else disc_pool[c2]
        u1_f = pd.factorize(pd.Series(u1), sort=False)[0]
        u2_f = pd.factorize(pd.Series(u2), sort=False)[0]
        raw_j = u1_f.astype(np.int64) * (int(u2_f.max()) + 1) + u2_f
        jc, ju = pd.factorize(pd.Series(raw_j), sort=False)
        set_std(84 + j_idx, jc.astype(np.int32, copy=False), int(len(ju)))
    del q_global

    KCNT_STD = np.empty((n_tot, 92), dtype=np.float32)
    LOGC_STD = np.empty((n_tot, 92), dtype=np.float32)
    for j in range(92):
        cnt = np.bincount(kmat_std[:, j], minlength=int(ncat_std[j]))[kmat_std[:, j]].astype(np.float32)
        KCNT_STD[:, j] = cnt
        lc = np.log1p(cnt)
        LOGC_STD[:, j] = ((lc - float(lc.mean())) / (float(lc.std()) + 1e-6)).astype(np.float32)

    KCNT_FMT = np.empty((n_tot, 15), dtype=np.float32)
    for j in range(15):
        KCNT_FMT[:, j] = np.bincount(kmat_fmt[:, j], minlength=int(ncat_fmt[j]))[kmat_fmt[:, j]].astype(np.float32)

    skew_log = np.column_stack([np.log1p(np.maximum(full[c].values.astype(np.float32), 0.0)) for c in SKEW_NUMS])
    MLP_CONT_STATIC = np.hstack([
        LOGC_STD,
        ROW_INNOV,
        full[NUMS].values.astype(np.float32),
        skew_log.astype(np.float32),
        BASE_GLM,
    ]).astype(np.float32)

    GATE_RAW = np.column_stack([
        is_clean.astype(np.float32),
        flags_mat.astype(np.float32).sum(axis=1),
        (cvv_arr > 0).astype(np.float32),
        (disp_arr > 0).astype(np.float32),
        CONT_RATIOS,
    ]).astype(np.float32)

    np.save(os.path.join(cache_dir, "KMAT_STD.npy"), kmat_std)
    np.save(os.path.join(cache_dir, "NCAT_STD.npy"), ncat_std)
    np.save(os.path.join(cache_dir, "KCNT_STD.npy"), KCNT_STD)
    np.save(os.path.join(cache_dir, "LOGC_STD.npy"), LOGC_STD)
    np.save(os.path.join(cache_dir, "KMAT_FMT.npy"), kmat_fmt)
    np.save(os.path.join(cache_dir, "NCAT_FMT.npy"), ncat_fmt)
    np.save(os.path.join(cache_dir, "KCNT_FMT.npy"), KCNT_FMT)
    np.save(os.path.join(cache_dir, "RAWV.npy"), rawv)
    np.save(os.path.join(cache_dir, "ONEHOT.npy"), ONEHOT)
    np.save(os.path.join(cache_dir, "BASE_GLM.npy"), BASE_GLM)
    np.save(os.path.join(cache_dir, "ROW_INNOV.npy"), ROW_INNOV)
    np.save(os.path.join(cache_dir, "CONT_RATIOS.npy"), CONT_RATIOS)
    np.save(os.path.join(cache_dir, "MLP_CONT_STATIC.npy"), MLP_CONT_STATIC)
    np.save(os.path.join(cache_dir, "GATE_RAW.npy"), GATE_RAW)
    for g_i, g_arr in enumerate(GROUPS):
        np.save(os.path.join(cache_dir, f"GROUP_{g_i}.npy"), g_arr)
    for m_i, m_arr in enumerate(MARKOV):
        np.save(os.path.join(cache_dir, f"MARKOV_{m_i}.npy"), m_arr)

    log(f"Built 3-Way GAM Static Cache: KMAT_STD={kmat_std.shape}, CONT_RATIOS={CONT_RATIOS.shape}")
    return disc_pool, float_pool, bpe_trigram_pool


def discover_outer_fold_2way_and_3way_gtest(
    a: np.ndarray,
    y: np.ndarray,
    disc_pool: dict,
    float_pool: dict,
    bpe_trigram_pool: dict,
    smoke: bool = False,
):
    """
    Strictly outer-fold (`a`, `y[a]`) Deviance G-test screening:
      1) Standard `JMAT` 2-way pairs (`G - 1.5*df > 45.0`, `max_pairs=6`)
      2) Higher-Order 3-Way Categorical/Flag/Quantized Cubes, GPT-2 BPE Trigrams, and Ratio Keys
         screened strictly by `G - 2.0 * df > 30.0` (PLUS irreducible `min_subpair_excess > 15.0`
         on 3-way cubes so zero 2-way piggybackers or noisy keys enter!).
    """
    ya = y[a].astype(np.float64)
    n_a = len(ya)
    n_tot = next(iter(disc_pool.values())).shape[0]
    prior_a = float(ya.mean())
    l0 = float(safe_logit(np.array([prior_a]))[0])

    # --- Part A: Standard 2-way `JMAT` (`max_pairs=6`) ---
    cand_2w = {k: v for k, v in disc_pool.items() if k not in ("cvv_bin", "disp_bin", "txn_bin", "is_clean")}
    for fc in FLOATS:
        fvals = float_pool[fc]
        edges = np.unique(np.quantile(fvals[a], np.linspace(0.0, 1.0, 11)))
        bins = np.zeros(n_tot, dtype=np.int32) if len(edges) <= 2 else np.clip(np.searchsorted(edges[1:-1], fvals, side="right"), 0, len(edges) - 2).astype(np.int32)
        cand_2w[f"q:{fc}"] = bins

    m_lgt2, m_dof2, m_nc2 = {}, {}, {}
    cnames2 = sorted(cand_2w.keys())
    for cn in cnames2:
        ua = cand_2w[cn][a]
        nc = int(ua.max()) + 1
        m_nc2[cn] = nc
        n = np.bincount(ua, minlength=nc)
        s = np.bincount(ua, weights=ya, minlength=nc)
        m_lgt2[cn] = safe_logit(np.where(n > 0, s / np.maximum(n, 1), prior_a))[ua]
        m_dof2[cn] = int((n > 0).sum()) - 1

    flag_set = set(FLAGS)
    scored_2w = []
    req_2w = 0.0 if smoke else 45.0
    for i in range(len(cnames2)):
        c1 = cnames2[i]
        for j in range(i + 1, len(cnames2)):
            c2 = cnames2[j]
            if frozenset((c1, c2)) in EXCLUDED_PAIRS:
                continue
            if {c1, c2} == {"merchant_risk_score", "q:merchant_risk_score"}:
                continue
            if (c1 == "flag_pattern" and c2 in flag_set) or (c2 == "flag_pattern" and c1 in flag_set):
                continue
            nc1, nc2 = m_nc2[c1], m_nc2[c2]
            if nc1 * nc2 > 12000:
                continue
            j_a = cand_2w[c1][a].astype(np.int32) * nc2 + cand_2w[c2][a].astype(np.int32)
            n = np.bincount(j_a, minlength=nc1 * nc2)
            act = n > 0
            df_s = int(act.sum()) - 1 - m_dof2[c1] - m_dof2[c2]
            if df_s <= 0:
                continue
            s = np.bincount(j_a, weights=ya, minlength=nc1 * nc2)[act]
            na = n[act]
            r = np.bincount(j_a, weights=expit(m_lgt2[c1] + m_lgt2[c2] - l0), minlength=nc1 * nc2)[act] / na
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(s > 0, s * np.log(s / np.maximum(na * r, 1e-12)), 0.0) + np.where(
                    na > s, (na - s) * np.log((na - s) / np.maximum(na * (1.0 - r), 1e-12)), 0.0
                )
            ex = float(2.0 * g.sum()) - 1.5 * df_s
            if ex > req_2w:
                scored_2w.append((ex, c1, c2))
    scored_2w.sort(key=lambda t: t[0], reverse=True)
    j_codes, j_ncats, j_kcnts = [], [], []
    for _, c1, c2 in scored_2w[:6]:
        u1, u2 = cand_2w[c1], cand_2w[c2]
        kf, uf = pd.factorize(pd.Series(u1.astype(np.int64) * (int(u2.max()) + 1) + u2), sort=False)
        kf32 = kf.astype(np.int32, copy=False)
        ncf = int(len(uf))
        j_codes.append(kf32)
        j_ncats.append(ncf)
        j_kcnts.append(np.bincount(kf32, minlength=ncf)[kf32].astype(np.float32))
    JMAT = np.column_stack(j_codes) if j_codes else np.zeros((n_tot, 0), dtype=np.int32)
    JNCAT = np.array(j_ncats, dtype=np.int32)
    JKCNT = np.column_stack(j_kcnts).astype(np.float32) if j_kcnts else np.zeros((n_tot, 0), dtype=np.float32)

    # --- Part B: Strict Deviance G-test (`G - 2.0 * df > 30`) for 3-Way Cubes, BPE Trigrams & Quantized Ratios ---
    pool3 = {}
    for k in CATS + FLAGS + ["cvv_bin", "disp_bin", "txn_bin", "is_clean", "flag_pattern"]:
        pool3[k] = disc_pool[k]
    for fc in FLOATS:
        fv = float_pool[fc]
        edges = np.unique(np.quantile(fv[a], np.linspace(0.0, 1.0, 9)))
        pool3[f"q8:{fc}"] = np.zeros(n_tot, dtype=np.int32) if len(edges) <= 2 else np.clip(np.searchsorted(edges[1:-1], fv, side="right"), 0, len(edges) - 2).astype(np.int32)
    for rc in ("r_amt_bal", "r_amt_hr", "r_vel_risk", "r_txn_hr"):
        fv = float_pool[rc]
        edges = np.unique(np.quantile(fv[a], np.linspace(0.0, 1.0, 17)))
        pool3[f"q16:{rc}"] = np.zeros(n_tot, dtype=np.int32) if len(edges) <= 2 else np.clip(np.searchsorted(edges[1:-1], fv, side="right"), 0, len(edges) - 2).astype(np.int32)

    m_l3, m_df3, m_nc3 = {}, {}, {}
    for k, u in pool3.items():
        ua = u[a]
        nc = int(ua.max()) + 1
        m_nc3[k] = nc
        n = np.bincount(ua, minlength=nc)
        s = np.bincount(ua, weights=ya, minlength=nc)
        m_l3[k] = safe_logit(np.where(n > 0, s / np.maximum(n, 1), prior_a))
        m_df3[k] = int((n > 0).sum()) - 1

    req_ex30 = -50.0 if smoke else 30.0
    req_irred = -50.0 if smoke else 15.0
    admitted_3w = []  # (score, name, full_codes_int32, ncat_int)

    def add_candidate_codes(score_val: float, name: str, raw_codes: np.ndarray):
        kf, uf = pd.factorize(pd.Series(raw_codes), sort=False)
        admitted_3w.append((score_val, name, kf.astype(np.int32, copy=False), int(len(uf))))

    # 1) Screen GPT-2 BPE Trigrams (`t1|t2|tl`) against 1-way `t1 + t2 + tl - 2*l0` via `G - 2.0*df > 30`
    for fc, (tri_c, t1_c, t2_c, tl_c) in bpe_trigram_pool.items():
        add_bpe = np.full(n_a, -2.0 * l0, dtype=np.float64)
        df_sub = 0
        for tc_arr in (t1_c, t2_c, tl_c):
            ua = tc_arr[a]
            nc = int(ua.max()) + 1
            n = np.bincount(ua, minlength=nc)
            s = np.bincount(ua, weights=ya, minlength=nc)
            add_bpe += safe_logit(np.where(n > 0, s / np.maximum(n, 1), prior_a))[ua]
            df_sub += int((n > 0).sum()) - 1
        u_c, inv = np.unique(tri_c[a], return_inverse=True)
        na = np.bincount(inv).astype(np.float64)
        sa = np.bincount(inv, weights=ya)
        ra = np.bincount(inv, weights=expit(add_bpe)) / na
        df_s = max(1, len(u_c) - 1 - df_sub)
        m1, m2 = sa > 0, na > sa
        G = float(2.0 * (np.where(m1, sa * np.log(sa / np.maximum(na * ra, 1e-12)), 0.0) + np.where(m2, (na - sa) * np.log((na - sa) / np.maximum(na * (1.0 - ra), 1e-12)), 0.0)).sum())
        ex = G - 2.0 * df_s
        if ex > req_ex30:
            add_candidate_codes(ex, f"bpe_trigram_{fc}", tri_c)

    # 2) Screen Quantized Continuous Ratios & Explicit Prompt Candidates (`G - 2.0*df > 30`)
    explicit_pairs_and_ratios = [
        ("cat_x_flag_pattern", ("merchant_category", "flag_pattern")),
        ("clean_x_channel", ("is_clean", "channel")),
        ("q16_vel_risk_x_cat", ("q16:r_vel_risk", "merchant_category")),
        ("q16_txn_hr_x_qvel", ("q16:r_txn_hr", "q8:velocity_score")),
        ("q16_amt_bal_x_cat", ("q16:r_amt_bal", "merchant_category")),
        ("q16_amt_hr_x_qrisk", ("q16:r_amt_hr", "q8:merchant_risk_score")),
    ]
    for nm, (c1, c2) in explicit_pairs_and_ratios:
        nc1, nc2 = m_nc3[c1], m_nc3[c2]
        ja = pool3[c1][a].astype(np.int64) * nc2 + pool3[c2][a]
        u_c, inv = np.unique(ja, return_inverse=True)
        na = np.bincount(inv).astype(np.float64)
        sa = np.bincount(inv, weights=ya)
        add = m_l3[c1][pool3[c1][a]] + m_l3[c2][pool3[c2][a]] - l0
        ra = np.bincount(inv, weights=expit(add)) / na
        df_s = len(u_c) - 1 - m_df3[c1] - m_df3[c2]
        if df_s <= 0:
            continue
        m1, m2 = sa > 0, na > sa
        G = float(2.0 * (np.where(m1, sa * np.log(sa / np.maximum(na * ra, 1e-12)), 0.0) + np.where(m2, (na - sa) * np.log((na - sa) / np.maximum(na * (1.0 - ra), 1e-12)), 0.0)).sum())
        ex = G - 2.0 * df_s
        if ex > req_ex30:
            raw_full = pool3[c1].astype(np.int64) * nc2 + pool3[c2]
            add_candidate_codes(ex, nm, raw_full)

    # 3) Exhaustive 3-Way Cube Scan (including `auth_x_channel_x_device`, `foreign_x_ip_x_vpn`, `cat_x_auth_x_cvv`,
    #    `txn_bin x q8:hours_since_last_txn x q8:velocity_score`, `merchant_category x q8:amount_usd x q8:merchant_risk_score`)
    cube_keys = [
        "merchant_category",
        "auth_method",
        "channel",
        "device_type",
        "is_foreign_transaction",
        "ip_country_mismatch",
        "used_vpn",
        "is_new_merchant",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
        "cvv_bin",
        "disp_bin",
        "txn_bin",
        "q8:amount_usd",
        "q8:account_balance_usd",
        "q8:hours_since_last_txn",
        "q8:velocity_score",
        "q8:merchant_risk_score",
    ]
    pair_l_cache, pair_df_cache = {}, {}
    for i in range(len(cube_keys)):
        for j in range(i + 1, len(cube_keys)):
            c1, c2 = cube_keys[i], cube_keys[j]
            nc1, nc2 = m_nc3[c1], m_nc3[c2]
            ja = pool3[c1][a].astype(np.int32) * nc2 + pool3[c2][a].astype(np.int32)
            n = np.bincount(ja, minlength=nc1 * nc2)
            s = np.bincount(ja, weights=ya, minlength=nc1 * nc2)
            pair_l_cache[(c1, c2)] = safe_logit(np.where(n > 0, s / np.maximum(n, 1), prior_a))[ja]
            pair_df_cache[(c1, c2)] = int((n > 0).sum()) - 1

    cube_hits = []
    for i in range(len(cube_keys)):
        for j in range(i + 1, len(cube_keys)):
            for k in range(j + 1, len(cube_keys)):
                c1, c2, c3 = cube_keys[i], cube_keys[j], cube_keys[k]
                nc1, nc2, nc3 = m_nc3[c1], m_nc3[c2], m_nc3[c3]
                if nc1 * nc2 * nc3 > 4096:
                    continue
                ja = (pool3[c1][a].astype(np.int64) * nc2 + pool3[c2][a]) * nc3 + pool3[c3][a]
                u_c, inv = np.unique(ja, return_inverse=True)
                na = np.bincount(inv).astype(np.float64)
                sa = np.bincount(inv, weights=ya)
                n_act = len(u_c)
                df1 = n_act - 1 - m_df3[c1] - m_df3[c2] - m_df3[c3]
                if df1 <= 0:
                    continue
                add1 = m_l3[c1][pool3[c1][a]] + m_l3[c2][pool3[c2][a]] + m_l3[c3][pool3[c3][a]] - 2.0 * l0
                r1 = np.bincount(inv, weights=expit(add1)) / na
                m1, m2 = sa > 0, na > sa
                G1 = float(2.0 * (np.where(m1, sa * np.log(sa / np.maximum(na * r1, 1e-12)), 0.0) + np.where(m2, (na - sa) * np.log((na - sa) / np.maximum(na * (1.0 - r1), 1e-12)), 0.0)).sum())
                ex1 = G1 - 2.0 * df1
                if ex1 <= req_ex30:
                    continue

                min_irred = 1e9
                for (pa, pb), pc in [((c1, c2), c3), ((c1, c3), c2), ((c2, c3), c1)]:
                    pk = (pa, pb) if (pa, pb) in pair_l_cache else (pb, pa)
                    addp = pair_l_cache[pk] + m_l3[pc][pool3[pc][a]] - l0
                    rp = np.bincount(inv, weights=expit(addp)) / na
                    dfp = max(1, n_act - 1 - pair_df_cache[pk] - m_df3[pc])
                    Gp = float(2.0 * (np.where(m1, sa * np.log(sa / np.maximum(na * rp, 1e-12)), 0.0) + np.where(m2, (na - sa) * np.log((na - sa) / np.maximum(na * (1.0 - rp), 1e-12)), 0.0)).sum())
                    min_irred = min(min_irred, Gp - 2.0 * dfp)

                if min_irred > req_irred:
                    cube_hits.append((min_irred + 0.05 * ex1, f"cube3_{c1}_x_{c2}_x_{c3}", (c1, c2, c3)))

    cube_hits.sort(key=lambda t: t[0], reverse=True)
    for sc_v, nm, (c1, c2, c3) in cube_hits[:8]:
        nc2, nc3 = m_nc3[c2], m_nc3[c3]
        raw_full = (pool3[c1].astype(np.int64) * nc2 + pool3[c2]) * nc3 + pool3[c3]
        add_candidate_codes(sc_v, nm, raw_full)

    admitted_3w.sort(key=lambda t: t[0], reverse=True)
    chosen_3w = admitted_3w[:12]

    if not chosen_3w:
        WMAT = np.zeros((n_tot, 0), dtype=np.int32)
        WNCAT = np.zeros(0, dtype=np.int32)
        WKCNT = np.zeros((n_tot, 0), dtype=np.float32)
        wnames = []
    else:
        w_codes = [t[2] for t in chosen_3w]
        w_ncats = [t[3] for t in chosen_3w]
        w_kcnts = [np.bincount(c_arr, minlength=nc)[c_arr].astype(np.float32) for c_arr, nc in zip(w_codes, w_ncats)]
        wnames = [f"{t[1]}(sc={t[0]:.1f})" for t in chosen_3w]
        WMAT = np.column_stack(w_codes)
        WNCAT = np.array(w_ncats, dtype=np.int32)
        WKCNT = np.column_stack(w_kcnts).astype(np.float32)

    return JMAT, JNCAT, JKCNT, WMAT, WNCAT, WKCNT, wnames


def te_matrix_seeds(
    a: np.ndarray,
    b: np.ndarray,
    KMAT: np.ndarray,
    NCAT: np.ndarray,
    y: np.ndarray,
    ntr: int,
    smooth: float,
    seeds: tuple,
    inner: int = 5,
    n_cols_limit: int = None,
):
    m_cols = KMAT.shape[1] if n_cols_limit is None else n_cols_limit
    if m_cols == 0:
        nte = KMAT.shape[0] - ntr
        return (
            np.zeros((len(a), 0), dtype=np.float32),
            np.zeros((len(b), 0), dtype=np.float32),
            np.zeros((nte, 0), dtype=np.float32),
        )

    ya = y[a].astype(np.float64)
    n_a = len(ya)
    sum_ya = float(ya.sum())
    prior_out = sum_ya / n_a

    Ka = KMAT[a, :m_cols]
    Kb = KMAT[b, :m_cols] if len(b) > 0 else None
    Kt = KMAT[ntr:, :m_cols]

    Ea = np.empty((n_a, m_cols), dtype=np.float32)
    Eb = np.empty((len(b), m_cols), dtype=np.float32)
    Et = np.empty((Kt.shape[0], m_cols), dtype=np.float32)

    splits_per_seed = []
    for sd in seeds:
        held_list = []
        for _, o_idx in StratifiedKFold(inner, shuffle=True, random_state=int(sd)).split(np.zeros(n_a, dtype=np.int8), y[a]):
            yo = ya[o_idx]
            p_in = (sum_ya - float(yo.sum())) / (n_a - len(o_idx))
            held_list.append((o_idx, yo, p_in))
        splits_per_seed.append(held_list)
    inv_s = np.float32(1.0 / len(seeds))

    for j in range(m_cols):
        nc = int(NCAT[j])
        kj = Ka[:, j]
        s_full = np.bincount(kj, weights=ya, minlength=nc)
        n_full = np.bincount(kj, minlength=nc)

        acc = np.zeros(n_a, dtype=np.float32)
        for held_list in splits_per_seed:
            for o_idx, yo, p_in in held_list:
                ko = kj[o_idx]
                so = np.bincount(ko, weights=yo, minlength=nc)
                no = np.bincount(ko, minlength=nc)
                acc[o_idx] += inv_s * (((s_full[ko] - so[ko]) + p_in * smooth) / ((n_full[ko] - no[ko]) + smooth)).astype(np.float32)
        Ea[:, j] = acc

        r_out = ((s_full + prior_out * smooth) / (n_full + smooth)).astype(np.float32)
        if len(b) > 0:
            Eb[:, j] = r_out[Kb[:, j]]
        Et[:, j] = r_out[Kt[:, j]]

    return Ea, Eb, Et


def gen_fold_seeds(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    GROUPS: list,
    MARKOV: list,
    ntr: int,
    nte: int,
    seeds: tuple,
    inner: int = 5,
):
    ya = y[a].astype(np.float64)
    n_a = len(ya)
    sum_ya = float(ya.sum())
    m0, m1, m2 = 50.0, 2000.0, 200.0

    grp_ncat = [int(C.max()) + 1 for C in GROUPS]
    grp_ca = [C[a] for C in GROUPS]
    grp_s = [[np.bincount(grp_ca[g][:, j], weights=ya, minlength=grp_ncat[g]) for j in range(grp_ca[g].shape[1])] for g in range(4)]
    grp_n = [[np.bincount(grp_ca[g][:, j], minlength=grp_ncat[g]) for j in range(grp_ca[g].shape[1])] for g in range(4)]

    mkv_ncat = [int(M.max()) + 1 for M in MARKOV]
    mkv_ma = [M[a] for M in MARKOV]
    mkv_s = [np.bincount(mkv_ma[j], weights=ya, minlength=mkv_ncat[j]) for j in range(4)]
    mkv_n = [np.bincount(mkv_ma[j], minlength=mkv_ncat[j]) for j in range(4)]

    n_out = sum(C.shape[1] for C in GROUPS) + 4
    Ga = np.zeros((n_a, n_out), dtype=np.float32)
    inv_s = np.float32(1.0 / len(seeds))

    for sd in seeds:
        for _, o_idx in StratifiedKFold(inner, shuffle=True, random_state=int(sd)).split(np.zeros(n_a, dtype=np.int8), y[a]):
            yo = ya[o_idx]
            p_in = (sum_ya - float(yo.sum())) / (n_a - len(o_idx))
            cols_o, f0_o = [], []
            for g in range(4):
                nc = grp_ncat[g]
                s_in = [grp_s[g][j] - np.bincount(grp_ca[g][o_idx, j], weights=yo, minlength=nc) for j in range(grp_ca[g].shape[1])]
                n_in = [grp_n[g][j] - np.bincount(grp_ca[g][o_idx, j], minlength=nc) for j in range(grp_ca[g].shape[1])]
                pool_in = (sum(s_in) + p_in * m0) / (sum(n_in) + m0)
                for j in range(grp_ca[g].shape[1]):
                    h = ((s_in[j] + m1 * pool_in) / (n_in[j] + m1))[grp_ca[g][o_idx, j]]
                    cols_o.append(h)
                    if g == 0:
                        f0_o.append(h)
            for j in range(4):
                nc = mkv_ncat[j]
                mo = mkv_ma[j][o_idx]
                sm = mkv_s[j] - np.bincount(mo, weights=yo, minlength=nc)
                nm = mkv_n[j] - np.bincount(mo, minlength=nc)
                cols_o.append((sm[mo] + m2 * f0_o[j]) / (nm[mo] + m2))
            Ga[o_idx] += inv_s * np.column_stack(cols_o).astype(np.float32)

    prior = sum_ya / n_a
    bt_rows = np.concatenate([b, np.arange(ntr, ntr + nte, dtype=np.int64)])
    cols_bt, f0_bt = [], []
    for g in range(4):
        pool_a = (sum(grp_s[g]) + prior * m0) / (sum(grp_n[g]) + m0)
        for j in range(GROUPS[g].shape[1]):
            h = ((grp_s[g][j] + m1 * pool_a) / (grp_n[g][j] + m1))[GROUPS[g][bt_rows, j]]
            cols_bt.append(h)
            if g == 0:
                f0_bt.append(h)
    for j in range(4):
        m_bt = MARKOV[j][bt_rows]
        cols_bt.append((mkv_s[j][m_bt] + m2 * f0_bt[j]) / (mkv_n[j][m_bt] + m2))
    E_bt = np.column_stack(cols_bt).astype(np.float32)
    return Ga, E_bt[: len(b)], E_bt[len(b) :]


def build_and_save_3way_seed_bundles(
    s_enc: int,
    splits: list,
    cache_dir: str,
    seed_dir: str,
    y: np.ndarray,
    ntr: int,
    nte: int,
):
    """
    Computes coupled 1-seed (`s_enc`) TE + Screened 3-Way TE (`Wa35`) + Continuous-Ratio GAM Hinge Splines
    + Newton-Cholesky `spec3w_glm` (`za, zb, zt`) ONCE per split and writes `.npy` files for GPU & CPU reuse!
    """
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.makedirs(seed_dir, exist_ok=True)
    KMAT_STD = np.load(os.path.join(cache_dir, "KMAT_STD.npy"), mmap_mode="r")
    NCAT_STD = np.load(os.path.join(cache_dir, "NCAT_STD.npy"))
    KMAT_FMT = np.load(os.path.join(cache_dir, "KMAT_FMT.npy"), mmap_mode="r")
    NCAT_FMT = np.load(os.path.join(cache_dir, "NCAT_FMT.npy"))
    BASE_GLM = np.load(os.path.join(cache_dir, "BASE_GLM.npy"), mmap_mode="r")
    LOGC_STD = np.load(os.path.join(cache_dir, "LOGC_STD.npy"), mmap_mode="r")
    CONT_RATIOS = np.load(os.path.join(cache_dir, "CONT_RATIOS.npy"), mmap_mode="r")
    GROUPS = [np.load(os.path.join(cache_dir, f"GROUP_{g}.npy"), mmap_mode="r") for g in range(4)]
    MARKOV = [np.load(os.path.join(cache_dir, f"MARKOV_{m}.npy"), mmap_mode="r") for m in range(4)]

    use_logc = (s_enc % 2 == 1)
    oof_glm_s = np.zeros(ntr, dtype=np.float64)
    favg_glm_s = np.zeros(nte, dtype=np.float64)
    ref_glm_s = None

    for f_tag, a, b in splits:
        JMAT = np.load(os.path.join(cache_dir, f"JMAT_{f_tag}.npy"), mmap_mode="r")
        JNCAT = np.load(os.path.join(cache_dir, f"JNCAT_{f_tag}.npy"))
        WMAT = np.load(os.path.join(cache_dir, f"WMAT_{f_tag}.npy"), mmap_mode="r")
        WNCAT = np.load(os.path.join(cache_dir, f"WNCAT_{f_tag}.npy"))

        Ea20, Eb20, Et20 = te_matrix_seeds(a, b, KMAT_STD, NCAT_STD, y, ntr, smooth=20.0, seeds=(s_enc,))
        Ea100, Eb100, Et100 = te_matrix_seeds(a, b, KMAT_STD, NCAT_STD, y, ntr, smooth=100.0, seeds=(s_enc,), n_cols_limit=84)
        Fa15, Fb15, Ft15 = te_matrix_seeds(a, b, KMAT_FMT, NCAT_FMT, y, ntr, smooth=20.0, seeds=(s_enc,))
        Ja, Jb, Jt = te_matrix_seeds(a, b, JMAT, JNCAT, y, ntr, smooth=35.0, seeds=(s_enc,))
        Wa, Wb, Wt = te_matrix_seeds(a, b, WMAT, WNCAT, y, ntr, smooth=30.0, seeds=(s_enc,))
        Ga, Gb, Gt = gen_fold_seeds(a, b, y, GROUPS, MARKOV, ntr, nte, seeds=(s_enc,))

        Ze_a, Ze_b, Ze_t = standardize_logits(Ea20, Eb20, Et20)
        Zg_a, Zg_b, Zg_t = standardize_logits(Ga, Gb, Gt)
        Zw_a, Zw_b, Zw_t = standardize_logits(Wa, Wb, Wt)
        Sa, Sb, St = build_gam_hinge_splines(CONT_RATIOS[a], CONT_RATIOS[b] if len(b) > 0 else np.empty((0, CONT_RATIOS.shape[1]), dtype=np.float32), CONT_RATIOS[ntr:])

        g_blocks_a = [Ze_a, Zg_a, Zw_a, Sa, BASE_GLM[a]]
        g_blocks_t = [Ze_t, Zg_t, Zw_t, St, BASE_GLM[ntr:]]
        g_blocks_b = [Ze_b, Zg_b, Zw_b, Sb, BASE_GLM[b]] if len(b) > 0 else None
        if use_logc:
            g_blocks_a.append(LOGC_STD[a])
            g_blocks_t.append(LOGC_STD[ntr:])
            if g_blocks_b is not None:
                g_blocks_b.append(LOGC_STD[b])

        Xa_glm = np.hstack(g_blocks_a)
        Xt_glm = np.hstack(g_blocks_t)
        clf = LogisticRegression(C=0.25, solver="newton-cholesky", tol=1e-5, max_iter=100).fit(Xa_glm, y[a])
        za = clf.decision_function(Xa_glm).astype(np.float64)
        zt = clf.decision_function(Xt_glm).astype(np.float64)
        zb = clf.decision_function(np.hstack(g_blocks_b)).astype(np.float64) if g_blocks_b is not None else np.empty(0, dtype=np.float64)
        del Xa_glm, Xt_glm, clf, g_blocks_a, g_blocks_t, g_blocks_b

        if f_tag != "all":
            oof_glm_s[b] = zb
            favg_glm_s += zt / 5.0
        else:
            ref_glm_s = zt.copy()

        pfx = os.path.join(seed_dir, f"sp_{f_tag}")
        for nm, tup in [
            ("Ea20", (Ea20, Eb20, Et20)),
            ("Ea100", (Ea100, Eb100, Et100)),
            ("Fa15", (Fa15, Fb15, Ft15)),
            ("Ja", (Ja, Jb, Jt)),
            ("Wa", (Wa, Wb, Wt)),
            ("Ga", (Ga, Gb, Gt)),
            ("z", (za, zb, zt)),
        ]:
            for pi, arr in enumerate(tup):
                np.save(f"{pfx}_{nm}_{pi}.npy", arr)
        del Ea20, Eb20, Et20, Ea100, Eb100, Et100, Fa15, Fb15, Ft15, Ja, Jb, Jt, Wa, Wb, Wt, Ga, Gb, Gt
        del Ze_a, Ze_b, Ze_t, Zg_a, Zg_b, Zg_t, Zw_a, Zw_b, Zw_t, Sa, Sb, St, za, zb, zt
        gc.collect()

    bp_g = os.path.join(cache_dir, f"glm_3w_s{s_enc}")
    np.save(f"{bp_g}_oof.npy", oof_glm_s)
    np.save(f"{bp_g}_favg.npy", favg_glm_s)
    np.save(f"{bp_g}_refit.npy", ref_glm_s)
    print(f"[{time.time() - T0:7.1f}s] Seed s_enc={s_enc} 3-Way GAM (`spec3w_glm`) OOF AUC={roc_auc_score(y, oof_glm_s):.6f}", flush=True)
    return oof_glm_s, favg_glm_s, ref_glm_s


def assemble_3way_tree_mat(
    f_tag: str,
    part_idx: int,
    row_idx: np.ndarray,
    cache_dir: str,
    seed_dir: str,
    include_cb_extra: bool = False,
):
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    KCNT_STD = np.load(os.path.join(cache_dir, "KCNT_STD.npy"), mmap_mode="r")
    KCNT_FMT = np.load(os.path.join(cache_dir, "KCNT_FMT.npy"), mmap_mode="r")
    ROW_INNOV = np.load(os.path.join(cache_dir, "ROW_INNOV.npy"), mmap_mode="r")
    CONT_RATIOS = np.load(os.path.join(cache_dir, "CONT_RATIOS.npy"), mmap_mode="r")
    JKCNT = np.load(os.path.join(cache_dir, f"JKCNT_{f_tag}.npy"), mmap_mode="r")
    WKCNT = np.load(os.path.join(cache_dir, f"WKCNT_{f_tag}.npy"), mmap_mode="r")

    pfx = os.path.join(seed_dir, f"sp_{f_tag}")
    Ea20 = np.load(f"{pfx}_Ea20_{part_idx}.npy", mmap_mode="r")
    Ea100 = np.load(f"{pfx}_Ea100_{part_idx}.npy", mmap_mode="r")
    Fa15 = np.load(f"{pfx}_Fa15_{part_idx}.npy", mmap_mode="r")
    Ja = np.load(f"{pfx}_Ja_{part_idx}.npy", mmap_mode="r")
    Wa = np.load(f"{pfx}_Wa_{part_idx}.npy", mmap_mode="r")
    z_part = np.load(f"{pfx}_z_{part_idx}.npy")

    blocks = [
        RAWV[row_idx],
        Ea20,
        KCNT_STD[row_idx],
        Fa15,
        KCNT_FMT[row_idx],
    ]
    if Ja.shape[1] > 0:
        blocks.extend([Ja, JKCNT[row_idx]])
    if Wa.shape[1] > 0:
        blocks.extend([Wa, WKCNT[row_idx]])
    blocks.extend([ROW_INNOV[row_idx], CONT_RATIOS[row_idx], Ea100])
    if include_cb_extra:
        ONEHOT = np.load(os.path.join(cache_dir, "ONEHOT.npy"), mmap_mode="r")
        Ga = np.load(f"{pfx}_Ga_{part_idx}.npy", mmap_mode="r")
        blocks.extend([ONEHOT[row_idx], Ga])

    return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32), z_part


def _worker_cat_3w(
    gpu_idx: int,
    s_enc: int,
    cache_dir: str,
    seed_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs in an isolated process (`CUDA_VISIBLE_DEVICES=str(gpu_idx)`) so CatBoost's static GPU
    memory pool is 100% freed by the OS before PyTorch launches!
    """
    if not smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    from catboost import CatBoostClassifier, CatBoostError, Pool
    import torch

    use_gpu = bool(torch.cuda.is_available()) and not smoke
    gpu_id_str = "0"

    y = np.load(os.path.join(cache_dir, "y.npy"))
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    depth = 5 if (s_enc % 2 == 0) else 6
    lr_cb = 0.024 if depth == 5 else 0.020
    l2_cb = 8.0 if depth == 5 else 12.0

    oof_cb = np.zeros(ntr, dtype=np.float64)
    favg_cb = np.zeros(nte, dtype=np.float64)
    its_cb = []

    for f_idx, (a, b) in enumerate(folds):
        f_tag = str(f_idx)
        Xa, za = assemble_3way_tree_mat(f_tag, 0, a, cache_dir, seed_dir, include_cb_extra=True)
        Xb, zb = assemble_3way_tree_mat(f_tag, 1, b, cache_dir, seed_dir, include_cb_extra=True)
        Xt, zt = assemble_3way_tree_mat(f_tag, 2, test_idx, cache_dir, seed_dir, include_cb_extra=True)

        p_tr = Pool(data=Xa, label=y[a].astype(np.float32), baseline=za)
        p_va = Pool(data=Xb, label=y[b].astype(np.float32), baseline=zb)
        p_te = Pool(data=Xt, baseline=zt)

        cb_kw = dict(
            iterations=20 if smoke else 16000,
            learning_rate=lr_cb,
            depth=depth,
            l2_leaf_reg=l2_cb,
            loss_function="Logloss",
            eval_metric="AUC",
            early_stopping_rounds=10 if smoke else 250,
            random_seed=42 + s_enc * 137 + f_idx,
            task_type="GPU" if use_gpu else "CPU",
            verbose=False,
        )
        if use_gpu:
            cb_kw["devices"] = gpu_id_str

        try:
            cb = CatBoostClassifier(**cb_kw)
            cb.fit(p_tr, eval_set=p_va, use_best_model=True)
        except CatBoostError:
            cb_kw["eval_metric"] = "Logloss"
            cb = CatBoostClassifier(**cb_kw)
            cb.fit(p_tr, eval_set=p_va, use_best_model=True)

        best_it = max(1, int(cb.get_best_iteration()) + 1)
        its_cb.append(best_it)
        oof_cb[b] = cb.predict(p_va, prediction_type="RawFormulaVal")
        favg_cb += cb.predict(p_te, prediction_type="RawFormulaVal") / len(folds)
        del Xa, Xb, Xt, p_tr, p_va, p_te, cb
        gc.collect()

    nr_cb = max(5 if smoke else 10, int(round(np.mean(its_cb) * 1.25)))
    Xa_all, za_all = assemble_3way_tree_mat("all", 0, all_idx, cache_dir, seed_dir, include_cb_extra=True)
    Xt_all, zt_all = assemble_3way_tree_mat("all", 2, test_idx, cache_dir, seed_dir, include_cb_extra=True)
    p_all = Pool(data=Xa_all, label=y.astype(np.float32), baseline=za_all)
    p_te_all = Pool(data=Xt_all, baseline=zt_all)
    ref_kw = dict(
        iterations=nr_cb,
        learning_rate=lr_cb,
        depth=depth,
        l2_leaf_reg=l2_cb,
        loss_function="Logloss",
        random_seed=42 + s_enc * 137,
        task_type="GPU" if use_gpu else "CPU",
        verbose=False,
    )
    if use_gpu:
        ref_kw["devices"] = gpu_id_str
    cb_ref = CatBoostClassifier(**ref_kw)
    cb_ref.fit(p_all)
    ref_cb = cb_ref.predict(p_te_all, prediction_type="RawFormulaVal")
    del Xa_all, Xt_all, p_all, p_te_all, cb_ref
    gc.collect()

    bp_cb = os.path.join(cache_dir, f"cat_3w_s{s_enc}")
    np.save(f"{bp_cb}_oof.npy", oof_cb)
    np.save(f"{bp_cb}_favg.npy", favg_cb)
    np.save(f"{bp_cb}_refit.npy", ref_cb)
    with open(f"{bp_cb}_meta.json", "w") as f:
        json.dump({"iters": its_cb, "refit_iter": nr_cb}, f)
    print(
        f"[{time.time() - T0:7.1f}s] GPU{gpu_idx} CatBoost d={depth} s_enc={s_enc} | OOF AUC={roc_auc_score(y, oof_cb):.6f} | refit={nr_cb}",
        flush=True,
    )


def _worker_moe_nn_3w(
    gpu_idx: int,
    s_enc: int,
    cache_dir: str,
    seed_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs Regime-Gated 4-Expert Mixture-of-Experts Residual MLP in a fresh isolated CUDA process!
    """
    if not smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    use_gpu = bool(torch.cuda.is_available()) and not smoke
    dev = torch.device("cuda:0" if use_gpu else "cpu")
    y = np.load(os.path.join(cache_dir, "y.npy"))
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    class GhostBatchNorm1d(nn.Module):
        def __init__(self, num_features: int, virtual_bs: int = 128, momentum: float = 0.05):
            super().__init__()
            self.bn = nn.BatchNorm1d(num_features, momentum=momentum)
            self.vbs = virtual_bs

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.training and x.size(0) > self.vbs:
                chunks = x.chunk(max(1, math.ceil(x.size(0) / self.vbs)), dim=0)
                out = [
                    self.bn(c)
                    if c.size(0) > 1
                    else F.batch_norm(c, self.bn.running_mean, self.bn.running_var, self.bn.weight, self.bn.bias, False)
                    for c in chunks
                ]
                return torch.cat(out, dim=0)
            return self.bn(x)

    class RegimeGatedMoEResidualMLP(nn.Module):
        def __init__(self, d_in: int, d_gate: int, n_experts: int = 4, vbs: int = 128):
            super().__init__()
            self.n_experts = n_experts
            self.stem = nn.Sequential(
                nn.Linear(d_in, 384, bias=False),
                GhostBatchNorm1d(384, virtual_bs=vbs),
                nn.SiLU(),
                nn.Dropout(0.20),
            )
            self.router = nn.Sequential(
                nn.Linear(d_gate, 64),
                nn.SiLU(),
                nn.Linear(64, n_experts),
            )
            self.experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(384 + d_gate, 128, bias=False),
                    GhostBatchNorm1d(128, virtual_bs=vbs),
                    nn.SiLU(),
                    nn.Dropout(0.20 + 0.03 * k),
                    nn.Linear(128, 1),
                )
                for k in range(n_experts)
            ])
            for exp_net in self.experts:
                nn.init.normal_(exp_net[-1].weight, mean=0.0, std=0.02)
                nn.init.zeros_(exp_net[-1].bias)
            nn.init.zeros_(self.router[-1].bias)
            self.res_gate = nn.Parameter(torch.tensor(0.06))

        def forward(self, x: torch.Tensor, g_ctx: torch.Tensor, z_base: torch.Tensor):
            h = torch.cat([self.stem(x), g_ctx], dim=-1)
            gates = torch.softmax(self.router(g_ctx), dim=-1)  # [B, 4]
            exp_preds = torch.cat([e(h) for e in self.experts], dim=-1)  # [B, 4]
            delta = (gates * exp_preds).sum(dim=-1)
            return z_base + self.res_gate * delta, gates

    @torch.no_grad()
    def update_ema(ema_m: nn.Module, m: nn.Module, decay: float):
        for pe, p in zip(ema_m.parameters(), m.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for be, b in zip(ema_m.buffers(), m.buffers()):
            be.copy_(b)

    @torch.no_grad()
    def predict_moe(m: nn.Module, X_g: torch.Tensor, G_g: torch.Tensor, z_g: torch.Tensor, bs_eval: int = 8192) -> np.ndarray:
        m.eval()
        out = torch.empty(X_g.size(0), dtype=torch.float32, device=X_g.device)
        for s in range(0, X_g.size(0), bs_eval):
            e = min(X_g.size(0), s + bs_eval)
            out[s:e], _ = m(X_g[s:e], G_g[s:e], z_g[s:e])
        return out.cpu().numpy().astype(np.float64)

    MLP_CONT_STATIC = np.load(os.path.join(cache_dir, "MLP_CONT_STATIC.npy"), mmap_mode="r")
    CONT_RATIOS = np.load(os.path.join(cache_dir, "CONT_RATIOS.npy"), mmap_mode="r")
    GATE_RAW = np.load(os.path.join(cache_dir, "GATE_RAW.npy"), mmap_mode="r")

    def build_moe_views(f_tag: str, a_idx: np.ndarray, b_idx: np.ndarray):
        pfx = os.path.join(seed_dir, f"sp_{f_tag}")
        Ea20 = [np.load(f"{pfx}_Ea20_{pi}.npy") for pi in range(3)]
        Ga_arr = [np.load(f"{pfx}_Ga_{pi}.npy") for pi in range(3)]
        Wa_arr = [np.load(f"{pfx}_Wa_{pi}.npy") for pi in range(3)]
        Fa15 = [np.load(f"{pfx}_Fa15_{pi}.npy") for pi in range(3)]
        Ea100 = [np.load(f"{pfx}_Ea100_{pi}.npy") for pi in range(3)]
        Ja = [np.load(f"{pfx}_Ja_{pi}.npy") for pi in range(3)]
        z_tup = [np.load(f"{pfx}_z_{pi}.npy") for pi in range(3)]

        Ze = standardize_logits(*Ea20)
        Zg = standardize_logits(*Ga_arr)
        Zw = standardize_logits(*Wa_arr)
        Zf_a, Zf_b, Zf_t = standardize_logits(*Fa15)
        Ze100_a, Ze100_b, Ze100_t = standardize_logits(*Ea100)
        Zj_a, Zj_b, Zj_t = standardize_logits(*Ja)
        Spl = build_gam_hinge_splines(
            CONT_RATIOS[a_idx],
            CONT_RATIOS[b_idx] if len(b_idx) > 0 else np.empty((0, CONT_RATIOS.shape[1]), dtype=np.float32),
            CONT_RATIOS[test_idx],
        )
        del Ea20, Ga_arr, Wa_arr, Fa15, Ea100, Ja

        ba_list = [Ze[0], Zg[0], Zf_a, Ze100_a, Zw[0], Zj_a, Spl[0], MLP_CONT_STATIC[a_idx], z_tup[0][:, None].astype(np.float32)]
        bt_list = [Ze[2], Zg[2], Zf_t, Ze100_t, Zw[2], Zj_t, Spl[2], MLP_CONT_STATIC[test_idx], z_tup[2][:, None].astype(np.float32)]
        raw_a = np.hstack(ba_list)
        raw_t = np.hstack(bt_list)
        mu_x = raw_a.mean(axis=0, keepdims=True)
        sd_x = raw_a.std(axis=0, keepdims=True) + 1e-6
        Xa = np.clip((raw_a - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)
        Xt = np.clip((raw_t - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)

        def make_gate_raw(r_idx: np.ndarray, z_vec: np.ndarray):
            p0 = expit(np.clip(z_vec, -30.0, 30.0))
            ov = np.sqrt(np.maximum(p0 * (1.0 - p0), 0.0)).astype(np.float32)
            return np.column_stack([GATE_RAW[r_idx], z_vec.astype(np.float32), ov])

        ga_raw = make_gate_raw(a_idx, z_tup[0])
        gt_raw = make_gate_raw(test_idx, z_tup[2])
        mu_g = ga_raw.mean(axis=0, keepdims=True)
        sd_g = ga_raw.std(axis=0, keepdims=True) + 1e-6
        Ga_v = np.clip((ga_raw - mu_g) / sd_g, -6.0, 6.0).astype(np.float32)
        Gt_v = np.clip((gt_raw - mu_g) / sd_g, -6.0, 6.0).astype(np.float32)

        Xb, Gb_v = None, None
        if len(b_idx) > 0:
            bb_list = [Ze[1], Zg[1], Zf_b, Ze100_b, Zw[1], Zj_b, Spl[1], MLP_CONT_STATIC[b_idx], z_tup[1][:, None].astype(np.float32)]
            Xb = np.clip((np.hstack(bb_list) - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)
            gb_raw = make_gate_raw(b_idx, z_tup[1])
            Gb_v = np.clip((gb_raw - mu_g) / sd_g, -6.0, 6.0).astype(np.float32)
        return Xa, Xb, Xt, Ga_v, Gb_v, Gt_v, z_tup[0], z_tup[1], z_tup[2]

    bs = 128 if smoke else 1024
    vbs = 32 if smoke else 128
    n_epochs = 2 if smoke else 4

    oof_nn = np.zeros(ntr, dtype=np.float64)
    favg_nn = np.zeros(nte, dtype=np.float64)
    steps_nn = []

    for f_idx, (a, b) in enumerate(folds):
        Xa_np, Xb_np, Xt_np, Ga_np, Gb_np, Gt_np, za, zb, zt = build_moe_views(str(f_idx), a, b)
        d_in, d_gate = Xa_np.shape[1], Ga_np.shape[1]

        Xa_g = torch.as_tensor(Xa_np, device=dev)
        Xb_g = torch.as_tensor(Xb_np, device=dev)
        Xt_g = torch.as_tensor(Xt_np, device=dev)
        Ga_g = torch.as_tensor(Ga_np, device=dev)
        Gb_g = torch.as_tensor(Gb_np, device=dev)
        Gt_g = torch.as_tensor(Gt_np, device=dev)
        ya_g = torch.as_tensor(y[a], dtype=torch.float32, device=dev)
        za_g = torch.as_tensor(za, dtype=torch.float32, device=dev)
        zb_g = torch.as_tensor(zb, dtype=torch.float32, device=dev)
        zt_g = torch.as_tensor(zt, dtype=torch.float32, device=dev)
        del Xa_np, Xb_np, Xt_np, Ga_np, Gb_np, Gt_np

        seed_val = 42 + s_enc * 137 + f_idx
        random.seed(seed_val)
        np.random.seed(seed_val)
        torch.manual_seed(seed_val)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed_val)

        model = RegimeGatedMoEResidualMLP(d_in=d_in, d_gate=d_gate, n_experts=4, vbs=vbs).to(dev)
        ema_model = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)

        steps_per_ep = max(4, len(a) // bs)
        quarter_steps = max(1, steps_per_ep // 4)
        total_steps = steps_per_ep * n_epochs
        rng = np.random.RandomState(seed_val * 17)

        best_auc = float(roc_auc_score(y[b], zb))
        best_vm = zb.copy()
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_step = 0
        g_step = 0

        for _ep in range(n_epochs):
            model.train()
            perm = torch.as_tensor(rng.permutation(len(a))[: steps_per_ep * bs], dtype=torch.long, device=dev)
            batches = perm.view(steps_per_ep, bs)
            for s in range(steps_per_ep):
                g_step += 1
                prog = g_step / max(1, total_steps)
                opt.param_groups[0]["lr"] = 7e-4 * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                bi = batches[s]
                opt.zero_grad(set_to_none=True)
                lg, gates = model(Xa_g[bi], Ga_g[bi], za_g[bi])
                mean_g = gates.mean(dim=0)
                lb_loss = (mean_g * torch.log(mean_g.clamp_min(1e-6) * 4.0)).sum()
                loss = F.binary_cross_entropy_with_logits(lg, ya_g[bi]) + 5e-4 * lb_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                update_ema(ema_model, model, 0.992)

                if (s + 1) % quarter_steps == 0 or (s + 1) == steps_per_ep:
                    vm_raw = predict_moe(model, Xb_g, Gb_g, zb_g)
                    vm_ema = predict_moe(ema_model, Xb_g, Gb_g, zb_g)
                    a_raw = float(roc_auc_score(y[b], vm_raw))
                    a_ema = float(roc_auc_score(y[b], vm_ema))
                    if a_ema >= a_raw and a_ema > best_auc + 1e-7:
                        best_auc = a_ema
                        best_vm = vm_ema
                        best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                        best_step = g_step
                    elif a_raw > best_auc + 1e-7:
                        best_auc = a_raw
                        best_vm = vm_raw
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_step = g_step
                    model.train()

        oof_nn[b] = best_vm
        if best_step == 0:
            favg_nn += zt / len(folds)
        else:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            favg_nn += predict_moe(model, Xt_g, Gt_g, zt_g) / len(folds)
        steps_nn.append(best_step)
        del model, ema_model, opt, best_state, Xa_g, Xb_g, Xt_g, Ga_g, Gb_g, Gt_g, ya_g, za_g, zb_g, zt_g
        gc.collect()

    # 1.25x 700k Refit for Regime-Gated MoE Residual MLP
    Xa_all_np, _, Xt_all_np, Ga_all_np, _, Gt_all_np, za_all, _, zt_all = build_moe_views("all", all_idx, np.empty(0, dtype=np.int64))
    n_ref_steps = int(round(np.mean(steps_nn) * 1.25))
    if n_ref_steps <= 0:
        ref_nn = zt_all.copy()
    else:
        Xa_all_g = torch.as_tensor(Xa_all_np, device=dev)
        Xt_all_g = torch.as_tensor(Xt_all_np, device=dev)
        Ga_all_g = torch.as_tensor(Ga_all_np, device=dev)
        Gt_all_g = torch.as_tensor(Gt_all_np, device=dev)
        y_all_g = torch.as_tensor(y, dtype=torch.float32, device=dev)
        za_all_g = torch.as_tensor(za_all, dtype=torch.float32, device=dev)
        zt_all_g = torch.as_tensor(zt_all, dtype=torch.float32, device=dev)
        torch.manual_seed(42 + s_enc * 137)
        m_r = RegimeGatedMoEResidualMLP(d_in=Xa_all_np.shape[1], d_gate=Ga_all_np.shape[1], n_experts=4, vbs=vbs).to(dev)
        ema_r = copy.deepcopy(m_r).eval()
        opt_r = torch.optim.AdamW(m_r.parameters(), lr=7e-4, weight_decay=1e-3)
        rng_r = np.random.RandomState(42 + s_enc * 991)
        steps_ep_all = max(4, ntr // bs)
        tot_sched = max(n_ref_steps, int(round(steps_ep_all * n_epochs * 1.25)))
        m_r.train()
        sc = 0
        while sc < n_ref_steps:
            perm = torch.as_tensor(rng_r.permutation(ntr)[: steps_ep_all * bs], dtype=torch.long, device=dev)
            batches = perm.view(steps_ep_all, bs)
            for s in range(steps_ep_all):
                if sc >= n_ref_steps:
                    break
                sc += 1
                prog = sc / max(1, tot_sched)
                opt_r.param_groups[0]["lr"] = 7e-4 * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                bi = batches[s]
                opt_r.zero_grad(set_to_none=True)
                lg, gates = m_r(Xa_all_g[bi], Ga_all_g[bi], za_all_g[bi])
                mean_g = gates.mean(dim=0)
                lb_loss = (mean_g * torch.log(mean_g.clamp_min(1e-6) * 4.0)).sum()
                loss = F.binary_cross_entropy_with_logits(lg, y_all_g[bi]) + 5e-4 * lb_loss
                loss.backward()
                nn.utils.clip_grad_norm_(m_r.parameters(), 1.0)
                opt_r.step()
                update_ema(ema_r, m_r, 0.992)
        ref_nn = predict_moe(ema_r, Xt_all_g, Gt_all_g, zt_all_g)
        del m_r, ema_r, opt_r, Xa_all_g, Xt_all_g, Ga_all_g, Gt_all_g, y_all_g, za_all_g, zt_all_g
    del Xa_all_np, Xt_all_np, Ga_all_np, Gt_all_np
    gc.collect()

    bp_nn = os.path.join(cache_dir, f"moe_nn_s{s_enc}")
    np.save(f"{bp_nn}_oof.npy", oof_nn)
    np.save(f"{bp_nn}_favg.npy", favg_nn)
    np.save(f"{bp_nn}_refit.npy", ref_nn)
    with open(f"{bp_nn}_meta.json", "w") as f:
        json.dump({"iters": steps_nn, "refit_iter": n_ref_steps}, f)
    print(
        f"[{time.time() - T0:7.1f}s] GPU{gpu_idx} GatedMoE-ResMLP s_enc={s_enc} | OOF AUC={roc_auc_score(y, oof_nn):.6f} | steps={steps_nn}",
        flush=True,
    )


def run_lgb_l5_seed(
    s_enc: int,
    cache_dir: str,
    seed_dir: str,
    folds: list,
    y: np.ndarray,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs `num_leaves=5` (allowing depth-3 / 3-way splits!) LightGBM Residual Booster around `z_3w_glm`.
    """
    import lightgbm as lgb

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    cat_idx_rawv = [19, 20, 21, 22, 23]
    mcs = 10 if smoke else 110

    p_l5 = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.018,
        "num_leaves": 5,
        "min_child_samples": mcs,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.45,
        "reg_lambda": 2.5,
        "max_bin": 255,
        "force_col_wise": True,
        "verbose": -1,
        "n_jobs": 2 if smoke else NJOBS,
    }
    bkw = {"min_data_in_leaf": mcs, "max_bin": 255, "force_col_wise": True, "verbose": -1}

    oof_l5 = np.zeros(ntr, dtype=np.float64)
    favg_l5 = np.zeros(nte, dtype=np.float64)
    its_l5 = []

    for f_idx, (a, b) in enumerate(folds):
        f_tag = str(f_idx)
        Xa, za = assemble_3way_tree_mat(f_tag, 0, a, cache_dir, seed_dir)
        Xb, zb = assemble_3way_tree_mat(f_tag, 1, b, cache_dir, seed_dir)
        Xt, zt = assemble_3way_tree_mat(f_tag, 2, test_idx, cache_dir, seed_dir)

        dtr = lgb.Dataset(Xa, label=y[a], init_score=za, categorical_feature=cat_idx_rawv, params=bkw)
        dva = lgb.Dataset(Xb, label=y[b], init_score=zb, reference=dtr, categorical_feature=cat_idx_rawv, params=bkw)
        bst = lgb.train(
            dict(p_l5, seed=42 + s_enc * 137 + f_idx),
            dtr,
            num_boost_round=20 if smoke else 8000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(10 if smoke else 300, verbose=False)],
        )
        it = int(bst.best_iteration)
        its_l5.append(it)
        oof_l5[b] = zb + bst.predict(Xb, num_iteration=it, raw_score=True)
        favg_l5 += (zt + bst.predict(Xt, num_iteration=it, raw_score=True)) / len(folds)
        del bst, Xa, Xb, Xt, dtr, dva
        gc.collect()

    nr_l5 = max(5 if smoke else 10, int(round(np.mean(its_l5) * 1.25)))
    Xa_all, za_all = assemble_3way_tree_mat("all", 0, all_idx, cache_dir, seed_dir)
    Xt_all, zt_all = assemble_3way_tree_mat("all", 2, test_idx, cache_dir, seed_dir)
    d_all = lgb.Dataset(Xa_all, label=y, init_score=za_all, categorical_feature=cat_idx_rawv, params=bkw)
    p_ref = {k: v for k, v in p_l5.items() if k != "metric"}
    bst_r = lgb.train(dict(p_ref, seed=42 + s_enc * 137), d_all, num_boost_round=nr_l5)
    ref_l5 = zt_all + bst_r.predict(Xt_all, raw_score=True)
    del bst_r, Xa_all, Xt_all, d_all
    gc.collect()

    bp = os.path.join(cache_dir, f"lgb_l5_s{s_enc}")
    np.save(f"{bp}_oof.npy", oof_l5)
    np.save(f"{bp}_favg.npy", favg_l5)
    np.save(f"{bp}_refit.npy", ref_l5)
    with open(f"{bp}_meta.json", "w") as f:
        json.dump({"iters": its_l5, "refit_iter": nr_l5}, f)
    log(f"CPU LGB l=5 s_enc={s_enc} | OOF AUC={roc_auc_score(y, oof_l5):.6f} | refit={nr_l5}")


def load_triplet(cache_dir: str, tag: str):
    bp = os.path.join(cache_dir, tag)
    with open(f"{bp}_meta.json") as f:
        meta = json.load(f)
    return np.load(f"{bp}_oof.npy"), np.load(f"{bp}_favg.npy"), np.load(f"{bp}_refit.npy"), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-rows", type=int, default=0, help="Local smoke test row count")
    args = ap.parse_args()
    smoke = args.smoke_rows > 0

    if smoke:
        gpu_count = 0
    else:
        import torch
        gpu_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    log(f"Starting {KERNEL_SLUG} | CPUs={NJOBS} | GPUs={gpu_count} | smoke={smoke}")

    train_path = locate_input_file("train.csv", required=True)
    test_path = locate_input_file("test.csv", required=True)

    if smoke:
        tr = pd.read_csv(train_path, nrows=args.smoke_rows)
        te = pd.read_csv(test_path, nrows=max(200, args.smoke_rows // 3))
    else:
        tr = pd.read_csv(train_path)
        te = pd.read_csv(test_path)

    for df in (tr, te):
        df[FLAGS] = df[FLAGS].astype("int8")

    y = tr[TARGET].astype(np.int32).values
    ntr, nte = len(tr), len(te)
    if not smoke:
        assert ntr == NTR_EXPECTED, f"Expected {NTR_EXPECTED} train rows, got {ntr}"
        assert nte == NTE_EXPECTED, f"Expected {NTE_EXPECTED} test rows, got {nte}"
        assert int(y.sum()) == POS_EXPECTED, f"Expected {POS_EXPECTED} positives, got {int(y.sum())}"

    FOLDS = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(ntr, dtype=np.int8), y))
    if not smoke:
        val_sums = [int(b.sum()) for _, b in FOLDS]
        assert val_sums == EXPECTED_VAL_SUMS, f"Fold index checksum mismatch: {val_sums}"
    log(f"Verified canonical 5-fold splits & dataset constants (NTR={ntr}, NTE={nte}, pos={int(y.sum())})")

    full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
    del tr, te
    gc.collect()

    # Split scratch across `/tmp` (~6.7 GB) and `/kaggle/working/_tmp_s3w` (~4.5 GB < 20 GB quota)
    cache_dir = os.path.join(OUT_DIR if smoke else "/tmp", "_s6e11_3way_gam_cache")
    work_tmp = os.path.join(OUT_DIR, "_tmp_s3w_b")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(work_tmp, exist_ok=True)
    try:
        np.save(os.path.join(cache_dir, "y.npy"), y)
        disc_pool, float_pool, bpe_trigram_pool = build_3way_static_cache(full, train_path, test_path, ntr, nte, cache_dir, smoke=smoke)
        del full
        gc.collect()

        ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
        SPLITS = [(str(f), a, b) for f, (a, b) in enumerate(FOLDS)] + [("all", ALL_SPLIT[0], ALL_SPLIT[1])]

        for f_tag, a, _ in SPLITS:
            jmat, jncat, jkcnt, wmat, wncat, wkcnt, wnames = discover_outer_fold_2way_and_3way_gtest(
                a, y, disc_pool, float_pool, bpe_trigram_pool, smoke=smoke
            )
            np.save(os.path.join(cache_dir, f"JMAT_{f_tag}.npy"), jmat)
            np.save(os.path.join(cache_dir, f"JNCAT_{f_tag}.npy"), jncat)
            np.save(os.path.join(cache_dir, f"JKCNT_{f_tag}.npy"), jkcnt)
            np.save(os.path.join(cache_dir, f"WMAT_{f_tag}.npy"), wmat)
            np.save(os.path.join(cache_dir, f"WNCAT_{f_tag}.npy"), wncat)
            np.save(os.path.join(cache_dir, f"WKCNT_{f_tag}.npy"), wkcnt)
            if f_tag == "0":
                METRICS_REGISTRY["discovered_3way_keys_fold0"] = wnames
                log(f"Fold 0 G-test (G - 2.0*df > 30) admitted {len(wnames)} 3-way/BPE/ratio keys: {wnames}")
        del disc_pool, float_pool, bpe_trigram_pool
        gc.collect()

        seed_pairs = [(0, 1)] if smoke else [(0, 1), (2, 3)]
        ctx = mp.get_context("spawn")

        glm_oofs, glm_favgs, glm_refs = [], [], []
        cat_oofs, cat_favgs, cat_refs, cat_its, cat_rits = [], [], [], [], []
        nn_oofs, nn_favgs, nn_refs, nn_its, nn_rits = [], [], [], [], []
        lgb_oofs, lgb_favgs, lgb_refs, lgb_its, lgb_rits = [], [], [], [], []

        for s_a, s_b in seed_pairs:
            t_pair = time.time()
            sdir_a = os.path.join(cache_dir, f"seed_{s_a}")
            sdir_b = os.path.join(work_tmp, f"seed_{s_b}")

            # Build both seed bundles IN PARALLEL across 2 CPU processes!
            if not smoke:
                pb0 = ctx.Process(target=build_and_save_3way_seed_bundles, args=(s_a, SPLITS, cache_dir, sdir_a, y, ntr, nte))
                pb1 = ctx.Process(target=build_and_save_3way_seed_bundles, args=(s_b, SPLITS, cache_dir, sdir_b, y, ntr, nte))
                pb0.start()
                pb1.start()
                pb0.join()
                pb1.join()
                if pb0.exitcode != 0 or pb1.exitcode != 0:
                    raise RuntimeError(f"Seed bundle worker failed: ({pb0.exitcode}, {pb1.exitcode})")
            else:
                build_and_save_3way_seed_bundles(s_a, SPLITS, cache_dir, sdir_a, y, ntr, nte)
                build_and_save_3way_seed_bundles(s_b, SPLITS, cache_dir, sdir_b, y, ntr, nte)

            for s_cur in (s_a, s_b):
                bp_g = os.path.join(cache_dir, f"glm_3w_s{s_cur}")
                glm_oofs.append(np.load(f"{bp_g}_oof.npy"))
                glm_favgs.append(np.load(f"{bp_g}_favg.npy"))
                glm_refs.append(np.load(f"{bp_g}_refit.npy"))

            save_bagged_member_outputs("spec3w_glm", glm_oofs, glm_favgs, glm_refs, y, FOLDS, [200] * 5, 200, time.time() - T0, smoke)

            # Parallel Dual-T4 GPU execution in isolated OS processes (CatBoost pair -> MoE NN pair):
            for worker_fn, w_label in [(_worker_cat_3w, "CatBoost"), (_worker_moe_nn_3w, "GatedMoE-NN")]:
                if gpu_count >= 2:
                    p0 = ctx.Process(target=worker_fn, args=(0, s_a, cache_dir, sdir_a, FOLDS, ntr, nte, smoke))
                    p1 = ctx.Process(target=worker_fn, args=(1, s_b, cache_dir, sdir_b, FOLDS, ntr, nte, smoke))
                    p0.start()
                    p1.start()
                    p0.join()
                    p1.join()
                    if p0.exitcode != 0 or p1.exitcode != 0:
                        raise RuntimeError(f"Dual-T4 {w_label} worker failed on pair ({s_a}, {s_b}): ({p0.exitcode}, {p1.exitcode})")
                else:
                    worker_fn(0, s_a, cache_dir, sdir_a, FOLDS, ntr, nte, smoke)
                    worker_fn(0, s_b, cache_dir, sdir_b, FOLDS, ntr, nte, smoke)

            # 4-vCPU `num_leaves=5` LightGBM across `s_a` and `s_b`, freeing each seed's disk cache immediately after!
            for s_cur, sd_cur in [(s_a, sdir_a), (s_b, sdir_b)]:
                run_lgb_l5_seed(s_cur, cache_dir, sd_cur, FOLDS, y, ntr, nte, smoke)
                shutil.rmtree(sd_cur, ignore_errors=True)

                oc, fc, rc, mc = load_triplet(cache_dir, f"cat_3w_s{s_cur}")
                cat_oofs.append(oc); cat_favgs.append(fc); cat_refs.append(rc); cat_its.append(mc["iters"]); cat_rits.append(mc["refit_iter"])

                on, fn, rn, mn = load_triplet(cache_dir, f"moe_nn_s{s_cur}")
                nn_oofs.append(on); nn_favgs.append(fn); nn_refs.append(rn); nn_its.append(mn["iters"]); nn_rits.append(mn["refit_iter"])

                ol, fl, rl, ml = load_triplet(cache_dir, f"lgb_l5_s{s_cur}")
                lgb_oofs.append(ol); lgb_favgs.append(fl); lgb_refs.append(rl); lgb_its.append(ml["iters"]); lgb_rits.append(ml["refit_iter"])

            el_now = time.time() - T0
            save_bagged_member_outputs(
                "spec3w_cat_d5d6_bag4",
                cat_oofs,
                cat_favgs,
                cat_refs,
                y,
                FOLDS,
                [int(round(x)) for x in np.mean(cat_its, axis=0)],
                int(round(np.mean(cat_rits))),
                el_now,
                smoke,
            )
            save_bagged_member_outputs(
                "spec3w_gated_res_mlp_bag4",
                nn_oofs,
                nn_favgs,
                nn_refs,
                y,
                FOLDS,
                [int(round(x)) for x in np.mean(nn_its, axis=0)],
                int(round(np.mean(nn_rits))),
                el_now,
                smoke,
            )
            save_bagged_member_outputs(
                "spec3w_lgb_l5_bag4",
                lgb_oofs,
                lgb_favgs,
                lgb_refs,
                y,
                FOLDS,
                [int(round(x)) for x in np.mean(lgb_its, axis=0)],
                int(round(np.mean(lgb_rits))),
                el_now,
                smoke,
            )
            log(f"=== Completed Seed Pair ({s_a}, {s_b}) in {time.time() - t_pair:.1f}s ===")
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(work_tmp, ignore_errors=True)

    log(f"ALL 3-WAY GAM, D5/D6 CATBOOST, L5 LGB & GATED-MoE NN MODELS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
