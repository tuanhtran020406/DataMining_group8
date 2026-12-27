#!/usr/bin/env python3
"""
S6E11 Wave 4 Sovereign Masterpiece Kernel 1: True Per-Seed 0.951355+ Residual Booster Bagging Suite
  - Ports the exact feature, encoding, and variance-preservation physics of `sovereign_local_pipeline.py`
    (which achieved 0.9513554 RL OOF AUC on 1-seed `sov_lgb_glmboost_l3` and 0.9513233 on 2-seed `l4`)
    to Kaggle's 30GB RAM + Dual Nvidia Tesla T4 GPUs!
  - Key Variance-Preservation Law (fixes the -0.00030 pre-averaging collapse):
      * NEVER pre-average inner cross-fitted `Ea` across seeds before fitting `za` and residual GBDTs!
      * Instead, for EVERY seed `s in 0..5`, compute true 1-seed 5-fold inner OOF `(Ea20_s, Ga_s, Ea100_s,
        Fa15_s, Ja_gtest45_s)` -> fit matched 1-seed Newton-Cholesky GLM `za_s` (kept strictly non-collinear
        on `[Ze20_s, Zg_s, BASE_GLM (+ LCa_std)]`) -> train Residual Booster `B_s(X_innov_s100, init=za_s)`
        + `1.25x` 700k full-data refit -> bag predictions across all seeds in within-fold rank-logit space!
  - Exact `innov_s100` Tree Feature Matrix (~346 cols):
      * `RAWV` (30: 13 NUMS + 6 FLAGS + 5 sorted CATS + 6 cents)
      * `Ea20_s` (92: 84 base + 8 Megayak joints, smooth=20) + `KCNT_92` (92)
      * `Fa15_s` (15: 64-state flag_pattern + 6 UTF-8 byte lengths `slen_` + 6 trailing-zero `tzfmt_` +
        `channel_x_device` + `auth_x_cvv`, smooth=20) + `KCNT_fmt15` (15)
      * `Ja_s` + `JK` (strictly fold-inside Deviance G-test `G - 1.5*df > 45.0`, max_pairs=6, smooth=35)
      * `ROW_INNOV` (9: `row_sum/min/std_log_kcnt`, `row_rare_le2/5/20`, `amount_to_balance_ratio`,
        `foreign_x_ip_mismatch`, `flag_sum`)
      * `Ea100_s` (84: smooth=100 conservative 1D Empirical Bayes TE on all 84 base keys — gives trees
        shrinkage-regularized splits without polluting linear GLM!)
  - Models Saved (100% float64, natural calibrated marginal, KS < 0.002):
      1. `sov15_glm_gen` & `sov15_glm_cnt`
      2. `sov15_xgb_d2_bag6` (6-seed CUDA hist depth=2) & `sov15_xgb_d3_bag3` (3-seed regularized depth=3)
      3. `sov15_cat_d4d5_bag6` (+ `sov15_cat_d4_bag3`, `sov15_cat_d5_bag3` on Dual T4s)
      4. `sov15_res_mlp_bag4` (4-seed GhostBatchNorm Residual Bottleneck MLP [384, 192] on Dual T4s)
      5. `sov15_lgb_l3_bag6` (6-seed 3-leaf LightGBM, lr=0.025) & `sov15_lgb_l4_bag6` (6-seed 4-leaf, lr=0.020)

Slug: tanluu/s6e11-gpu-sov-09515-suite-v1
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
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, ndtri
from scipy.stats import ks_2samp, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

T0 = time.time()
KERNEL_SLUG = "tanluu/s6e11-gpu-sov-09515-suite-v1"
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
    la = safe_logit(ba)
    mu = la.mean(axis=0, keepdims=True)
    sd = la.std(axis=0, keepdims=True) + 1e-7
    za = ((la - mu) / sd).astype(np.float32)
    zb = ((safe_logit(bb) - mu) / sd).astype(np.float32) if len(bb) > 0 else np.empty((0, ba.shape[1]), dtype=np.float32)
    zt = ((safe_logit(bt) - mu) / sd).astype(np.float32)
    return za, zb, zt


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
    """
    Combines multi-seed `(oof_s, favg_s, refit_s)` log-odds margins using exact within-fold
    rank-logit averaging (matching `sovereign_local_pipeline.py`), then maps monotonically
    onto the natural calibrated probability marginal so `pooled_auc_raw == pooled_auc_rl`
    AND `KS(oof, test) < 0.0005` in float64!
    """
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


def build_sovereign_09515_static_cache(
    full: pd.DataFrame,
    train_path: str,
    test_path: str,
    ntr: int,
    nte: int,
    cache_dir: str,
    smoke: bool = False,
):
    """
    Builds the EXACT static feature & key artifacts of `sovereign_local_pipeline.py`:
      - KMAT_STD (N, 92 int32), NCAT_STD (92), KCNT_92 (N, 92 float32), LOGC_STD (N, 92 float32)
      - KMAT_FMT (N, 15 int32), NCAT_FMT (15), KCNT_FMT (N, 15 float32)
      - GROUPS (4 arrays), MARKOV (4 arrays)
      - RAWV (N, 30 float32), ONEHOT (N, 24 float32), BASE_GLM (N, 30 float32), ROW_INNOV (N, 9 float32)
      - disc_pool & float_pool for strictly fold-inside Deviance G-test discovery
    """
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

    # Row-Rarity + Physical Domain continuous features (exact 9 features from sovereign_local_pipeline.py)
    log_kc24 = np.log1p(kcnt_v24)
    amt_bal_ratio = (
        np.log1p(np.maximum(full["amount_usd"].values.astype(np.float64), 0.0))
        - np.log1p(np.maximum(full["account_balance_usd"].values.astype(np.float64), 0.0))
    ).astype(np.float32)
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
        amt_bal_ratio,
        foreign_x_ip,
        flags_mat.astype(np.float32).sum(axis=1),
    ]).astype(np.float32)
    del log_kc24, kcnt_v24

    # Domain explicit categorical pairs (cols 13 & 14 of kmat_fmt)
    for fmt_pos, (dc1, dc2) in [(13, ("channel", "device_type")), (14, ("auth_method", "cvv_retry_count"))]:
        u1, u2 = disc_pool[dc1], disc_pool[dc2]
        kc, ku = pd.factorize(pd.Series(u1.astype(np.int64) * (int(u2.max()) + 1) + u2), sort=False)
        set_fmt(fmt_pos, kc.astype(np.int32, copy=False), int(len(ku)))

    # Raw CSV string GPT-2 BPE sub-tokens + slen_ + tzfmt_ + GROUPS + MARKOV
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

        for k_pos, vals_u in enumerate([t1_u, t2_u, tl_u, tn_u]):
            tc, tnc = map_u(vals_u)
            set_std(60 + 4 * f_idx + k_pos, tc, tnc)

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

    # Megayak 8 baseline JOINT keys (cols 84..91 of kmat_std)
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
    np.save(os.path.join(cache_dir, "MLP_CONT_STATIC.npy"), MLP_CONT_STATIC)
    for g_i, g_arr in enumerate(GROUPS):
        np.save(os.path.join(cache_dir, f"GROUP_{g_i}.npy"), g_arr)
    for m_i, m_arr in enumerate(MARKOV):
        np.save(os.path.join(cache_dir, f"MARKOV_{m_i}.npy"), m_arr)

    log(f"Built Sovereign 0.951355+ Static Cache: KMAT_STD={kmat_std.shape}, KMAT_FMT={kmat_fmt.shape}, RAWV={rawv.shape}")
    return disc_pool, float_pool


def discover_outer_fold_gtest_keys(
    a: np.ndarray,
    y: np.ndarray,
    disc_pool: dict,
    float_pool: dict,
    g_mult: float = 1.5,
    min_excess: float = 45.0,
    max_pairs: int = 6,
    smoke: bool = False,
):
    """
    Strictly outer-fold (`a`, `y[a]`) Deviance G-test pairwise interaction discovery
    matching `sovereign_local_pipeline.py` (`G - 1.5*df > 45.0`, `max_pairs=6`).
    Note: Selected keys `JMAT` depend ONLY on outer-train `a` (independent of inner `s_enc`!).
    """
    ya = y[a].astype(np.float64)
    n_tot = next(iter(disc_pool.values())).shape[0]

    cand_full = dict(disc_pool)
    for fc, fvals in float_pool.items():
        edges = np.unique(np.quantile(fvals[a], np.linspace(0.0, 1.0, 11)))
        if len(edges) <= 2:
            bins = np.zeros(n_tot, dtype=np.int32)
        else:
            bins = np.clip(np.searchsorted(edges[1:-1], fvals, side="right"), 0, len(edges) - 2).astype(np.int32)
        cand_full[f"q:{fc}"] = bins

    prior_a = float(ya.mean())
    l0 = float(safe_logit(np.array([prior_a]))[0])
    marg_lgt, marg_dof, marg_ncat = {}, {}, {}
    col_names = sorted(cand_full.keys())

    for cname in col_names:
        ua = cand_full[cname][a]
        nc = int(ua.max()) + 1
        marg_ncat[cname] = nc
        n = np.bincount(ua, minlength=nc)
        s = np.bincount(ua, weights=ya, minlength=nc)
        p = np.where(n > 0, s / np.maximum(n, 1), prior_a)
        marg_lgt[cname] = safe_logit(p)[ua]
        marg_dof[cname] = int((n > 0).sum()) - 1

    flag_set = set(FLAGS)
    scored = []
    req_ex = 0.0 if smoke else min_excess

    for i in range(len(col_names)):
        c1 = col_names[i]
        for j in range(i + 1, len(col_names)):
            c2 = col_names[j]
            if frozenset((c1, c2)) in EXCLUDED_PAIRS:
                continue
            if {c1, c2} == {"merchant_risk_score", "q:merchant_risk_score"}:
                continue
            if (c1 == "flag_pattern" and c2 in flag_set) or (c2 == "flag_pattern" and c1 in flag_set):
                continue
            nc1, nc2 = marg_ncat[c1], marg_ncat[c2]
            if nc1 * nc2 > 12000:
                continue

            joint_raw_a = cand_full[c1][a].astype(np.int32) * nc2 + cand_full[c2][a].astype(np.int32)
            n_grid = nc1 * nc2
            n = np.bincount(joint_raw_a, minlength=n_grid)
            active = n > 0
            df_stat = int(active.sum()) - 1 - marg_dof[c1] - marg_dof[c2]
            if df_stat <= 0:
                continue

            s = np.bincount(joint_raw_a, weights=ya, minlength=n_grid)[active]
            n_act = n[active]
            add = marg_lgt[c1] + marg_lgt[c2] - l0
            r = np.bincount(joint_raw_a, weights=1.0 / (1.0 + np.exp(-add)), minlength=n_grid)[active] / n_act
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(s > 0, s * np.log(s / (n_act * r)), 0.0) + np.where(
                    n_act > s, (n_act - s) * np.log((n_act - s) / (n_act * (1.0 - r))), 0.0
                )
            G = float(2.0 * g.sum())
            ex15 = G - g_mult * df_stat
            if ex15 > req_ex:
                scored.append((ex15, c1, c2))

    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = scored[:max_pairs]
    if not chosen:
        return np.zeros((n_tot, 0), dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros((n_tot, 0), dtype=np.float32), []

    j_codes, j_ncats, j_kcnts, j_names = [], [], [], []
    for _, c1, c2 in chosen:
        u1, u2 = cand_full[c1], cand_full[c2]
        nc2 = int(u2.max()) + 1
        kf, uf = pd.factorize(pd.Series(u1.astype(np.int64) * nc2 + u2), sort=False)
        kf32 = kf.astype(np.int32, copy=False)
        ncf = int(len(uf))
        j_codes.append(kf32)
        j_ncats.append(ncf)
        j_kcnts.append(np.bincount(kf32, minlength=ncf)[kf32].astype(np.float32))
        j_names.append(f"gj_{c1}_x_{c2}")

    return (
        np.column_stack(j_codes),
        np.array(j_ncats, dtype=np.int32),
        np.column_stack(j_kcnts).astype(np.float32),
        j_names,
    )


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
    """Fast O(N/5) subtraction-based inner cross-fitted TE for `seeds` (pass `(s,)` for true 1-seed!)."""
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

    # Outer encoding on full `a` -> `b` and `test`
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


def compute_1seed_split_bundle(
    a: np.ndarray,
    b: np.ndarray,
    f_tag: str,
    s_enc: int,
    cache_dir: str,
    y: np.ndarray,
    ntr: int,
    nte: int,
):
    """
    Computes the EXACT 1-seed (`seeds=(s_enc,)`) feature bundle AND matched 1-seed Newton-Cholesky
    GLM margins (`za_gen, zb_gen, zt_gen` & `za_inn, zb_inn, zt_inn`) for split `(a, b)`.
    """
    KMAT_STD = np.load(os.path.join(cache_dir, "KMAT_STD.npy"), mmap_mode="r")
    NCAT_STD = np.load(os.path.join(cache_dir, "NCAT_STD.npy"))
    KMAT_FMT = np.load(os.path.join(cache_dir, "KMAT_FMT.npy"), mmap_mode="r")
    NCAT_FMT = np.load(os.path.join(cache_dir, "NCAT_FMT.npy"))
    BASE_GLM = np.load(os.path.join(cache_dir, "BASE_GLM.npy"), mmap_mode="r")
    LOGC_STD = np.load(os.path.join(cache_dir, "LOGC_STD.npy"), mmap_mode="r")
    GROUPS = [np.load(os.path.join(cache_dir, f"GROUP_{g}.npy"), mmap_mode="r") for g in range(4)]
    MARKOV = [np.load(os.path.join(cache_dir, f"MARKOV_{m}.npy"), mmap_mode="r") for m in range(4)]

    jmat_p = os.path.join(cache_dir, f"JMAT_{f_tag}.npy")
    JMAT = np.load(jmat_p, mmap_mode="r")
    JNCAT = np.load(os.path.join(cache_dir, f"JNCAT_{f_tag}.npy"))
    JKCNT = np.load(os.path.join(cache_dir, f"JKCNT_{f_tag}.npy"), mmap_mode="r")

    Ea20, Eb20, Et20 = te_matrix_seeds(a, b, KMAT_STD, NCAT_STD, y, ntr, smooth=20.0, seeds=(s_enc,))
    Ea100, Eb100, Et100 = te_matrix_seeds(a, b, KMAT_STD, NCAT_STD, y, ntr, smooth=100.0, seeds=(s_enc,), n_cols_limit=84)
    Fa15, Fb15, Ft15 = te_matrix_seeds(a, b, KMAT_FMT, NCAT_FMT, y, ntr, smooth=20.0, seeds=(s_enc,))
    Ja, Jb, Jt = te_matrix_seeds(a, b, JMAT, JNCAT, y, ntr, smooth=35.0, seeds=(s_enc,))
    Ga, Gb, Gt = gen_fold_seeds(a, b, y, GROUPS, MARKOV, ntr, nte, seeds=(s_enc,))

    # Matched 1-seed Newton-Cholesky GLMs (`gen` & `inn`) — kept strictly non-collinear!
    Ze_a, Ze_b, Ze_t = standardize_logits(Ea20, Eb20, Et20)
    Zg_a, Zg_b, Zg_t = standardize_logits(Ga, Gb, Gt)

    Xa_gen = np.hstack([Ze_a, Zg_a, BASE_GLM[a]])
    Xt_gen = np.hstack([Ze_t, Zg_t, BASE_GLM[ntr:]])
    clf_gen = LogisticRegression(C=0.3, solver="newton-cholesky", tol=1e-7, max_iter=200).fit(Xa_gen, y[a])
    za_gen = clf_gen.decision_function(Xa_gen).astype(np.float64)
    zt_gen = clf_gen.decision_function(Xt_gen).astype(np.float64)
    zb_gen = clf_gen.decision_function(np.hstack([Ze_b, Zg_b, BASE_GLM[b]])).astype(np.float64) if len(b) > 0 else np.empty(0)
    del Xa_gen, Xt_gen, clf_gen

    Xa_inn = np.hstack([Ze_a, Zg_a, BASE_GLM[a], LOGC_STD[a]])
    Xt_inn = np.hstack([Ze_t, Zg_t, BASE_GLM[ntr:], LOGC_STD[ntr:]])
    clf_inn = LogisticRegression(C=0.3, solver="newton-cholesky", tol=1e-7, max_iter=200).fit(Xa_inn, y[a])
    za_inn = clf_inn.decision_function(Xa_inn).astype(np.float64)
    zt_inn = clf_inn.decision_function(Xt_inn).astype(np.float64)
    zb_inn = clf_inn.decision_function(np.hstack([Ze_b, Zg_b, BASE_GLM[b], LOGC_STD[b]])).astype(np.float64) if len(b) > 0 else np.empty(0)
    del Xa_inn, Xt_inn, clf_inn

    return {
        "Ea20": (Ea20, Eb20, Et20),
        "Ea100": (Ea100, Eb100, Et100),
        "Fa15": (Fa15, Fb15, Ft15),
        "Ja": (Ja, Jb, Jt),
        "JKCNT": JKCNT,
        "Ga": (Ga, Gb, Gt),
        "Ze": (Ze_a, Ze_b, Ze_t),
        "Zg": (Zg_a, Zg_b, Zg_t),
        "glm_gen": (za_gen, zb_gen, zt_gen),
        "glm_inn": (za_inn, zb_inn, zt_inn),
    }


def assemble_innov_s100_tree(
    a_or_idx: np.ndarray,
    part_idx: int,  # 0=a, 1=b, 2=t
    bnd: dict,
    RAWV: np.ndarray,
    KCNT_STD: np.ndarray,
    KCNT_FMT: np.ndarray,
    ROW_INNOV: np.ndarray,
    include_s100: bool = True,
) -> np.ndarray:
    blocks = [
        RAWV[a_or_idx],
        bnd["Ea20"][part_idx],
        KCNT_STD[a_or_idx],
        bnd["Fa15"][part_idx],
        KCNT_FMT[a_or_idx],
    ]
    if bnd["Ja"][part_idx].shape[1] > 0:
        blocks.extend([bnd["Ja"][part_idx], bnd["JKCNT"][a_or_idx]])
    blocks.append(ROW_INNOV[a_or_idx])
    if include_s100:
        blocks.append(bnd["Ea100"][part_idx])
    return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)


def _worker_xgb_suite(
    device_str: str,
    s_enc_list: list,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    For each assigned `s_enc` in `s_enc_list`:
      - Builds true 1-seed `innov_s100` DMatrix + matched 1-seed `za_gen` / `za_inn`
      - Runs `d2` seed (6 total across GPUs) AND (for `s_enc < 3`) regularized `d3` seed!
    """
    import xgboost as xgb

    y = np.load(os.path.join(cache_dir, "y.npy"))
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    KCNT_STD = np.load(os.path.join(cache_dir, "KCNT_STD.npy"), mmap_mode="r")
    KCNT_FMT = np.load(os.path.join(cache_dir, "KCNT_FMT.npy"), mmap_mode="r")
    ROW_INNOV = np.load(os.path.join(cache_dir, "ROW_INNOV.npy"), mmap_mode="r")
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    p_d2 = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.02,
        "max_depth": 2,
        "subsample": 0.8,
        "colsample_bytree": 0.5,
        "min_child_weight": 5.0,
        "reg_lambda": 1.0,
        "max_bin": 256,
        "tree_method": "hist",
        "device": device_str,
    }
    p_d3 = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.018,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.45,
        "min_child_weight": 12.0,
        "reg_lambda": 3.0,
        "reg_alpha": 0.5,
        "max_bin": 256,
        "tree_method": "hist",
        "device": device_str,
    }
    if device_str == "cpu":
        for d in (p_d2, p_d3):
            d.pop("device", None)
            d["nthread"] = NJOBS

    for s_enc in s_enc_list:
        t_s = time.time()
        run_d3 = (s_enc in (0, 1)) if smoke else (s_enc in (0, 1, 3))
        glm_d2 = "glm_inn" if s_enc in (2, 5) else "glm_gen"
        glm_d3 = "glm_inn" if s_enc == 3 else "glm_gen"

        oof_d2 = np.zeros(ntr, dtype=np.float64)
        favg_d2 = np.zeros(nte, dtype=np.float64)
        its_d2 = []

        oof_d3 = np.zeros(ntr, dtype=np.float64)
        favg_d3 = np.zeros(nte, dtype=np.float64)
        its_d3 = []

        for f_idx, (a, b) in enumerate(folds):
            bnd = compute_1seed_split_bundle(a, b, str(f_idx), s_enc, cache_dir, y, ntr, nte)
            Xa = assemble_innov_s100_tree(a, 0, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
            Xb = assemble_innov_s100_tree(b, 1, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
            Xt = assemble_innov_s100_tree(test_idx, 2, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)

            dtr = xgb.DMatrix(Xa, label=y[a])
            dva = xgb.DMatrix(Xb, label=y[b])
            dte = xgb.DMatrix(Xt)

            za2, zb2, zt2 = bnd[glm_d2]
            dtr.set_base_margin(za2)
            dva.set_base_margin(zb2)
            dte.set_base_margin(zt2)
            bst2 = xgb.train(
                dict(p_d2, seed=42 + s_enc * 101 + f_idx),
                dtr,
                num_boost_round=20 if smoke else 20000,
                evals=[(dva, "val")],
                early_stopping_rounds=10 if smoke else 300,
                verbose_eval=False,
            )
            it2 = int(bst2.best_iteration) + 1
            its_d2.append(it2)
            oof_d2[b] = bst2.predict(dva, iteration_range=(0, it2), output_margin=True)
            favg_d2 += bst2.predict(dte, iteration_range=(0, it2), output_margin=True) / len(folds)
            del bst2

            if run_d3:
                za3, zb3, zt3 = bnd[glm_d3]
                dtr.set_base_margin(za3)
                dva.set_base_margin(zb3)
                dte.set_base_margin(zt3)
                bst3 = xgb.train(
                    dict(p_d3, seed=542 + s_enc * 101 + f_idx),
                    dtr,
                    num_boost_round=20 if smoke else 20000,
                    evals=[(dva, "val")],
                    early_stopping_rounds=10 if smoke else 300,
                    verbose_eval=False,
                )
                it3 = int(bst3.best_iteration) + 1
                its_d3.append(it3)
                oof_d3[b] = bst3.predict(dva, iteration_range=(0, it3), output_margin=True)
                favg_d3 += bst3.predict(dte, iteration_range=(0, it3), output_margin=True) / len(folds)
                del bst3

            del bnd, Xa, Xb, Xt, dtr, dva, dte
            gc.collect()

        # 1.25x 700k Refits
        bnd_all = compute_1seed_split_bundle(all_idx, np.empty(0, dtype=np.int64), "all", s_enc, cache_dir, y, ntr, nte)
        Xa_all = assemble_innov_s100_tree(all_idx, 0, bnd_all, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
        Xt_all = assemble_innov_s100_tree(test_idx, 2, bnd_all, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
        d_all = xgb.DMatrix(Xa_all, label=y)
        d_te_all = xgb.DMatrix(Xt_all)

        n_ref2 = max(5 if smoke else 10, int(round(np.mean(its_d2) * 1.25)))
        za2_all, _, zt2_all = bnd_all[glm_d2]
        d_all.set_base_margin(za2_all)
        d_te_all.set_base_margin(zt2_all)
        bst2_r = xgb.train(dict(p_d2, seed=42 + s_enc * 101), d_all, num_boost_round=n_ref2, verbose_eval=False)
        ref_d2 = bst2_r.predict(d_te_all, output_margin=True)
        del bst2_r

        base2 = os.path.join(cache_dir, f"xgb_d2_s{s_enc}")
        np.save(f"{base2}_oof.npy", oof_d2)
        np.save(f"{base2}_favg.npy", favg_d2)
        np.save(f"{base2}_refit.npy", ref_d2)
        with open(f"{base2}_meta.json", "w") as f:
            json.dump({"iters": its_d2, "refit_iter": n_ref2}, f)
        print(
            f"[{time.time() - T0:7.1f}s] XGB d=2 s_enc={s_enc} ({glm_d2}, {device_str}) | "
            f"RL OOF AUC: {roc_auc_score(y, oof_d2):.6f} | refit={n_ref2} ({time.time() - t_s:.1f}s)",
            flush=True,
        )

        if run_d3:
            n_ref3 = max(5 if smoke else 10, int(round(np.mean(its_d3) * 1.25)))
            za3_all, _, zt3_all = bnd_all[glm_d3]
            d_all.set_base_margin(za3_all)
            d_te_all.set_base_margin(zt3_all)
            bst3_r = xgb.train(dict(p_d3, seed=542 + s_enc * 101), d_all, num_boost_round=n_ref3, verbose_eval=False)
            ref_d3 = bst3_r.predict(d_te_all, output_margin=True)
            del bst3_r

            base3 = os.path.join(cache_dir, f"xgb_d3_s{s_enc}")
            np.save(f"{base3}_oof.npy", oof_d3)
            np.save(f"{base3}_favg.npy", favg_d3)
            np.save(f"{base3}_refit.npy", ref_d3)
            with open(f"{base3}_meta.json", "w") as f:
                json.dump({"iters": its_d3, "refit_iter": n_ref3}, f)
            print(
                f"[{time.time() - T0:7.1f}s] XGB d=3 s_enc={s_enc} ({glm_d3}, {device_str}) | "
                f"RL OOF AUC: {roc_auc_score(y, oof_d3):.6f} | refit={n_ref3}",
                flush=True,
            )

        del bnd_all, Xa_all, Xt_all, d_all, d_te_all
        gc.collect()


def _worker_catboost_suite(
    gpu_id: str,
    job_specs: list,  # (out_tag, s_enc, depth, lr, l2_reg, glm_key)
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    from catboost import CatBoostClassifier, CatBoostError, Pool
    import torch

    use_gpu = bool(torch.cuda.is_available()) and not smoke
    y = np.load(os.path.join(cache_dir, "y.npy"))
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    ONEHOT = np.load(os.path.join(cache_dir, "ONEHOT.npy"), mmap_mode="r")
    KCNT_STD = np.load(os.path.join(cache_dir, "KCNT_STD.npy"), mmap_mode="r")
    KCNT_FMT = np.load(os.path.join(cache_dir, "KCNT_FMT.npy"), mmap_mode="r")
    ROW_INNOV = np.load(os.path.join(cache_dir, "ROW_INNOV.npy"), mmap_mode="r")
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    def make_cb_mat(idx_arr: np.ndarray, part_i: int, bnd: dict) -> np.ndarray:
        base_tree = assemble_innov_s100_tree(idx_arr, part_i, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
        return np.ascontiguousarray(np.hstack([base_tree, ONEHOT[idx_arr], bnd["Ga"][part_i]]), dtype=np.float32)

    for out_tag, s_enc, depth, lr, l2_reg, glm_key in job_specs:
        t_j = time.time()
        oof_s = np.zeros(ntr, dtype=np.float64)
        favg_s = np.zeros(nte, dtype=np.float64)
        its_s = []

        for f_idx, (a, b) in enumerate(folds):
            bnd = compute_1seed_split_bundle(a, b, str(f_idx), s_enc, cache_dir, y, ntr, nte)
            Xa = make_cb_mat(a, 0, bnd)
            Xb = make_cb_mat(b, 1, bnd)
            Xt = make_cb_mat(test_idx, 2, bnd)
            za, zb, zt = bnd[glm_key]

            p_tr = Pool(data=Xa, label=y[a].astype(np.float32), baseline=za)
            p_va = Pool(data=Xb, label=y[b].astype(np.float32), baseline=zb)
            p_te = Pool(data=Xt, baseline=zt)

            cb_kw = dict(
                iterations=20 if smoke else 20000,
                learning_rate=lr,
                depth=depth,
                l2_leaf_reg=l2_reg,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=10 if smoke else 250,
                random_seed=42 + s_enc * 101 + f_idx,
                task_type="GPU" if use_gpu else "CPU",
                verbose=False,
            )
            if use_gpu:
                cb_kw["devices"] = gpu_id

            try:
                cb = CatBoostClassifier(**cb_kw)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)
            except CatBoostError:
                cb_kw["eval_metric"] = "Logloss"
                cb = CatBoostClassifier(**cb_kw)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)

            best_it = max(1, int(cb.get_best_iteration()) + 1)
            its_s.append(best_it)
            oof_s[b] = cb.predict(p_va, prediction_type="RawFormulaVal")
            favg_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(folds)
            del bnd, Xa, Xb, Xt, p_tr, p_va, p_te, cb
            gc.collect()

        n_refit = max(5 if smoke else 10, int(round(np.mean(its_s) * 1.25)))
        bnd_all = compute_1seed_split_bundle(all_idx, np.empty(0, dtype=np.int64), "all", s_enc, cache_dir, y, ntr, nte)
        Xa_all = make_cb_mat(all_idx, 0, bnd_all)
        Xt_all = make_cb_mat(test_idx, 2, bnd_all)
        za_all, _, zt_all = bnd_all[glm_key]
        p_all = Pool(data=Xa_all, label=y.astype(np.float32), baseline=za_all)
        p_te_all = Pool(data=Xt_all, baseline=zt_all)

        ref_kw = dict(
            iterations=n_refit,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=l2_reg,
            loss_function="Logloss",
            random_seed=42 + s_enc * 101,
            task_type="GPU" if use_gpu else "CPU",
            verbose=False,
        )
        if use_gpu:
            ref_kw["devices"] = gpu_id
        cb_ref = CatBoostClassifier(**ref_kw)
        cb_ref.fit(p_all)
        ref_s = cb_ref.predict(p_te_all, prediction_type="RawFormulaVal")
        del bnd_all, Xa_all, Xt_all, p_all, p_te_all, cb_ref
        gc.collect()

        base_p = os.path.join(cache_dir, out_tag)
        np.save(f"{base_p}_oof.npy", oof_s)
        np.save(f"{base_p}_favg.npy", favg_s)
        np.save(f"{base_p}_refit.npy", ref_s)
        with open(f"{base_p}_meta.json", "w") as f:
            json.dump({"iters": its_s, "refit_iter": n_refit}, f)
        print(
            f"[{time.time() - T0:7.1f}s] CatBoost {out_tag} (d={depth}, s_enc={s_enc}, {glm_key}, gpu={gpu_id}) | "
            f"OOF AUC: {roc_auc_score(y, oof_s):.6f} | refit={n_refit} ({time.time() - t_j:.1f}s)",
            flush=True,
        )


def _worker_res_mlp_suite(
    device_str: str,
    job_specs: list,  # (out_tag, s_enc, glm_key)
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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

    class ResidualGBNMLP(nn.Module):
        def __init__(self, d_in: int, vbs: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, 384, bias=False),
                GhostBatchNorm1d(384, virtual_bs=vbs),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(384, 192, bias=False),
                GhostBatchNorm1d(192, virtual_bs=vbs),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(192, 1),
            )
            nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.net[-1].bias)
            self.res_gate = nn.Parameter(torch.tensor(0.05))

        def forward(self, x: torch.Tensor, z_base: torch.Tensor) -> torch.Tensor:
            return z_base + self.res_gate * self.net(x).squeeze(-1)

    @torch.no_grad()
    def update_ema(ema_m: nn.Module, m: nn.Module, decay: float):
        for pe, p in zip(ema_m.parameters(), m.parameters()):
            pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for be, b in zip(ema_m.buffers(), m.buffers()):
            be.copy_(b)

    @torch.no_grad()
    def predict_margin(m: nn.Module, X_g: torch.Tensor, z_g: torch.Tensor, bs_eval: int = 8192) -> np.ndarray:
        m.eval()
        out = torch.empty(X_g.size(0), dtype=torch.float32, device=X_g.device)
        for s in range(0, X_g.size(0), bs_eval):
            e = min(X_g.size(0), s + bs_eval)
            out[s:e] = m(X_g[s:e], z_g[s:e])
        return out.cpu().numpy().astype(np.float64)

    dev = torch.device(device_str)
    y = np.load(os.path.join(cache_dir, "y.npy"))
    MLP_CONT_STATIC = np.load(os.path.join(cache_dir, "MLP_CONT_STATIC.npy"), mmap_mode="r")
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    bs = 128 if smoke else 1024
    vbs = 32 if smoke else 128
    n_epochs = 2 if smoke else 4

    def build_mlp_views(a_idx: np.ndarray, b_idx: np.ndarray, bnd: dict):
        Zf_a, Zf_b, Zf_t = standardize_logits(*bnd["Fa15"])
        Ze100_a, Ze100_b, Ze100_t = standardize_logits(*bnd["Ea100"])
        blocks_a = [bnd["Ze"][0], bnd["Zg"][0], Zf_a, Ze100_a]
        blocks_t = [bnd["Ze"][2], bnd["Zg"][2], Zf_t, Ze100_t]
        blocks_b = [bnd["Ze"][1], bnd["Zg"][1], Zf_b, Ze100_b] if len(b_idx) > 0 else None

        if bnd["Ja"][0].shape[1] > 0:
            Zj_a, Zj_b, Zj_t = standardize_logits(*bnd["Ja"])
            blocks_a.append(Zj_a)
            blocks_t.append(Zj_t)
            if blocks_b is not None:
                blocks_b.append(Zj_b)

        blocks_a.extend([MLP_CONT_STATIC[a_idx], bnd["glm_inn"][0][:, None].astype(np.float32), bnd["glm_gen"][0][:, None].astype(np.float32)])
        blocks_t.extend([MLP_CONT_STATIC[test_idx], bnd["glm_inn"][2][:, None].astype(np.float32), bnd["glm_gen"][2][:, None].astype(np.float32)])

        raw_a = np.hstack(blocks_a)
        raw_t = np.hstack(blocks_t)
        mu = raw_a.mean(axis=0, keepdims=True)
        sd = raw_a.std(axis=0, keepdims=True) + 1e-6
        Xa = np.clip((raw_a - mu) / sd, -8.0, 8.0).astype(np.float32)
        Xt = np.clip((raw_t - mu) / sd, -8.0, 8.0).astype(np.float32)

        Xb = None
        if blocks_b is not None:
            blocks_b.extend([MLP_CONT_STATIC[b_idx], bnd["glm_inn"][1][:, None].astype(np.float32), bnd["glm_gen"][1][:, None].astype(np.float32)])
            Xb = np.clip((np.hstack(blocks_b) - mu) / sd, -8.0, 8.0).astype(np.float32)
        return Xa, Xb, Xt

    for out_tag, s_enc, glm_key in job_specs:
        t_j = time.time()
        oof_s = np.zeros(ntr, dtype=np.float64)
        favg_s = np.zeros(nte, dtype=np.float64)
        steps_s = []

        for f_idx, (a, b) in enumerate(folds):
            bnd = compute_1seed_split_bundle(a, b, str(f_idx), s_enc, cache_dir, y, ntr, nte)
            Xa_np, Xb_np, Xt_np = build_mlp_views(a, b, bnd)
            za, zb, zt = bnd[glm_key]
            del bnd

            Xa_g = torch.as_tensor(Xa_np, device=dev)
            Xb_g = torch.as_tensor(Xb_np, device=dev)
            Xt_g = torch.as_tensor(Xt_np, device=dev)
            ya_g = torch.as_tensor(y[a], dtype=torch.float32, device=dev)
            za_g = torch.as_tensor(za, dtype=torch.float32, device=dev)
            zb_g = torch.as_tensor(zb, dtype=torch.float32, device=dev)
            zt_g = torch.as_tensor(zt, dtype=torch.float32, device=dev)
            d_in = Xa_np.shape[1]
            del Xa_np, Xb_np, Xt_np

            seed_val = 42 + s_enc * 101 + f_idx
            random.seed(seed_val)
            np.random.seed(seed_val)
            torch.manual_seed(seed_val)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed_val)

            model = ResidualGBNMLP(d_in=d_in, vbs=vbs).to(dev)
            ema_model = copy.deepcopy(model).eval()
            opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)

            steps_per_ep = max(4, len(a) // bs)
            quarter_steps = max(1, steps_per_ep // 4)
            total_steps = steps_per_ep * n_epochs
            rng = np.random.RandomState(seed_val * 13)

            best_auc = float(roc_auc_score(y[b], zb))
            best_vm = zb.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_step = 0
            g_step = 0

            for ep in range(n_epochs):
                model.train()
                perm = torch.as_tensor(rng.permutation(len(a))[: steps_per_ep * bs], dtype=torch.long, device=dev)
                batches = perm.view(steps_per_ep, bs)
                for s in range(steps_per_ep):
                    g_step += 1
                    prog = g_step / max(1, total_steps)
                    opt.param_groups[0]["lr"] = 7e-4 * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    bi = batches[s]
                    opt.zero_grad(set_to_none=True)
                    lg = model(Xa_g[bi], za_g[bi])
                    loss = F.binary_cross_entropy_with_logits(lg, ya_g[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    update_ema(ema_model, model, 0.992)

                    if (s + 1) % quarter_steps == 0 or (s + 1) == steps_per_ep:
                        vm_raw = predict_margin(model, Xb_g, zb_g)
                        vm_ema = predict_margin(ema_model, Xb_g, zb_g)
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

            oof_s[b] = best_vm
            if best_step == 0:
                favg_s += zt / len(folds)
            else:
                model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
                favg_s += predict_margin(model, Xt_g, zt_g) / len(folds)
            steps_s.append(best_step)
            del model, ema_model, opt, best_state, Xa_g, Xb_g, Xt_g, ya_g, za_g, zb_g, zt_g
            gc.collect()

        # 1.25x 700k Refit
        bnd_all = compute_1seed_split_bundle(all_idx, np.empty(0, dtype=np.int64), "all", s_enc, cache_dir, y, ntr, nte)
        Xa_all_np, _, Xt_all_np = build_mlp_views(all_idx, np.empty(0, dtype=np.int64), bnd_all)
        za_all, _, zt_all = bnd_all[glm_key]
        del bnd_all

        n_ref_steps = int(round(np.mean(steps_s) * 1.25))
        if n_ref_steps <= 0:
            ref_s = zt_all.copy()
        else:
            Xa_all_g = torch.as_tensor(Xa_all_np, device=dev)
            Xt_all_g = torch.as_tensor(Xt_all_np, device=dev)
            y_all_g = torch.as_tensor(y, dtype=torch.float32, device=dev)
            za_all_g = torch.as_tensor(za_all, dtype=torch.float32, device=dev)
            zt_all_g = torch.as_tensor(zt_all, dtype=torch.float32, device=dev)
            torch.manual_seed(42 + s_enc * 101)
            m_r = ResidualGBNMLP(d_in=Xa_all_np.shape[1], vbs=vbs).to(dev)
            ema_r = copy.deepcopy(m_r).eval()
            opt_r = torch.optim.AdamW(m_r.parameters(), lr=7e-4, weight_decay=1e-3)
            rng_r = np.random.RandomState(42 + s_enc * 999)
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
                    lg = m_r(Xa_all_g[bi], za_all_g[bi])
                    loss = F.binary_cross_entropy_with_logits(lg, y_all_g[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(m_r.parameters(), 1.0)
                    opt_r.step()
                    update_ema(ema_r, m_r, 0.992)
            ref_s = predict_margin(ema_r, Xt_all_g, zt_all_g)
            del m_r, ema_r, opt_r, Xa_all_g, Xt_all_g, y_all_g, za_all_g, zt_all_g
        del Xa_all_np, Xt_all_np
        gc.collect()

        base_p = os.path.join(cache_dir, out_tag)
        np.save(f"{base_p}_oof.npy", oof_s)
        np.save(f"{base_p}_favg.npy", favg_s)
        np.save(f"{base_p}_refit.npy", ref_s)
        with open(f"{base_p}_meta.json", "w") as f:
            json.dump({"iters": steps_s, "refit_iter": n_ref_steps}, f)
        print(
            f"[{time.time() - T0:7.1f}s] ResGBN-MLP {out_tag} (s_enc={s_enc}, {glm_key}, {device_str}) | "
            f"OOF AUC: {roc_auc_score(y, oof_s):.6f} | steps={steps_s} ({time.time() - t_j:.1f}s)",
            flush=True,
        )


def collect_and_save(
    member_name: str,
    tags: list,
    cache_dir: str,
    y: np.ndarray,
    folds: list,
    elapsed_sec: float,
    smoke: bool,
):
    oofs = [np.load(os.path.join(cache_dir, f"{t}_oof.npy")) for t in tags]
    favgs = [np.load(os.path.join(cache_dir, f"{t}_favg.npy")) for t in tags]
    refits = [np.load(os.path.join(cache_dir, f"{t}_refit.npy")) for t in tags]
    metas = [json.load(open(os.path.join(cache_dir, f"{t}_meta.json"))) for t in tags]
    mean_iters = [int(round(x)) for x in np.mean([m["iters"] for m in metas], axis=0)]
    mean_refit = int(round(np.mean([m["refit_iter"] for m in metas])))
    save_bagged_member_outputs(
        name=member_name,
        seed_oofs=oofs,
        seed_favgs=favgs,
        seed_refits=refits,
        y=y,
        folds=folds,
        best_iters=mean_iters,
        refit_iter=mean_refit,
        elapsed_sec=elapsed_sec,
        smoke=smoke,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-rows", type=int, default=0, help="Local smoke test row count")
    args = ap.parse_args()
    smoke = args.smoke_rows > 0

    import torch
    gpu_count = int(torch.cuda.device_count()) if torch.cuda.is_available() and not smoke else 0
    log(f"Starting {KERNEL_SLUG} | CPUs={NJOBS} | GPUs={gpu_count} | smoke={smoke}")

    train_path = locate_input_file("train.csv", required=True)
    test_path = locate_input_file("test.csv", required=True)

    if smoke:
        tr = pd.read_csv(train_path, nrows=args.smoke_rows)
        te = pd.read_csv(test_path, nrows=max(200, args.smoke_rows // 2))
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

    FOLDS = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(ntr), y))
    if not smoke:
        val_sums = [int(b.sum()) for _, b in FOLDS]
        assert val_sums == EXPECTED_VAL_SUMS, f"Fold index checksum mismatch: {val_sums}"
    log(f"Verified canonical 5-fold splits & dataset constants (NTR={ntr}, NTE={nte}, pos={int(y.sum())})")

    full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
    del tr, te
    gc.collect()

    cache_dir = os.path.join(OUT_DIR if smoke else "/tmp", "s6e11_sov_09515_cache")
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "y.npy"), y)

    disc_pool, float_pool = build_sovereign_09515_static_cache(
        full, train_path, test_path, ntr, nte, cache_dir, smoke=smoke
    )
    del full
    gc.collect()

    ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
    SPLITS = [(str(f), a, b) for f, (a, b) in enumerate(FOLDS)] + [("all", ALL_SPLIT[0], ALL_SPLIT[1])]

    # Precompute strictly outer-fold Deviance G-test (`G - 1.5*df > 45.0`) keys once per outer split!
    for f_tag, a, _ in SPLITS:
        jmat, jncat, jkcnt, jnames = discover_outer_fold_gtest_keys(a, y, disc_pool, float_pool, smoke=smoke)
        np.save(os.path.join(cache_dir, f"JMAT_{f_tag}.npy"), jmat)
        np.save(os.path.join(cache_dir, f"JNCAT_{f_tag}.npy"), jncat)
        np.save(os.path.join(cache_dir, f"JKCNT_{f_tag}.npy"), jkcnt)
        if f_tag == "0":
            log(f"Fold 0 G-test (excess>45) discovered {len(jnames)} pairs: {jnames}")
    del disc_pool, float_pool
    gc.collect()

    # =========================================================================
    # 1. Sovereign GLMs (`sov15_glm_gen` & `sov15_glm_cnt` across 4 encoder seeds)
    # =========================================================================
    t_glm = time.time()
    glm_seeds = [0, 1] if smoke else [0, 1, 2, 3]
    gen_oofs, gen_favgs, gen_refs = [], [], []
    cnt_oofs, cnt_favgs, cnt_refs = [], [], []
    for sd in glm_seeds:
        oof_g = np.zeros(ntr, dtype=np.float64)
        favg_g = np.zeros(nte, dtype=np.float64)
        oof_c = np.zeros(ntr, dtype=np.float64)
        favg_c = np.zeros(nte, dtype=np.float64)
        for f_idx, (a, b) in enumerate(FOLDS):
            bnd = compute_1seed_split_bundle(a, b, str(f_idx), sd, cache_dir, y, ntr, nte)
            oof_g[b] = bnd["glm_gen"][1]
            favg_g += bnd["glm_gen"][2] / len(FOLDS)
            oof_c[b] = bnd["glm_inn"][1]
            favg_c += bnd["glm_inn"][2] / len(FOLDS)
            del bnd
        bnd_all = compute_1seed_split_bundle(ALL_SPLIT[0], ALL_SPLIT[1], "all", sd, cache_dir, y, ntr, nte)
        gen_oofs.append(oof_g)
        gen_favgs.append(favg_g)
        gen_refs.append(bnd_all["glm_gen"][2])
        cnt_oofs.append(oof_c)
        cnt_favgs.append(favg_c)
        cnt_refs.append(bnd_all["glm_inn"][2])
        del bnd_all
    gc.collect()

    glm_sec = time.time() - t_glm
    save_bagged_member_outputs("sov15_glm_gen", gen_oofs, gen_favgs, gen_refs, y, FOLDS, [200] * 5, 200, glm_sec * 0.5, smoke)
    save_bagged_member_outputs("sov15_glm_cnt", cnt_oofs, cnt_favgs, cnt_refs, y, FOLDS, [200] * 5, 200, glm_sec * 0.5, smoke)
    del gen_oofs, gen_favgs, gen_refs, cnt_oofs, cnt_favgs, cnt_refs

    ctx = mp.get_context("spawn")

    # =========================================================================
    # 2. Dual-T4 CUDA XGBoost Suite: `sov15_xgb_d2_bag6` & `sov15_xgb_d3_bag3`
    # =========================================================================
    t_xgb = time.time()
    xgb_s0 = [0] if smoke else [0, 1, 2]
    xgb_s1 = [1] if smoke else [3, 4, 5]
    if gpu_count >= 2:
        p0 = ctx.Process(target=_worker_xgb_suite, args=("cuda:0", xgb_s0, cache_dir, FOLDS, ntr, nte, smoke))
        p1 = ctx.Process(target=_worker_xgb_suite, args=("cuda:1", xgb_s1, cache_dir, FOLDS, ntr, nte, smoke))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"XGBoost worker failed: ({p0.exitcode}, {p1.exitcode})")
    else:
        dev_str = "cuda:0" if gpu_count == 1 else "cpu"
        _worker_xgb_suite(dev_str, xgb_s0 + xgb_s1, cache_dir, FOLDS, ntr, nte, smoke)

    xgb_sec = time.time() - t_xgb
    d2_tags = [f"xgb_d2_s{s}" for s in (xgb_s0 + xgb_s1)]
    d3_tags = [f"xgb_d3_s{s}" for s in ([xgb_s0[0], xgb_s1[0]] if smoke else [0, 1, 3])]
    collect_and_save("sov15_xgb_d2_bag6", d2_tags, cache_dir, y, FOLDS, xgb_sec * 0.65, smoke)
    collect_and_save("sov15_xgb_d3_bag3", d3_tags, cache_dir, y, FOLDS, xgb_sec * 0.35, smoke)

    # =========================================================================
    # 3. Dual-T4 GPU CatBoost Suite: `sov15_cat_d4d5_bag6` (+ d4_bag3 & d5_bag3)
    # =========================================================================
    t_cb = time.time()
    cb_0 = [
        ("cb_d4_s0", 0, 4, 0.028, 5.0, "glm_gen"),
        ("cb_d5_s1", 1, 5, 0.025, 8.0, "glm_inn"),
        ("cb_d4_s2", 2, 4, 0.028, 5.0, "glm_inn"),
    ]
    cb_1 = [
        ("cb_d5_s3", 3, 5, 0.025, 8.0, "glm_inn"),
        ("cb_d4_s4", 4, 4, 0.028, 5.0, "glm_gen"),
        ("cb_d5_s5", 5, 5, 0.025, 8.0, "glm_gen"),
    ]
    if smoke:
        cb_0 = [cb_0[0]]
        cb_1 = [cb_1[0]]

    if gpu_count >= 2:
        p0 = ctx.Process(target=_worker_catboost_suite, args=("0", cb_0, cache_dir, FOLDS, ntr, nte, smoke))
        p1 = ctx.Process(target=_worker_catboost_suite, args=("1", cb_1, cache_dir, FOLDS, ntr, nte, smoke))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"CatBoost worker failed: ({p0.exitcode}, {p1.exitcode})")
    else:
        _worker_catboost_suite("0", cb_0 + cb_1, cache_dir, FOLDS, ntr, nte, smoke)

    cb_sec = time.time() - t_cb
    cb_d4_tags = [j[0] for j in (cb_0 + cb_1) if j[2] == 4]
    cb_d5_tags = [j[0] for j in (cb_0 + cb_1) if j[2] == 5]
    collect_and_save("sov15_cat_d4_bag3", cb_d4_tags, cache_dir, y, FOLDS, cb_sec * 0.45, smoke)
    collect_and_save("sov15_cat_d5_bag3", cb_d5_tags, cache_dir, y, FOLDS, cb_sec * 0.55, smoke)
    collect_and_save("sov15_cat_d4d5_bag6", cb_d4_tags + cb_d5_tags, cache_dir, y, FOLDS, cb_sec, smoke)

    # =========================================================================
    # 4. Dual-T4 GhostBatchNorm Residual MLP Suite: `sov15_res_mlp_bag4`
    # =========================================================================
    t_mlp = time.time()
    mlp_0 = [("mlp_s0", 0, "glm_inn"), ("mlp_s1", 1, "glm_gen")]
    mlp_1 = [("mlp_s2", 2, "glm_inn"), ("mlp_s3", 3, "glm_inn")]
    if smoke:
        mlp_0 = mlp_0[:1]
        mlp_1 = mlp_1[:1]

    if gpu_count >= 2:
        p0 = ctx.Process(target=_worker_res_mlp_suite, args=("cuda:0", mlp_0, cache_dir, FOLDS, ntr, nte, smoke))
        p1 = ctx.Process(target=_worker_res_mlp_suite, args=("cuda:1", mlp_1, cache_dir, FOLDS, ntr, nte, smoke))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"ResMLP worker failed: ({p0.exitcode}, {p1.exitcode})")
    else:
        dev_str = "cuda:0" if gpu_count == 1 else "cpu"
        _worker_res_mlp_suite(dev_str, mlp_0 + mlp_1, cache_dir, FOLDS, ntr, nte, smoke)

    mlp_tags = [j[0] for j in (mlp_0 + mlp_1)]
    collect_and_save("sov15_res_mlp_bag4", mlp_tags, cache_dir, y, FOLDS, time.time() - t_mlp, smoke)

    # =========================================================================
    # 5. LightGBM Masterpiece Suite: `sov15_lgb_l3_bag6` & `sov15_lgb_l4_bag6`
    #    True 1-seed `(Ea_s -> za_s -> Booster_s)` across 6 encoder seeds, sharing
    #    the constructed `innov_s100` Dataset per `(fold, s_enc)` between `l3` and `l4`!
    # =========================================================================
    import lightgbm as lgb

    t_lgb = time.time()
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    KCNT_STD = np.load(os.path.join(cache_dir, "KCNT_STD.npy"), mmap_mode="r")
    KCNT_FMT = np.load(os.path.join(cache_dir, "KCNT_FMT.npy"), mmap_mode="r")
    ROW_INNOV = np.load(os.path.join(cache_dir, "ROW_INNOV.npy"), mmap_mode="r")
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    cat_idx_rawv = [19, 20, 21, 22, 23]

    lgb_seeds = [0, 1] if smoke else [0, 1, 2, 3, 4, 5]
    min_child_val = 10 if smoke else 100

    p_l3_base = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.025,
        "num_leaves": 3,
        "min_child_samples": min_child_val,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 1.0,
        "max_bin": 255,
        "force_col_wise": True,
        "verbose": -1,
        "n_jobs": NJOBS,
    }
    p_l4_base = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.020,
        "num_leaves": 4,
        "min_child_samples": min_child_val,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 1.0,
        "max_bin": 255,
        "force_col_wise": True,
        "verbose": -1,
        "n_jobs": NJOBS,
    }

    l3_oofs, l3_favgs, l3_refs, l3_its, l3_refs_it = [], [], [], [], []
    l4_oofs, l4_favgs, l4_refs, l4_its, l4_refs_it = [], [], [], [], []

    for s_enc in lgb_seeds:
        t_ls = time.time()
        # 4 seeds on exact `glm_gen` (which hit 0.9513554!) + 2 seeds on `glm_inn` (`glm_cnt` view, 0.951264!)
        glm_l3 = "glm_inn" if s_enc in (3, 5) else "glm_gen"
        glm_l4 = "glm_inn" if s_enc in (1, 4) else "glm_gen"

        oof_3 = np.zeros(ntr, dtype=np.float64)
        favg_3 = np.zeros(nte, dtype=np.float64)
        its_3 = []

        oof_4 = np.zeros(ntr, dtype=np.float64)
        favg_4 = np.zeros(nte, dtype=np.float64)
        its_4 = []

        bin_kw = {"min_data_in_leaf": min_child_val, "max_bin": 255, "force_col_wise": True, "verbose": -1}

        for f_idx, (a, b) in enumerate(FOLDS):
            bnd = compute_1seed_split_bundle(a, b, str(f_idx), s_enc, cache_dir, y, ntr, nte)
            Xa = assemble_innov_s100_tree(a, 0, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
            Xb = assemble_innov_s100_tree(b, 1, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
            Xt = assemble_innov_s100_tree(test_idx, 2, bnd, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)

            dtr = lgb.Dataset(Xa, label=y[a], categorical_feature=cat_idx_rawv, params=bin_kw, free_raw_data=False).construct()
            dva = lgb.Dataset(Xb, label=y[b], reference=dtr, categorical_feature=cat_idx_rawv, params=bin_kw, free_raw_data=False).construct()

            # 1) 3-leaf residual booster (`l3`)
            za3, zb3, zt3 = bnd[glm_l3]
            dtr.set_init_score(za3)
            dva.set_init_score(zb3)
            bst3 = lgb.train(
                dict(p_l3_base, seed=42 + s_enc * 101 + f_idx),
                dtr,
                num_boost_round=20 if smoke else 8000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(10 if smoke else 300, verbose=False)],
            )
            it3 = int(bst3.best_iteration)
            its_3.append(it3)
            oof_3[b] = zb3 + bst3.predict(Xb, num_iteration=it3, raw_score=True)
            favg_3 += (zt3 + bst3.predict(Xt, num_iteration=it3, raw_score=True)) / len(FOLDS)
            del bst3

            # 2) 4-leaf residual booster (`l4`) reusing exact constructed `dtr/dva`!
            za4, zb4, zt4 = bnd[glm_l4]
            dtr.set_init_score(za4)
            dva.set_init_score(zb4)
            bst4 = lgb.train(
                dict(p_l4_base, seed=742 + s_enc * 101 + f_idx),
                dtr,
                num_boost_round=20 if smoke else 8000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(10 if smoke else 300, verbose=False)],
            )
            it4 = int(bst4.best_iteration)
            its_4.append(it4)
            oof_4[b] = zb4 + bst4.predict(Xb, num_iteration=it4, raw_score=True)
            favg_4 += (zt4 + bst4.predict(Xt, num_iteration=it4, raw_score=True)) / len(FOLDS)
            del bst4, bnd, Xa, Xb, Xt, dtr, dva
            gc.collect()

        # 1.25x 700k Refits sharing constructed `d_all`!
        bnd_all = compute_1seed_split_bundle(all_idx, np.empty(0, dtype=np.int64), "all", s_enc, cache_dir, y, ntr, nte)
        Xa_all = assemble_innov_s100_tree(all_idx, 0, bnd_all, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
        Xt_all = assemble_innov_s100_tree(test_idx, 2, bnd_all, RAWV, KCNT_STD, KCNT_FMT, ROW_INNOV, include_s100=True)
        d_all = lgb.Dataset(Xa_all, label=y, categorical_feature=cat_idx_rawv, params=bin_kw, free_raw_data=False).construct()

        n_ref3 = max(5 if smoke else 10, int(round(np.mean(its_3) * 1.25)))
        za3_all, _, zt3_all = bnd_all[glm_l3]
        d_all.set_init_score(za3_all)
        p3_ref = {k: v for k, v in p_l3_base.items() if k != "metric"}
        bst3_r = lgb.train(dict(p3_ref, seed=42 + s_enc * 101), d_all, num_boost_round=n_ref3)
        ref_3 = zt3_all + bst3_r.predict(Xt_all, raw_score=True)
        del bst3_r

        n_ref4 = max(5 if smoke else 10, int(round(np.mean(its_4) * 1.25)))
        za4_all, _, zt4_all = bnd_all[glm_l4]
        d_all.set_init_score(za4_all)
        p4_ref = {k: v for k, v in p_l4_base.items() if k != "metric"}
        bst4_r = lgb.train(dict(p4_ref, seed=742 + s_enc * 101), d_all, num_boost_round=n_ref4)
        ref_4 = zt4_all + bst4_r.predict(Xt_all, raw_score=True)
        del bst4_r, bnd_all, Xa_all, Xt_all, d_all
        gc.collect()

        l3_oofs.append(oof_3)
        l3_favgs.append(favg_3)
        l3_refs.append(ref_3)
        l3_its.append(its_3)
        l3_refs_it.append(n_ref3)

        l4_oofs.append(oof_4)
        l4_favgs.append(favg_4)
        l4_refs.append(ref_4)
        l4_its.append(its_4)
        l4_refs_it.append(n_ref4)

        log(
            f"LGB seed s_enc={s_enc} finished in {time.time() - t_ls:.1f}s | "
            f"1-seed l3 AUC={roc_auc_score(y, oof_3):.6f} ({glm_l3}) | "
            f"1-seed l4 AUC={roc_auc_score(y, oof_4):.6f} ({glm_l4})"
        )
        # Incremental checkpoint save after every completed seed!
        lgb_sec = time.time() - t_lgb
        save_bagged_member_outputs(
            "sov15_lgb_l3_bag6",
            l3_oofs,
            l3_favgs,
            l3_refs,
            y,
            FOLDS,
            [int(round(x)) for x in np.mean(l3_its, axis=0)],
            int(round(np.mean(l3_refs_it))),
            lgb_sec * 0.45,
            smoke,
        )
        save_bagged_member_outputs(
            "sov15_lgb_l4_bag6",
            l4_oofs,
            l4_favgs,
            l4_refs,
            y,
            FOLDS,
            [int(round(x)) for x in np.mean(l4_its, axis=0)],
            int(round(np.mean(l4_refs_it))),
            lgb_sec * 0.55,
            smoke,
        )

    if smoke:
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)

    log(f"ALL SOV-09515 MASTERPIECE MODELS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
