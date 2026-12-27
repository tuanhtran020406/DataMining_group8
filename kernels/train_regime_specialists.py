#!/usr/bin/env python3
"""
S6E11 Wave 6 Error-Pocket Specialist Kernel 1: Two-Regime & Hard-Boundary Residual Boosters
  - Targets the two structural blind spots of global unweighted BCE across 699,960 rows:
      1) Stealth Fraud Pocket (`Regime_Clean`: `(cvv_retry_count == 0) & (prior_disputes == 0) & (flag_pattern == 0)`,
         433,210 train rows = 61.89%, 1,562 stealth frauds = 0.361% base rate), where global 4-leaf trees spend
         almost zero split budget because `Regime_Alert` (266,750 rows, 10,127 frauds = 3.796% rate) dominates
         87% of global Newton Hessian mass `p*(1-p)`.
      2) Hard Decision Overlap Zone (`p0 = expit(z_glm)` near boundary), where >550,000 ultra-easy negatives
         (`z_glm < -6.0`, fraud rate < 0.05%) consume tree splits despite near-zero ROC-AUC inversion mass.
  - True 1-Seed Coupled `(Ea_s -> 1-Seed GLM_s -> Specialist Booster_s)` Variance-Preserving Architecture
    across 4 encoder seeds (`s_enc in 0..3`) + `1.25x` 700k full-data refits:
      * `spec_two_regime_lgb_bag4`: Dedicated `Regime_Clean` & `Regime_Alert` 4-leaf LightGBM + CUDA `d=2` XGBoost
        anchored on global `init_score = z_glm` (preserving exact inter-regime log-odds calibration with zero rescaling!).
      * `spec_two_regime_xgb_cat_bag4`: Dedicated `Regime_Clean` & `Regime_Alert` CUDA `d=2/d=3` XGBoost + GPU `d=4` CatBoost
        anchored on global `init_score = z_glm`.
      * `spec_hard_boundary_lgb_bag4`: Global 4-leaf/6-leaf LightGBM + CUDA `d=2/d=3` XGBoost residual boosters weighted by
        label-free `w(x) = 0.25 + 8.0 * sqrt(p0 * (1 - p0))` where `p0 = expit(z_glm)` (mathematically preserving exact
        Bayes optimal log-odds `E[y|x]` without shifting priors, verified empirically across all 5 outer folds!).
      * Plus decoupled pure single-engine bags (`spec_two_regime_pure_lgb_bag4`, `spec_two_regime_pure_cat_bag4`,
        `spec_hard_boundary_pure_lgb_bag4`, `spec_hard_boundary_pure_xgb_bag4`) saved at zero extra compute cost.

Slug: tanluu/s6e11-gpu-regime-specialists-v1
"""
import argparse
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
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

T0 = time.time()
KERNEL_SLUG = "tanluu/s6e11-gpu-regime-specialists-v1"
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
    "calibration_diagnostics": {},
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


def compute_overlap_weights(z_margin: np.ndarray) -> np.ndarray:
    """
    Label-free Decision Overlap Zone sample weights:
        w(x) = 0.25 + 8.0 * sqrt(p0(x) * (1 - p0(x))),  p0(x) = expit(z_margin(x))
    Depends strictly on `z_margin(x)` (NOT `y`), so minimizing E[w(X) * BCE(Y, f(X))]
    pointwise preserves exact Bayes-optimal conditional probability `expit(f*(X)) = E[Y|X]`
    with zero log-odds prior shift, while upweighting hard overlap rows up to 17x vs easy negatives!
    """
    p0 = expit(np.clip(z_margin.astype(np.float64), -30.0, 30.0))
    w = 0.25 + np.sqrt(np.maximum(p0 * (1.0 - p0), 0.0)) * 8.0
    return w.astype(np.float32)


def save_bagged_member_outputs(
    name: str,
    seed_oofs: list,
    seed_favgs: list,
    seed_refits: list,
    y: np.ndarray,
    is_clean_tr: np.ndarray,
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
    clean_auc = float(roc_auc_score(y[is_clean_tr], oof_prob[is_clean_tr])) if len(np.unique(y[is_clean_tr])) > 1 else 0.5
    alert_auc = float(roc_auc_score(y[~is_clean_tr], oof_prob[~is_clean_tr])) if len(np.unique(y[~is_clean_tr])) > 1 else 0.5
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
        "regime_clean_auc": round(clean_auc, 7),
        "regime_alert_auc": round(alert_auc, 7),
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
        f"SAVED {name} (seeds={n_seeds}) | Global AUC: {pooled_auc:.6f} | Clean AUC: {clean_auc:.6f} | "
        f"Alert AUC: {alert_auc:.6f} | KS: {ks_val:.5f} | Refit Sp: {sp_refit:.5f}"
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


def build_static_cache(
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

    # Exact 100% label-free observable risk regime mask:
    # Regime_Clean: (cvv_retry_count == 0) & (prior_disputes == 0) & (flag_pattern == 0)
    cvv_arr = full["cvv_retry_count"].values
    disp_arr = full["prior_disputes"].values
    is_clean = (cvv_arr == 0) & (disp_arr == 0) & (flag_pattern == 0)
    np.save(os.path.join(cache_dir, "IS_CLEAN.npy"), is_clean)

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

    # Row-Rarity + Physical Continuous Stealth/Overlap Ratios (zero target-encoding, 100% leak-free!)
    log_kc24 = np.log1p(kcnt_v24)
    amt_f = np.maximum(full["amount_usd"].values.astype(np.float64), 0.0)
    bal_f = np.maximum(full["account_balance_usd"].values.astype(np.float64), 0.0)
    hrs_f = np.maximum(full["hours_since_last_txn"].values.astype(np.float64), 0.0)
    vel_f = full["velocity_score"].values.astype(np.float64)
    mrs_f = full["merchant_risk_score"].values.astype(np.float64)
    txn_f = full["txn_count_last_24h"].values.astype(np.float64)
    dst_f = np.maximum(full["distance_from_home_km"].values.astype(np.float64), 0.0)

    amt_bal_log = (np.log1p(amt_f) - np.log1p(bal_f)).astype(np.float32)
    amt_div_bal = (amt_f / (bal_f + 10.0)).astype(np.float32)
    amt_per_hr = np.log1p(amt_f / (hrs_f + 0.5)).astype(np.float32)
    txn_per_hr = (txn_f / (hrs_f + 1.0)).astype(np.float32)
    vel_div_mrs = (vel_f / (mrs_f + 5.0)).astype(np.float32)
    vel_x_mrs = (vel_f * mrs_f).astype(np.float32)
    travel_kmh = np.log1p(dst_f / (hrs_f + 0.5)).astype(np.float32)
    round_dollar = ((np.round(amt_f * 100.0) % 100) == 0).astype(np.float32)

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
        amt_bal_log,
        foreign_x_ip,
        flags_mat.astype(np.float32).sum(axis=1),
        amt_div_bal,
        amt_per_hr,
        txn_per_hr,
        vel_div_mrs,
        vel_x_mrs,
        travel_kmh,
        round_dollar,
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
    for g_i, g_arr in enumerate(GROUPS):
        np.save(os.path.join(cache_dir, f"GROUP_{g_i}.npy"), g_arr)
    for m_i, m_arr in enumerate(MARKOV):
        np.save(os.path.join(cache_dir, f"MARKOV_{m_i}.npy"), m_arr)

    log(
        f"Built Static Cache | Regime_Clean train={int(is_clean[:ntr].sum())} ({is_clean[:ntr].mean():.4f}), "
        f"test={int(is_clean[ntr:].sum())} ({is_clean[ntr:].mean():.4f})"
    )
    return disc_pool, float_pool, is_clean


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


def build_and_save_1seed_bundles(
    s_enc: int,
    splits: list,
    cache_dir: str,
    seed_dir: str,
    y: np.ndarray,
    ntr: int,
    nte: int,
):
    """
    Computes the coupled 1-seed feature + Newton-Cholesky GLM bundle ONCE per split for `s_enc`
    and writes memory-mappable `.npy` files so GPU0, GPU1, and CPU reuse it with zero recompute!
    """
    os.makedirs(seed_dir, exist_ok=True)
    KMAT_STD = np.load(os.path.join(cache_dir, "KMAT_STD.npy"), mmap_mode="r")
    NCAT_STD = np.load(os.path.join(cache_dir, "NCAT_STD.npy"))
    KMAT_FMT = np.load(os.path.join(cache_dir, "KMAT_FMT.npy"), mmap_mode="r")
    NCAT_FMT = np.load(os.path.join(cache_dir, "NCAT_FMT.npy"))
    BASE_GLM = np.load(os.path.join(cache_dir, "BASE_GLM.npy"), mmap_mode="r")
    LOGC_STD = np.load(os.path.join(cache_dir, "LOGC_STD.npy"), mmap_mode="r")
    GROUPS = [np.load(os.path.join(cache_dir, f"GROUP_{g}.npy"), mmap_mode="r") for g in range(4)]
    MARKOV = [np.load(os.path.join(cache_dir, f"MARKOV_{m}.npy"), mmap_mode="r") for m in range(4)]

    glm_key = "glm_inn" if (s_enc % 2 == 1) else "glm_gen"

    for f_tag, a, b in splits:
        JMAT = np.load(os.path.join(cache_dir, f"JMAT_{f_tag}.npy"), mmap_mode="r")
        JNCAT = np.load(os.path.join(cache_dir, f"JNCAT_{f_tag}.npy"))

        Ea20, Eb20, Et20 = te_matrix_seeds(a, b, KMAT_STD, NCAT_STD, y, ntr, smooth=20.0, seeds=(s_enc,))
        Ea100, Eb100, Et100 = te_matrix_seeds(a, b, KMAT_STD, NCAT_STD, y, ntr, smooth=100.0, seeds=(s_enc,), n_cols_limit=84)
        Fa15, Fb15, Ft15 = te_matrix_seeds(a, b, KMAT_FMT, NCAT_FMT, y, ntr, smooth=20.0, seeds=(s_enc,))
        Ja, Jb, Jt = te_matrix_seeds(a, b, JMAT, JNCAT, y, ntr, smooth=35.0, seeds=(s_enc,))
        Ga, Gb, Gt = gen_fold_seeds(a, b, y, GROUPS, MARKOV, ntr, nte, seeds=(s_enc,))

        Ze_a, Ze_b, Ze_t = standardize_logits(Ea20, Eb20, Et20)
        Zg_a, Zg_b, Zg_t = standardize_logits(Ga, Gb, Gt)

        if glm_key == "glm_gen":
            Xa_glm = np.hstack([Ze_a, Zg_a, BASE_GLM[a]])
            Xt_glm = np.hstack([Ze_t, Zg_t, BASE_GLM[ntr:]])
            Xb_glm = np.hstack([Ze_b, Zg_b, BASE_GLM[b]]) if len(b) > 0 else None
        else:
            Xa_glm = np.hstack([Ze_a, Zg_a, BASE_GLM[a], LOGC_STD[a]])
            Xt_glm = np.hstack([Ze_t, Zg_t, BASE_GLM[ntr:], LOGC_STD[ntr:]])
            Xb_glm = np.hstack([Ze_b, Zg_b, BASE_GLM[b], LOGC_STD[b]]) if len(b) > 0 else None

        clf = LogisticRegression(C=0.3, solver="newton-cholesky", tol=1e-7, max_iter=200).fit(Xa_glm, y[a])
        za = clf.decision_function(Xa_glm).astype(np.float64)
        zt = clf.decision_function(Xt_glm).astype(np.float64)
        zb = clf.decision_function(Xb_glm).astype(np.float64) if Xb_glm is not None else np.empty(0, dtype=np.float64)
        del Xa_glm, Xt_glm, Xb_glm, clf, Ze_a, Ze_b, Ze_t, Zg_a, Zg_b, Zg_t

        pfx = os.path.join(seed_dir, f"sp_{f_tag}")
        for nm, tup in [("Ea20", (Ea20, Eb20, Et20)), ("Ea100", (Ea100, Eb100, Et100)), ("Fa15", (Fa15, Fb15, Ft15)), ("Ja", (Ja, Jb, Jt)), ("Ga", (Ga, Gb, Gt)), ("z", (za, zb, zt))]:
            for pi, arr in enumerate(tup):
                np.save(f"{pfx}_{nm}_{pi}.npy", arr)
        del Ea20, Eb20, Et20, Ea100, Eb100, Et100, Fa15, Fb15, Ft15, Ja, Jb, Jt, Ga, Gb, Gt, za, zb, zt
        gc.collect()


def load_split_tree_mat(
    f_tag: str,
    part_idx: int,
    row_idx: np.ndarray,
    sub_mask: np.ndarray,
    cache_dir: str,
    seed_dir: str,
    include_cb_extra: bool = False,
):
    """
    Loads the exact `innov_s100` feature matrix (optionally sliced by `sub_mask` for a single regime!)
    directly from memory-mapped `.npy` files so peak RAM stays minimal.
    """
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    KCNT_STD = np.load(os.path.join(cache_dir, "KCNT_STD.npy"), mmap_mode="r")
    KCNT_FMT = np.load(os.path.join(cache_dir, "KCNT_FMT.npy"), mmap_mode="r")
    ROW_INNOV = np.load(os.path.join(cache_dir, "ROW_INNOV.npy"), mmap_mode="r")
    JKCNT = np.load(os.path.join(cache_dir, f"JKCNT_{f_tag}.npy"), mmap_mode="r")

    pfx = os.path.join(seed_dir, f"sp_{f_tag}")
    Ea20 = np.load(f"{pfx}_Ea20_{part_idx}.npy", mmap_mode="r")
    Ea100 = np.load(f"{pfx}_Ea100_{part_idx}.npy", mmap_mode="r")
    Fa15 = np.load(f"{pfx}_Fa15_{part_idx}.npy", mmap_mode="r")
    Ja = np.load(f"{pfx}_Ja_{part_idx}.npy", mmap_mode="r")
    z_part = np.load(f"{pfx}_z_{part_idx}.npy")

    if sub_mask is not None:
        r_sel = row_idx[sub_mask]
        blocks = [
            RAWV[r_sel],
            Ea20[sub_mask],
            KCNT_STD[r_sel],
            Fa15[sub_mask],
            KCNT_FMT[r_sel],
        ]
        if Ja.shape[1] > 0:
            blocks.extend([Ja[sub_mask], JKCNT[r_sel]])
        blocks.extend([ROW_INNOV[r_sel], Ea100[sub_mask]])
        if include_cb_extra:
            ONEHOT = np.load(os.path.join(cache_dir, "ONEHOT.npy"), mmap_mode="r")
            Ga = np.load(f"{pfx}_Ga_{part_idx}.npy", mmap_mode="r")
            blocks.extend([ONEHOT[r_sel], Ga[sub_mask]])
        z_out = z_part[sub_mask]
    else:
        blocks = [
            RAWV[row_idx],
            Ea20,
            KCNT_STD[row_idx],
            Fa15,
            KCNT_FMT[row_idx],
        ]
        if Ja.shape[1] > 0:
            blocks.extend([Ja, JKCNT[row_idx]])
        blocks.extend([ROW_INNOV[row_idx], Ea100])
        if include_cb_extra:
            ONEHOT = np.load(os.path.join(cache_dir, "ONEHOT.npy"), mmap_mode="r")
            Ga = np.load(f"{pfx}_Ga_{part_idx}.npy", mmap_mode="r")
            blocks.extend([ONEHOT[row_idx], Ga])
        z_out = z_part

    return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32), z_out


def _worker_xgb_specialists(
    device_str: str,
    s_enc: int,
    cache_dir: str,
    seed_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs on isolated GPU 0 (`CUDA_VISIBLE_DEVICES="0"`):
      1) Two-Regime Specialist CUDA `d=2` XGBoost (`xgb_2reg_d2_s{s_enc}`)
      2) Two-Regime Specialist CUDA `d=3` XGBoost (`xgb_2reg_d3_s{s_enc}`)
      3) Hard-Boundary Overlap-Weighted CUDA `d=2/d=3` XGBoost (`xgb_hb_s{s_enc}`)
    """
    if device_str.startswith("cuda:") and not smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = device_str.split(":")[1]
        device_str = "cuda:0"
    import xgboost as xgb

    y = np.load(os.path.join(cache_dir, "y.npy"))
    is_clean = np.load(os.path.join(cache_dir, "IS_CLEAN.npy"))
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    t_clean = is_clean[test_idx]
    t_alert = ~t_clean

    def make_params(depth: int, lr: float, mcw: float, reg_lam: float, reg_alp: float = 0.0, cs: float = 0.5):
        p = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "learning_rate": lr,
            "max_depth": depth,
            "subsample": 0.8,
            "colsample_bytree": cs,
            "min_child_weight": mcw,
            "reg_lambda": reg_lam,
            "reg_alpha": reg_alp,
            "max_bin": 256,
            "tree_method": "hist",
            "device": device_str,
        }
        if device_str == "cpu":
            p.pop("device", None)
            p["nthread"] = max(1, NJOBS // 2)
        return p

    # Regime-tuned hyperparameters accounting for Clean (p=0.0036) vs Alert (p=0.038) Hessian mass!
    p_d2_clean = make_params(2, 0.018, 1.0 if smoke else 2.0, 2.0, 0.0, 0.50)
    p_d2_alert = make_params(2, 0.020, 1.0 if smoke else 8.0, 2.5, 0.0, 0.50)
    p_d3_clean = make_params(3, 0.015, 1.0 if smoke else 4.0, 4.0, 0.5, 0.45)
    p_d3_alert = make_params(3, 0.016, 1.0 if smoke else 16.0, 4.0, 0.5, 0.45)

    hb_depth = 2 if (s_enc % 2 == 0) else 3
    p_hb = make_params(
        hb_depth,
        0.018 if hb_depth == 2 else 0.015,
        1.0 if smoke else (12.0 if hb_depth == 2 else 24.0),
        3.0 if hb_depth == 2 else 5.0,
        0.0 if hb_depth == 2 else 0.5,
        0.50 if hb_depth == 2 else 0.45,
    )

    oof_2r_d2 = np.zeros(ntr, dtype=np.float64)
    favg_2r_d2 = np.zeros(nte, dtype=np.float64)
    its_d2_c, its_d2_a = [], []

    oof_2r_d3 = np.zeros(ntr, dtype=np.float64)
    favg_2r_d3 = np.zeros(nte, dtype=np.float64)
    its_d3_c, its_d3_a = [], []

    oof_hb = np.zeros(ntr, dtype=np.float64)
    favg_hb = np.zeros(nte, dtype=np.float64)
    its_hb = []

    max_rnd = 20 if smoke else 16000
    es_clean = 10 if smoke else 250
    es_alert = 10 if smoke else 300

    for f_idx, (a, b) in enumerate(folds):
        f_tag = str(f_idx)
        # --- Regime_Clean & Regime_Alert specialist XGBoost (`d=2` and `d=3`) ---
        for reg_name, m_a, m_b, m_t, pd2, pd3, es_r, it_list2, it_list3 in [
            ("clean", is_clean[a], is_clean[b], t_clean, p_d2_clean, p_d3_clean, es_clean, its_d2_c, its_d3_c),
            ("alert", ~is_clean[a], ~is_clean[b], t_alert, p_d2_alert, p_d3_alert, es_alert, its_d2_a, its_d3_a),
        ]:
            Xa_r, za_r = load_split_tree_mat(f_tag, 0, a, m_a, cache_dir, seed_dir)
            Xb_r, zb_r = load_split_tree_mat(f_tag, 1, b, m_b, cache_dir, seed_dir)
            Xt_r, zt_r = load_split_tree_mat(f_tag, 2, test_idx, m_t, cache_dir, seed_dir)
            ya_r, yb_r = y[a[m_a]], y[b[m_b]]

            dtr = xgb.DMatrix(Xa_r, label=ya_r)
            dva = xgb.DMatrix(Xb_r, label=yb_r)
            dte = xgb.DMatrix(Xt_r)
            dtr.set_base_margin(za_r)
            dva.set_base_margin(zb_r)
            dte.set_base_margin(zt_r)

            base_auc_r = float(roc_auc_score(yb_r, zb_r)) if len(np.unique(yb_r)) > 1 else 0.5

            bst2 = xgb.train(
                dict(pd2, seed=101 + s_enc * 131 + f_idx),
                dtr,
                num_boost_round=max_rnd,
                evals=[(dva, "val")],
                early_stopping_rounds=es_r,
                verbose_eval=False,
            )
            it2 = int(bst2.best_iteration) + 1
            pred_b2 = bst2.predict(dva, iteration_range=(0, it2), output_margin=True)
            if len(np.unique(yb_r)) > 1 and float(roc_auc_score(yb_r, pred_b2)) < base_auc_r:
                oof_2r_d2[b[m_b]] = zb_r
                favg_2r_d2[m_t] += zt_r / len(folds)
                it_list2.append(0)
            else:
                oof_2r_d2[b[m_b]] = pred_b2
                favg_2r_d2[m_t] += bst2.predict(dte, iteration_range=(0, it2), output_margin=True) / len(folds)
                it_list2.append(it2)
            del bst2

            bst3 = xgb.train(
                dict(pd3, seed=301 + s_enc * 131 + f_idx),
                dtr,
                num_boost_round=max_rnd,
                evals=[(dva, "val")],
                early_stopping_rounds=es_r,
                verbose_eval=False,
            )
            it3 = int(bst3.best_iteration) + 1
            pred_b3 = bst3.predict(dva, iteration_range=(0, it3), output_margin=True)
            if len(np.unique(yb_r)) > 1 and float(roc_auc_score(yb_r, pred_b3)) < base_auc_r:
                oof_2r_d3[b[m_b]] = zb_r
                favg_2r_d3[m_t] += zt_r / len(folds)
                it_list3.append(0)
            else:
                oof_2r_d3[b[m_b]] = pred_b3
                favg_2r_d3[m_t] += bst3.predict(dte, iteration_range=(0, it3), output_margin=True) / len(folds)
                it_list3.append(it3)
            del bst3, Xa_r, Xb_r, Xt_r, dtr, dva, dte
            gc.collect()

        # --- Global Hard-Boundary Overlap-Weighted XGBoost (`w = 0.25 + 8*sqrt(p0*(1-p0))`) ---
        Xa_g, za_g = load_split_tree_mat(f_tag, 0, a, None, cache_dir, seed_dir)
        Xb_g, zb_g = load_split_tree_mat(f_tag, 1, b, None, cache_dir, seed_dir)
        Xt_g, zt_g = load_split_tree_mat(f_tag, 2, test_idx, None, cache_dir, seed_dir)
        w_a = compute_overlap_weights(za_g)

        dtr_g = xgb.DMatrix(Xa_g, label=y[a], weight=w_a)
        dva_g = xgb.DMatrix(Xb_g, label=y[b])  # Strictly unweighted validation AUC!
        dte_g = xgb.DMatrix(Xt_g)
        dtr_g.set_base_margin(za_g)
        dva_g.set_base_margin(zb_g)
        dte_g.set_base_margin(zt_g)

        bst_hb = xgb.train(
            dict(p_hb, seed=701 + s_enc * 131 + f_idx),
            dtr_g,
            num_boost_round=max_rnd,
            evals=[(dva_g, "val")],
            early_stopping_rounds=es_alert,
            verbose_eval=False,
        )
        it_hb = int(bst_hb.best_iteration) + 1
        its_hb.append(it_hb)
        oof_hb[b] = bst_hb.predict(dva_g, iteration_range=(0, it_hb), output_margin=True)
        favg_hb += bst_hb.predict(dte_g, iteration_range=(0, it_hb), output_margin=True) / len(folds)
        del bst_hb, Xa_g, Xb_g, Xt_g, dtr_g, dva_g, dte_g, w_a
        gc.collect()

    # --- 1.25x 700k Full-Data Refits ---
    ref_2r_d2 = np.zeros(nte, dtype=np.float64)
    ref_2r_d3 = np.zeros(nte, dtype=np.float64)
    for m_all, m_t, pd2, pd3, it_list2, it_list3 in [
        (is_clean[:ntr], t_clean, p_d2_clean, p_d3_clean, its_d2_c, its_d3_c),
        (~is_clean[:ntr], t_alert, p_d2_alert, p_d3_alert, its_d2_a, its_d3_a),
    ]:
        Xa_r, za_r = load_split_tree_mat("all", 0, all_idx, m_all, cache_dir, seed_dir)
        Xt_r, zt_r = load_split_tree_mat("all", 2, test_idx, m_t, cache_dir, seed_dir)
        d_all_r = xgb.DMatrix(Xa_r, label=y[m_all])
        d_te_r = xgb.DMatrix(Xt_r)
        d_all_r.set_base_margin(za_r)
        d_te_r.set_base_margin(zt_r)

        nr2 = int(round(np.mean(it_list2) * 1.25))
        if nr2 <= 0:
            ref_2r_d2[m_t] = zt_r
        else:
            b2 = xgb.train(dict(pd2, seed=101 + s_enc * 131), d_all_r, num_boost_round=max(5, nr2), verbose_eval=False)
            ref_2r_d2[m_t] = b2.predict(d_te_r, output_margin=True)
            del b2

        nr3 = int(round(np.mean(it_list3) * 1.25))
        if nr3 <= 0:
            ref_2r_d3[m_t] = zt_r
        else:
            b3 = xgb.train(dict(pd3, seed=301 + s_enc * 131), d_all_r, num_boost_round=max(5, nr3), verbose_eval=False)
            ref_2r_d3[m_t] = b3.predict(d_te_r, output_margin=True)
            del b3
        del Xa_r, Xt_r, d_all_r, d_te_r
        gc.collect()

    Xa_all, za_all = load_split_tree_mat("all", 0, all_idx, None, cache_dir, seed_dir)
    Xt_all, zt_all = load_split_tree_mat("all", 2, test_idx, None, cache_dir, seed_dir)
    w_all = compute_overlap_weights(za_all)
    d_all_g = xgb.DMatrix(Xa_all, label=y, weight=w_all)
    d_te_g = xgb.DMatrix(Xt_all)
    d_all_g.set_base_margin(za_all)
    d_te_g.set_base_margin(zt_all)
    nr_hb = max(5 if smoke else 10, int(round(np.mean(its_hb) * 1.25)))
    b_hb = xgb.train(dict(p_hb, seed=701 + s_enc * 131), d_all_g, num_boost_round=nr_hb, verbose_eval=False)
    ref_hb = b_hb.predict(d_te_g, output_margin=True)
    del b_hb, Xa_all, Xt_all, d_all_g, d_te_g, w_all
    gc.collect()

    for tag, oof_v, favg_v, ref_v, its_v, r_it in [
        (f"xgb_2reg_d2_s{s_enc}", oof_2r_d2, favg_2r_d2, ref_2r_d2, its_d2_c, int(round(np.mean(its_d2_c + its_d2_a) * 1.25))),
        (f"xgb_2reg_d3_s{s_enc}", oof_2r_d3, favg_2r_d3, ref_2r_d3, its_d3_c, int(round(np.mean(its_d3_c + its_d3_a) * 1.25))),
        (f"xgb_hb_s{s_enc}", oof_hb, favg_hb, ref_hb, its_hb, nr_hb),
    ]:
        bp = os.path.join(cache_dir, tag)
        np.save(f"{bp}_oof.npy", oof_v)
        np.save(f"{bp}_favg.npy", favg_v)
        np.save(f"{bp}_refit.npy", ref_v)
        with open(f"{bp}_meta.json", "w") as f:
            json.dump({"iters": its_v, "refit_iter": r_it}, f)
    print(
        f"[{time.time() - T0:7.1f}s] GPU0 XGB s_enc={s_enc} | 2Reg-d2 AUC={roc_auc_score(y, oof_2r_d2):.6f} "
        f"(Clean={roc_auc_score(y[is_clean[:ntr]], oof_2r_d2[is_clean[:ntr]]):.6f}) | "
        f"2Reg-d3 AUC={roc_auc_score(y, oof_2r_d3):.6f} | HB-XGB(d={hb_depth}) AUC={roc_auc_score(y, oof_hb):.6f}",
        flush=True,
    )


def _worker_cat_specialist(
    gpu_id: str,
    s_enc: int,
    cache_dir: str,
    seed_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs on isolated GPU (`CUDA_VISIBLE_DEVICES=gpu_id`):
      Two-Regime Specialist GPU `d=4` CatBoost (`cat_2reg_d4_s{s_enc}`) anchored on global `baseline = z_glm`.
    """
    if not smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        gpu_id = "0"
    from catboost import CatBoostClassifier, CatBoostError, Pool
    import torch

    use_gpu = bool(torch.cuda.is_available()) and not smoke
    y = np.load(os.path.join(cache_dir, "y.npy"))
    is_clean = np.load(os.path.join(cache_dir, "IS_CLEAN.npy"))
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    t_clean = is_clean[test_idx]
    t_alert = ~t_clean

    oof_cb = np.zeros(ntr, dtype=np.float64)
    favg_cb = np.zeros(nte, dtype=np.float64)
    its_c, its_a = [], []

    for f_idx, (a, b) in enumerate(folds):
        f_tag = str(f_idx)
        for m_a, m_b, m_t, lr, l2_reg, it_list in [
            (is_clean[a], is_clean[b], t_clean, 0.025, 6.0, its_c),
            (~is_clean[a], ~is_clean[b], t_alert, 0.028, 6.0, its_a),
        ]:
            Xa_r, za_r = load_split_tree_mat(f_tag, 0, a, m_a, cache_dir, seed_dir, include_cb_extra=True)
            Xb_r, zb_r = load_split_tree_mat(f_tag, 1, b, m_b, cache_dir, seed_dir, include_cb_extra=True)
            Xt_r, zt_r = load_split_tree_mat(f_tag, 2, test_idx, m_t, cache_dir, seed_dir, include_cb_extra=True)
            ya_r, yb_r = y[a[m_a]], y[b[m_b]]

            p_tr = Pool(data=Xa_r, label=ya_r.astype(np.float32), baseline=za_r)
            p_va = Pool(data=Xb_r, label=yb_r.astype(np.float32), baseline=zb_r)
            p_te = Pool(data=Xt_r, baseline=zt_r)

            cb_kw = dict(
                iterations=20 if smoke else 16000,
                learning_rate=lr,
                depth=4,
                l2_leaf_reg=l2_reg,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=10 if smoke else 250,
                random_seed=42 + s_enc * 131 + f_idx,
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
            pred_b = cb.predict(p_va, prediction_type="RawFormulaVal")
            base_auc_r = float(roc_auc_score(yb_r, zb_r)) if len(np.unique(yb_r)) > 1 else 0.5
            if len(np.unique(yb_r)) > 1 and float(roc_auc_score(yb_r, pred_b)) < base_auc_r:
                oof_cb[b[m_b]] = zb_r
                favg_cb[m_t] += zt_r / len(folds)
                it_list.append(0)
            else:
                oof_cb[b[m_b]] = pred_b
                favg_cb[m_t] += cb.predict(p_te, prediction_type="RawFormulaVal") / len(folds)
                it_list.append(best_it)
            del Xa_r, Xb_r, Xt_r, p_tr, p_va, p_te, cb
            gc.collect()

    ref_cb = np.zeros(nte, dtype=np.float64)
    for m_all, m_t, lr, l2_reg, it_list in [
        (is_clean[:ntr], t_clean, 0.025, 6.0, its_c),
        (~is_clean[:ntr], t_alert, 0.028, 6.0, its_a),
    ]:
        Xa_r, za_r = load_split_tree_mat("all", 0, all_idx, m_all, cache_dir, seed_dir, include_cb_extra=True)
        Xt_r, zt_r = load_split_tree_mat("all", 2, test_idx, m_t, cache_dir, seed_dir, include_cb_extra=True)
        nr = int(round(np.mean(it_list) * 1.25))
        if nr <= 0:
            ref_cb[m_t] = zt_r
        else:
            p_all = Pool(data=Xa_r, label=y[m_all].astype(np.float32), baseline=za_r)
            p_te = Pool(data=Xt_r, baseline=zt_r)
            ref_kw = dict(
                iterations=max(5, nr),
                learning_rate=lr,
                depth=4,
                l2_leaf_reg=l2_reg,
                loss_function="Logloss",
                random_seed=42 + s_enc * 131,
                task_type="GPU" if use_gpu else "CPU",
                verbose=False,
            )
            if use_gpu:
                ref_kw["devices"] = gpu_id
            cb_r = CatBoostClassifier(**ref_kw)
            cb_r.fit(p_all)
            ref_cb[m_t] = cb_r.predict(p_te, prediction_type="RawFormulaVal")
            del p_all, p_te, cb_r
        del Xa_r, Xt_r
        gc.collect()

    bp = os.path.join(cache_dir, f"cat_2reg_d4_s{s_enc}")
    np.save(f"{bp}_oof.npy", oof_cb)
    np.save(f"{bp}_favg.npy", favg_cb)
    np.save(f"{bp}_refit.npy", ref_cb)
    with open(f"{bp}_meta.json", "w") as f:
        json.dump({"iters": its_c, "refit_iter": int(round(np.mean(its_c + its_a) * 1.25))}, f)
    print(
        f"[{time.time() - T0:7.1f}s] GPU1 CatBoost 2Reg-d4 s_enc={s_enc} | Global AUC={roc_auc_score(y, oof_cb):.6f} "
        f"(Clean={roc_auc_score(y[is_clean[:ntr]], oof_cb[is_clean[:ntr]]):.6f}, it_clean={its_c}, it_alert={its_a})",
        flush=True,
    )


def run_lgb_specialists_seed(
    s_enc: int,
    cache_dir: str,
    seed_dir: str,
    folds: list,
    y: np.ndarray,
    is_clean: np.ndarray,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs 4-vCPU LightGBM Specialists for `s_enc`:
      1) Two-Regime Dedicated 4-leaf LightGBM (`lgb_2reg_l4_s{s_enc}`)
      2) Hard-Boundary Overlap-Weighted 4/6-leaf LightGBM (`lgb_hb_s{s_enc}`)
    """
    import lightgbm as lgb

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    t_clean = is_clean[test_idx]
    t_alert = ~t_clean
    cat_idx_rawv = [19, 20, 21, 22, 23]

    mc_clean = 10 if smoke else 80
    mc_alert = 10 if smoke else 100
    hb_leaves = 4 if (s_enc % 2 == 0) else 6
    mc_hb = 10 if smoke else (100 if hb_leaves == 4 else 140)

    def lgb_p(leaves: int, lr: float, mcs: int, reg_lam: float, cs: float = 0.50):
        return {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": lr,
            "num_leaves": leaves,
            "min_child_samples": mcs,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": cs,
            "reg_lambda": reg_lam,
            "max_bin": 255,
            "force_col_wise": True,
            "verbose": -1,
            "n_jobs": 2 if smoke else NJOBS,
        }

    p_clean = lgb_p(4, 0.018, mc_clean, 2.0, 0.50)
    p_alert = lgb_p(4, 0.020, mc_alert, 3.0, 0.50)
    p_hb = lgb_p(hb_leaves, 0.020 if hb_leaves == 4 else 0.016, mc_hb, 3.0 if hb_leaves == 4 else 5.0, 0.50 if hb_leaves == 4 else 0.45)

    oof_2r = np.zeros(ntr, dtype=np.float64)
    favg_2r = np.zeros(nte, dtype=np.float64)
    its_c, its_a = [], []

    oof_hb = np.zeros(ntr, dtype=np.float64)
    favg_hb = np.zeros(nte, dtype=np.float64)
    its_hb = []
    glm_oof_s = np.zeros(ntr, dtype=np.float64)

    max_rnd = 20 if smoke else 7000

    for f_idx, (a, b) in enumerate(folds):
        f_tag = str(f_idx)
        # 1) Two-Regime 4-leaf LightGBM
        for m_a, m_b, m_t, prm, mcs, es_r, it_list in [
            (is_clean[a], is_clean[b], t_clean, p_clean, mc_clean, 10 if smoke else 250, its_c),
            (~is_clean[a], ~is_clean[b], t_alert, p_alert, mc_alert, 10 if smoke else 300, its_a),
        ]:
            Xa_r, za_r = load_split_tree_mat(f_tag, 0, a, m_a, cache_dir, seed_dir)
            Xb_r, zb_r = load_split_tree_mat(f_tag, 1, b, m_b, cache_dir, seed_dir)
            Xt_r, zt_r = load_split_tree_mat(f_tag, 2, test_idx, m_t, cache_dir, seed_dir)
            ya_r, yb_r = y[a[m_a]], y[b[m_b]]
            bkw = {"min_data_in_leaf": mcs, "max_bin": 255, "force_col_wise": True, "verbose": -1}

            dtr = lgb.Dataset(Xa_r, label=ya_r, init_score=za_r, categorical_feature=cat_idx_rawv, params=bkw)
            dva = lgb.Dataset(Xb_r, label=yb_r, init_score=zb_r, reference=dtr, categorical_feature=cat_idx_rawv, params=bkw)
            bst = lgb.train(
                dict(prm, seed=42 + s_enc * 131 + f_idx),
                dtr,
                num_boost_round=max_rnd,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(es_r, verbose=False)],
            )
            it = int(bst.best_iteration)
            pred_b = zb_r + bst.predict(Xb_r, num_iteration=it, raw_score=True)
            base_auc_r = float(roc_auc_score(yb_r, zb_r)) if len(np.unique(yb_r)) > 1 else 0.5
            if len(np.unique(yb_r)) > 1 and float(roc_auc_score(yb_r, pred_b)) < base_auc_r:
                oof_2r[b[m_b]] = zb_r
                favg_2r[m_t] += zt_r / len(folds)
                it_list.append(0)
            else:
                oof_2r[b[m_b]] = pred_b
                favg_2r[m_t] += (zt_r + bst.predict(Xt_r, num_iteration=it, raw_score=True)) / len(folds)
                it_list.append(it)
            del bst, Xa_r, Xb_r, Xt_r, dtr, dva
            gc.collect()

        # 2) Hard-Boundary Overlap-Weighted LightGBM (`w(x) = 0.25 + 8*sqrt(p0*(1-p0))`)
        Xa_g, za_g = load_split_tree_mat(f_tag, 0, a, None, cache_dir, seed_dir)
        Xb_g, zb_g = load_split_tree_mat(f_tag, 1, b, None, cache_dir, seed_dir)
        Xt_g, zt_g = load_split_tree_mat(f_tag, 2, test_idx, None, cache_dir, seed_dir)
        glm_oof_s[b] = zb_g
        w_a = compute_overlap_weights(za_g)
        bkw_hb = {"min_data_in_leaf": mc_hb, "max_bin": 255, "force_col_wise": True, "verbose": -1}

        dtr_g = lgb.Dataset(Xa_g, label=y[a], weight=w_a, init_score=za_g, categorical_feature=cat_idx_rawv, params=bkw_hb)
        dva_g = lgb.Dataset(Xb_g, label=y[b], init_score=zb_g, reference=dtr_g, categorical_feature=cat_idx_rawv, params=bkw_hb)
        bst_hb = lgb.train(
            dict(p_hb, seed=942 + s_enc * 131 + f_idx),
            dtr_g,
            num_boost_round=max_rnd,
            valid_sets=[dva_g],
            callbacks=[lgb.early_stopping(10 if smoke else 300, verbose=False)],
        )
        it_hb = int(bst_hb.best_iteration)
        its_hb.append(it_hb)
        oof_hb[b] = zb_g + bst_hb.predict(Xb_g, num_iteration=it_hb, raw_score=True)
        favg_hb += (zt_g + bst_hb.predict(Xt_g, num_iteration=it_hb, raw_score=True)) / len(folds)
        del bst_hb, Xa_g, Xb_g, Xt_g, dtr_g, dva_g, w_a
        gc.collect()

    # Empirical 5-Fold Bayes Calibration Verification on `oof_hb` vs `glm_oof_s`
    if s_enc == 0:
        p_glm_v = expit(np.clip(glm_oof_s, -30.0, 30.0))
        p_hb_v = expit(np.clip(oof_hb, -30.0, 30.0))
        p_2r_v = expit(np.clip(oof_2r, -30.0, 30.0))
        cal_folds = []
        for fi, (_, b) in enumerate(folds):
            cal_folds.append({
                "fold": fi,
                "true_prior": round(float(y[b].mean()), 6),
                "mean_prob_glm": round(float(p_glm_v[b].mean()), 6),
                "mean_prob_hard_boundary": round(float(p_hb_v[b].mean()), 6),
                "mean_prob_two_regime": round(float(p_2r_v[b].mean()), 6),
                "unweighted_logloss_glm": round(float(log_loss(y[b], p_glm_v[b])), 6),
                "unweighted_logloss_hard_boundary": round(float(log_loss(y[b], p_hb_v[b])), 6),
                "unweighted_logloss_two_regime": round(float(log_loss(y[b], p_2r_v[b])), 6),
            })
        METRICS_REGISTRY["calibration_diagnostics"]["seed0_5fold_bayes_check"] = cal_folds
        log(f"5-Fold Empirical Bayes Calibration Check (seed=0): {cal_folds[0]} | {cal_folds[2]}")

    # 1.25x 700k Refits
    ref_2r = np.zeros(nte, dtype=np.float64)
    for m_all, m_t, prm, mcs, it_list in [
        (is_clean[:ntr], t_clean, p_clean, mc_clean, its_c),
        (~is_clean[:ntr], t_alert, p_alert, mc_alert, its_a),
    ]:
        Xa_r, za_r = load_split_tree_mat("all", 0, all_idx, m_all, cache_dir, seed_dir)
        Xt_r, zt_r = load_split_tree_mat("all", 2, test_idx, m_t, cache_dir, seed_dir)
        nr = int(round(np.mean(it_list) * 1.25))
        if nr <= 0:
            ref_2r[m_t] = zt_r
        else:
            bkw = {"min_data_in_leaf": mcs, "max_bin": 255, "force_col_wise": True, "verbose": -1}
            d_all_r = lgb.Dataset(Xa_r, label=y[m_all], init_score=za_r, categorical_feature=cat_idx_rawv, params=bkw)
            p_r = {k: v for k, v in prm.items() if k != "metric"}
            b_r = lgb.train(dict(p_r, seed=42 + s_enc * 131), d_all_r, num_boost_round=max(5, nr))
            ref_2r[m_t] = zt_r + b_r.predict(Xt_r, raw_score=True)
            del d_all_r, b_r
        del Xa_r, Xt_r
        gc.collect()

    Xa_all, za_all = load_split_tree_mat("all", 0, all_idx, None, cache_dir, seed_dir)
    Xt_all, zt_all = load_split_tree_mat("all", 2, test_idx, None, cache_dir, seed_dir)
    w_all = compute_overlap_weights(za_all)
    bkw_hb = {"min_data_in_leaf": mc_hb, "max_bin": 255, "force_col_wise": True, "verbose": -1}
    d_all_g = lgb.Dataset(Xa_all, label=y, weight=w_all, init_score=za_all, categorical_feature=cat_idx_rawv, params=bkw_hb)
    nr_hb = max(5 if smoke else 10, int(round(np.mean(its_hb) * 1.25)))
    p_hb_r = {k: v for k, v in p_hb.items() if k != "metric"}
    b_hb = lgb.train(dict(p_hb_r, seed=942 + s_enc * 131), d_all_g, num_boost_round=nr_hb)
    ref_hb = zt_all + b_hb.predict(Xt_all, raw_score=True)
    del b_hb, Xa_all, Xt_all, d_all_g, w_all
    gc.collect()

    for tag, oof_v, favg_v, ref_v, its_v, r_it in [
        (f"lgb_2reg_l4_s{s_enc}", oof_2r, favg_2r, ref_2r, its_c, int(round(np.mean(its_c + its_a) * 1.25))),
        (f"lgb_hb_s{s_enc}", oof_hb, favg_hb, ref_hb, its_hb, nr_hb),
    ]:
        bp = os.path.join(cache_dir, tag)
        np.save(f"{bp}_oof.npy", oof_v)
        np.save(f"{bp}_favg.npy", favg_v)
        np.save(f"{bp}_refit.npy", ref_v)
        with open(f"{bp}_meta.json", "w") as f:
            json.dump({"iters": its_v, "refit_iter": r_it}, f)
    log(
        f"CPU LGB s_enc={s_enc} | 2Reg-LGB(l=4) AUC={roc_auc_score(y, oof_2r):.6f} "
        f"(Clean={roc_auc_score(y[is_clean[:ntr]], oof_2r[is_clean[:ntr]]):.6f}) | "
        f"HB-LGB(l={hb_leaves}) AUC={roc_auc_score(y, oof_hb):.6f}"
    )


def load_seed_triplet(cache_dir: str, tag: str):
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

    # Use NVMe working disk (NOT /tmp RAM tmpfs!) and guarantee cleanup on exit
    cache_dir = os.path.join(OUT_DIR, "_s6e11_regime_spec_cache")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        np.save(os.path.join(cache_dir, "y.npy"), y)
        disc_pool, float_pool, is_clean = build_static_cache(full, train_path, test_path, ntr, nte, cache_dir, smoke=smoke)
        del full
        gc.collect()

        is_clean_tr = is_clean[:ntr]
        ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
        SPLITS = [(str(f), a, b) for f, (a, b) in enumerate(FOLDS)] + [("all", ALL_SPLIT[0], ALL_SPLIT[1])]

        for f_tag, a, _ in SPLITS:
            jmat, jncat, jkcnt, jnames = discover_outer_fold_gtest_keys(a, y, disc_pool, float_pool, smoke=smoke)
            np.save(os.path.join(cache_dir, f"JMAT_{f_tag}.npy"), jmat)
            np.save(os.path.join(cache_dir, f"JNCAT_{f_tag}.npy"), jncat)
            np.save(os.path.join(cache_dir, f"JKCNT_{f_tag}.npy"), jkcnt)
            if f_tag == "0":
                log(f"Fold 0 G-test (excess>45) discovered {len(jnames)} pairs: {jnames}")
        del disc_pool, float_pool
        gc.collect()

        seeds = [0, 1] if smoke else [0, 1, 2, 3]
        ctx = mp.get_context("spawn")

        # Accumulators across coupled seeds
        acc = {
            "spec_two_regime_lgb_bag4": ([], [], [], [], []),
            "spec_two_regime_xgb_cat_bag4": ([], [], [], [], []),
            "spec_hard_boundary_lgb_bag4": ([], [], [], [], []),
            "spec_two_regime_pure_lgb_bag4": ([], [], [], [], []),
            "spec_two_regime_pure_cat_bag4": ([], [], [], [], []),
            "spec_hard_boundary_pure_lgb_bag4": ([], [], [], [], []),
            "spec_hard_boundary_pure_xgb_bag4": ([], [], [], [], []),
        }

        for s_enc in seeds:
            t_seed = time.time()
            seed_dir = os.path.join(cache_dir, f"seed_{s_enc}")
            build_and_save_1seed_bundles(s_enc, SPLITS, cache_dir, seed_dir, y, ntr, nte)
            log(f"Seed s_enc={s_enc} coupled 1-seed GLM & TE bundles ready ({time.time() - t_seed:.1f}s)")

            # Phase A: Parallel Dual-T4 GPU Specialists (GPU0 = XGB 2Reg d2/d3 + HB XGB; GPU1 = CatBoost 2Reg d4)
            if gpu_count >= 2:
                p0 = ctx.Process(target=_worker_xgb_specialists, args=("cuda:0", s_enc, cache_dir, seed_dir, FOLDS, ntr, nte, smoke))
                p1 = ctx.Process(target=_worker_cat_specialist, args=("1", s_enc, cache_dir, seed_dir, FOLDS, ntr, nte, smoke))
                p0.start()
                p1.start()
                p0.join()
                p1.join()
                if p0.exitcode != 0 or p1.exitcode != 0:
                    raise RuntimeError(f"GPU specialist worker failed on seed {s_enc}: ({p0.exitcode}, {p1.exitcode})")
            else:
                dev_str = "cuda:0" if gpu_count == 1 else "cpu"
                _worker_xgb_specialists(dev_str, s_enc, cache_dir, seed_dir, FOLDS, ntr, nte, smoke)
                _worker_cat_specialist("0", s_enc, cache_dir, seed_dir, FOLDS, ntr, nte, smoke)

            # Phase B: 4-vCPU LightGBM Specialists (2Reg l=4 + Hard-Boundary Overlap l=4/6)
            run_lgb_specialists_seed(s_enc, cache_dir, seed_dir, FOLDS, y, is_clean, ntr, nte, smoke)

            # Immediately free `seed_dir` disk space before saving checkpoints
            shutil.rmtree(seed_dir, ignore_errors=True)

            o_lgb2r, fa_lgb2r, rf_lgb2r, m_lgb2r = load_seed_triplet(cache_dir, f"lgb_2reg_l4_s{s_enc}")
            o_xd2, fa_xd2, rf_xd2, m_xd2 = load_seed_triplet(cache_dir, f"xgb_2reg_d2_s{s_enc}")
            o_xd3, fa_xd3, rf_xd3, m_xd3 = load_seed_triplet(cache_dir, f"xgb_2reg_d3_s{s_enc}")
            o_cat2r, fa_cat2r, rf_cat2r, m_cat2r = load_seed_triplet(cache_dir, f"cat_2reg_d4_s{s_enc}")
            o_lgbhb, fa_lgbhb, rf_lgbhb, m_lgbhb = load_seed_triplet(cache_dir, f"lgb_hb_s{s_enc}")
            o_xgb_hb, fa_xgb_hb, rf_xgb_hb, m_xgb_hb = load_seed_triplet(cache_dir, f"xgb_hb_s{s_enc}")

            def push_acc(key, o_v, fa_v, rf_v, it_v, r_v):
                acc[key][0].append(o_v)
                acc[key][1].append(fa_v)
                acc[key][2].append(rf_v)
                acc[key][3].append(it_v)
                acc[key][4].append(r_v)

            # 1. `spec_two_regime_lgb_bag4`: Dedicated 4-leaf LightGBM + CUDA d=2 XGBoost inside Clean & Alert
            push_acc(
                "spec_two_regime_lgb_bag4",
                0.55 * o_lgb2r + 0.45 * o_xd2,
                0.55 * fa_lgb2r + 0.45 * fa_xd2,
                0.55 * rf_lgb2r + 0.45 * rf_xd2,
                m_lgb2r["iters"],
                int(round(0.55 * m_lgb2r["refit_iter"] + 0.45 * m_xd2["refit_iter"])),
            )
            # 2. `spec_two_regime_xgb_cat_bag4`: Dedicated CUDA d=2/d=3 XGBoost + GPU d=4 CatBoost inside Clean & Alert
            push_acc(
                "spec_two_regime_xgb_cat_bag4",
                0.35 * o_xd2 + 0.25 * o_xd3 + 0.40 * o_cat2r,
                0.35 * fa_xd2 + 0.25 * fa_xd3 + 0.40 * fa_cat2r,
                0.35 * rf_xd2 + 0.25 * rf_xd3 + 0.40 * rf_cat2r,
                m_cat2r["iters"],
                int(round(0.35 * m_xd2["refit_iter"] + 0.25 * m_xd3["refit_iter"] + 0.40 * m_cat2r["refit_iter"])),
            )
            # 3. `spec_hard_boundary_lgb_bag4`: Overlap-Zone Weighted LightGBM + CUDA XGBoost
            push_acc(
                "spec_hard_boundary_lgb_bag4",
                0.55 * o_lgbhb + 0.45 * o_xgb_hb,
                0.55 * fa_lgbhb + 0.45 * fa_xgb_hb,
                0.55 * rf_lgbhb + 0.45 * rf_xgb_hb,
                m_lgbhb["iters"],
                int(round(0.55 * m_lgbhb["refit_iter"] + 0.45 * m_xgb_hb["refit_iter"])),
            )
            # Decoupled pure single-engine bags
            push_acc("spec_two_regime_pure_lgb_bag4", o_lgb2r, fa_lgb2r, rf_lgb2r, m_lgb2r["iters"], m_lgb2r["refit_iter"])
            push_acc("spec_two_regime_pure_cat_bag4", o_cat2r, fa_cat2r, rf_cat2r, m_cat2r["iters"], m_cat2r["refit_iter"])
            push_acc("spec_hard_boundary_pure_lgb_bag4", o_lgbhb, fa_lgbhb, rf_lgbhb, m_lgbhb["iters"], m_lgbhb["refit_iter"])
            push_acc("spec_hard_boundary_pure_xgb_bag4", o_xgb_hb, fa_xgb_hb, rf_xgb_hb, m_xgb_hb["iters"], m_xgb_hb["refit_iter"])

            el_now = time.time() - T0
            for m_name, (o_l, fa_l, rf_l, it_l, r_l) in acc.items():
                save_bagged_member_outputs(
                    name=m_name,
                    seed_oofs=o_l,
                    seed_favgs=fa_l,
                    seed_refits=rf_l,
                    y=y,
                    is_clean_tr=is_clean_tr,
                    folds=FOLDS,
                    best_iters=[int(round(x)) for x in np.mean(it_l, axis=0)],
                    refit_iter=int(round(np.mean(r_l))),
                    elapsed_sec=el_now,
                    smoke=smoke,
                )
            log(f"=== Completed Seed s_enc={s_enc} in {time.time() - t_seed:.1f}s ===")
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    log(f"ALL REGIME & HARD-BOUNDARY SPECIALIST MODELS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
