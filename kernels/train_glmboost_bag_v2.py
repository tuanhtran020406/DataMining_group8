#!/usr/bin/env python3
"""
S6E11 Wave 3 Precision Kernel 1: Variance-Reduced Single-Scale GLM-Boost Bagging Suite + GBN Residual MLP
  - Preserves the EXACT non-collinear single-scale (smooth=20.0, numeric v_) feature matrix of
    `tanluu/s6e11-gpu-catboost-glm-v1` (which hit 0.951139 with 1 seed), eliminating multi-scale
    collinearity dilution in Newton-Cholesky GLM(C=0.3).
  - Upgrades inner cross-fitted encodings (Ea & Ga) to 6 seeds (0..5) x 10-fold StratifiedKFold
    via exact O(N/10) held-out bincount subtraction (90% inner sample size, zero split variance).
  - Trains Multi-Seed Bagged Residual Boosters + 1.25x 700k Multi-Seed Full-Data Refits across Dual T4s:
      1. bagv2_glm_gen & bagv2_glm_cnt (Newton-Cholesky C=0.3)
      2. bagv2_cat_d5_s4 (4 seeds of GPU CatBoost depth=5, lr=0.025, l2=8.0)
      3. bagv2_cat_d6_s2 (2 seeds of GPU CatBoost depth=6, lr=0.025, l2=8.0) + bagv2_cat_d5d6_s6
      4. bagv2_xgb_d2_s5 (5 seeds of CUDA hist depth=2 XGBoost, lr=0.015, colsample=0.45, mcw=8)
      5. bagv2_res_mlp_s4 (4 seeds of GhostBatchNorm Residual Bottleneck MLP [384, 192], SiLU,
         Dropout 0.25, WD 1e-3, initialized at exact z_glm with 0.25-epoch best-AUC checkpointing)
      6. bagv2_lgb_l4_s5 (5 seeds of 4-leaf LightGBM, lr=0.015, colsample=0.45, shared pre-binned Dataset)

Slug: tanluu/s6e11-gpu-glmboost-bag-v2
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
from scipy.special import expit
from scipy.stats import ks_2samp, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

T0 = time.time()
KERNEL_SLUG = "tanluu/s6e11-gpu-glmboost-bag-v2"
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
FLOATS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1 = ["velocity_score", "merchant_risk_score"]

JOINT_CANDIDATES = [
    ("j_category_risk", ("merchant_category", "merchant_risk_score")),
    ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
    ("j_category_amount", ("merchant_category", "q:amount_usd")),
    ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
    ("j_category_age", ("merchant_category", "customer_age")),
    ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
    ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
    ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
    ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
    ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
    ("j_age_cardage", ("customer_age", "card_age_months")),
    ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
    ("j_txn_age", ("txn_count_last_24h", "customer_age")),
]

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


def logit_safe(p: np.ndarray) -> np.ndarray:
    c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def save_member_outputs(
    name: str,
    oof_margin: np.ndarray,
    foldavg_margin: np.ndarray,
    refit_margin: np.ndarray,
    y: np.ndarray,
    folds: list,
    best_iters: list,
    refit_iter: int,
    n_seeds: int,
    elapsed_sec: float,
    smoke: bool = False,
):
    oof_prob = expit(np.clip(oof_margin.astype(np.float64), -30.0, 30.0))
    favg_prob = expit(np.clip(foldavg_margin.astype(np.float64), -30.0, 30.0))
    refit_prob = expit(np.clip(refit_margin.astype(np.float64), -30.0, 30.0))

    n_te = len(favg_prob)
    r_exact = 0.5 * (rankdata(foldavg_margin) / n_te) + 0.5 * (rankdata(refit_margin) / n_te)
    natural_test_pool = np.sort(0.5 * favg_prob + 0.5 * refit_prob)
    test_prob = np.interp(
        (rankdata(r_exact) - 0.5) / n_te,
        (np.arange(n_te, dtype=np.float64) + 0.5) / n_te,
        natural_test_pool,
    ).astype(np.float64)

    if not smoke:
        assert oof_prob.shape == (NTR_EXPECTED,), f"{name} OOF shape mismatch: {oof_prob.shape}"
        assert test_prob.shape == (NTE_EXPECTED,), f"{name} Test shape mismatch: {test_prob.shape}"
    assert oof_prob.dtype == np.float64 and test_prob.dtype == np.float64
    assert np.isfinite(oof_prob).all(), f"{name} OOF has NaN/Inf"
    assert np.isfinite(test_prob).all(), f"{name} Test has NaN/Inf"

    pooled_auc = float(roc_auc_score(y, oof_prob))
    fold_aucs = [float(roc_auc_score(y[b], oof_prob[b])) for _, b in folds]
    mean_fold_auc = float(np.mean(fold_aucs))
    ks_val = float(ks_2samp(oof_prob, test_prob).statistic)
    sp_refit = float(pd.Series(foldavg_margin).corr(pd.Series(refit_margin), method="spearman"))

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
        f"KS: {ks_val:.4f} | Refit Spearman: {sp_refit:.5f} | Time: {elapsed_sec:.1f}s"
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
    return None


def build_exact_catboost_glm_v1_keys(
    full: pd.DataFrame,
    train_path: str,
    test_path: str,
    y: np.ndarray,
    ntr: int,
    nte: int,
    smoke: bool = False,
):
    """
    Replicates the EXACT single-scale feature key matrix of `tanluu/s6e11-gpu-catboost-glm-v1`
    (84 base keys + G-test validated joint keys = 92 keys, numeric v_ + raw-CSV GPT-2 BPE sub-tokens).
    """
    K = {}
    for c in FEATS:
        K[f"v_{c}"] = full[c].astype(str).values if c in CATS else full[c].values
    for c in FLOATS:
        x = full[c].values
        K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
        K[f"int_{c}"] = np.floor(x).astype(np.int64)
        K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
        K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
    for c in FLOATS:
        i_str = pd.Series(np.floor(full[c].values).astype(np.int64)).astype(str)
        K[f"l1_{c}"] = (i_str.str.len() * 10 + i_str.str[0].astype(int)).values
        K[f"l2_{c}"] = (i_str.str.len() * 100 + i_str.str[:2].astype(int)).values

    gpt2 = load_gpt2_tokenizer()
    read_kw = dict(usecols=FLOATS, dtype=str, keep_default_na=False)
    if smoke:
        str_tr = pd.read_csv(train_path, nrows=ntr, **read_kw)
        str_te = pd.read_csv(test_path, nrows=nte, **read_kw)
    else:
        str_tr = pd.read_csv(train_path, **read_kw)
        str_te = pd.read_csv(test_path, **read_kw)
    STR = pd.concat([str_tr, str_te], ignore_index=True)
    del str_tr, str_te

    TOK = None
    if gpt2 is not None:
        TOK = {}
        for c in FLOATS:
            uniq = STR[c].unique()
            tmap = {v: gpt2.encode(" " + v).tokens for v in uniq}
            p = TOK[c] = STR[c].map(tmap)
            K[f"t1_{c}"] = p.str[0].values
            K[f"t2_{c}"] = p.map(lambda t: t[1] if len(t) > 1 else "").values
            K[f"tl_{c}"] = p.str[-1].values
            K[f"tn_{c}"] = p.str.len().values
        log("Extracted GPT-2 BPE sub-token keys across all 6 float columns")
    else:
        log("WARNING: GPT-2 tokenizer unavailable, proceeding without BPE keys")

    knames = list(K.keys())
    codes = [pd.factorize(pd.Series(K[n]), use_na_sentinel=False)[0].astype(np.int32) for n in knames]
    KMAT_base = np.column_stack(codes)
    NCAT_base = np.array([int(c.max()) + 1 for c in codes], dtype=np.int32)
    n_base = KMAT_base.shape[1]
    del K, codes
    gc.collect()

    # Exact G-test likelihood-ratio scan for 2-way joint keys (on train[:ntr] only)
    lgt1 = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def joint_col(df, col_spec):
        if col_spec.startswith("q:"):
            col_vals = df[col_spec[2:]].values
            edges = np.unique(np.quantile(col_vals[:ntr], np.linspace(0.0, 1.0, 11)))
            return np.digitize(col_vals, edges[1:-1])
        return df[col_spec]

    def joint_code(df, cols):
        acc = np.zeros(len(df), dtype=np.int64)
        for col_spec in cols:
            u = pd.factorize(pd.Series(joint_col(df, col_spec)), use_na_sentinel=False)[0].astype(np.int64)
            acc = acc * (int(u.max()) + 1) + u
        return pd.factorize(pd.Series(acc), use_na_sentinel=False)[0].astype(np.int32)

    kept_jcodes = []
    kept_jnames = []
    for name, cols in JOINT_CANDIDATES:
        jc = joint_code(full, cols)
        k_tr = jc[:ntr]
        add = np.full(ntr, -(len(cols) - 1) * lgt1(y.mean()), dtype=np.float64)
        dof = 0
        for col_spec in cols:
            u = pd.factorize(pd.Series(joint_col(full, col_spec)), use_na_sentinel=False)[0][:ntr]
            p_u = np.bincount(u, weights=y) / np.maximum(np.bincount(u), 1)
            add += lgt1(p_u)[u]
            dof += int(u.max())
        s = np.bincount(k_tr, weights=y)
        n = np.bincount(k_tr)
        r = np.bincount(k_tr, weights=1.0 / (1.0 + np.exp(-add))) / np.maximum(n, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(s > 0, s * np.log(s / (n * r)), 0.0) + np.where(
                n > s, (n - s) * np.log((n - s) / (n * (1.0 - r))), 0.0
            )
        G_stat = 2.0 * float(np.nansum(g))
        df_stat = int((n > 0).sum()) - 1 - dof
        if G_stat > 1.2 * df_stat or (smoke and len(kept_jcodes) < 4):
            kept_jnames.append(name)
            kept_jcodes.append(jc)

    KMAT = np.column_stack([KMAT_base] + kept_jcodes) if kept_jcodes else KMAT_base
    NCAT = np.append(NCAT_base, [int(jc.max()) + 1 for jc in kept_jcodes]).astype(np.int32)
    knames += kept_jnames
    log(f"Built KMAT {KMAT.shape} ({n_base} base keys + {len(kept_jnames)} joint keys: {kept_jnames})")

    GROUPS, MARKOV = None, None
    if TOK is not None:
        dec = lambda c: STR[c].str.split(".").str[1].fillna("").astype(str)
        lit = lambda c: TOK[c].map(lambda t: t[t.index(".") - 1] if ("." in t and t.index(".") > 0) else t[-1])
        GROUPS = []
        for mem, fn in [(POOL2, dec), (POOL2, lambda c: dec(c).str[:1]), (POOL1, dec), (POOL1, lit)]:
            v = pd.concat([fn(c) for c in mem], ignore_index=True)
            GROUPS.append(
                pd.factorize(v, use_na_sentinel=False)[0].astype(np.int32).reshape(len(mem), -1).T.copy()
            )
        MARKOV = [pd.factorize(lit(c) + "|" + dec(c), use_na_sentinel=False)[0].astype(np.int32) for c in POOL2]
        log(f"Built {len(GROUPS)} cross-field token groups and {len(MARKOV)} Markov keys")

    del STR, TOK
    gc.collect()
    return KMAT, NCAT, GROUPS, MARKOV


def te_fold_6seed_10fold_single_scale(
    a: np.ndarray,
    b: np.ndarray,
    KMAT: np.ndarray,
    NCAT: np.ndarray,
    y: np.ndarray,
    ntr: int,
    smooth: float = 20.0,
    inner: int = 10,
    seeds: tuple = (0, 1, 2, 3, 4, 5),
):
    """
    Exact 6-seed (0..5) x 10-fold inner cross-fitted single-scale TE (smooth=20.0)
    via O(N/10) held-out bincount subtraction. Zero extra collinear columns!
    """
    ya = y[a].astype(np.float64)
    len_a = len(ya)
    sum_ya = float(ya.sum())
    prior_out = sum_ya / len_a

    Ka, Kb, Kt = KMAT[a], KMAT[b], KMAT[ntr:]
    n_keys = KMAT.shape[1]

    Ea = np.empty(Ka.shape, dtype=np.float32)
    Eb = np.empty(Kb.shape, dtype=np.float32)
    Et = np.empty(Kt.shape, dtype=np.float32)

    inner_splits = []
    for sd in seeds:
        skf = StratifiedKFold(inner, shuffle=True, random_state=sd)
        held_list = []
        for _, held in skf.split(np.zeros(len_a, dtype=np.int8), ya):
            yh = ya[held]
            p_in = (sum_ya - float(yh.sum())) / (len_a - len(yh))
            held_list.append((held, yh, p_in))
        inner_splits.append(held_list)

    w_seed = 1.0 / len(seeds)

    for j in range(n_keys):
        nc = int(NCAT[j])
        kj = Ka[:, j]
        s_full = np.bincount(kj, weights=ya, minlength=nc)
        n_full = np.bincount(kj, minlength=nc)

        col_acc = np.zeros(len_a, dtype=np.float32)
        for held_list in inner_splits:
            for held, yh, p_in in held_list:
                kh = kj[held]
                s_h = np.bincount(kh, weights=yh, minlength=nc)
                n_h = np.bincount(kh, minlength=nc)
                s_in = s_full[kh] - s_h[kh]
                n_in = n_full[kh] - n_h[kh]
                col_acc[held] += w_seed * ((s_in + p_in * smooth) / (n_in + smooth)).astype(np.float32)
        Ea[:, j] = col_acc

        r_out = ((s_full + prior_out * smooth) / (n_full + smooth)).astype(np.float32)
        if len(b) > 0:
            Eb[:, j] = r_out[Kb[:, j]]
        Et[:, j] = r_out[Kt[:, j]]

    return Ea, Eb, Et


def gen_encode(
    i_idx: np.ndarray,
    o_idx: np.ndarray,
    y: np.ndarray,
    GROUPS: list,
    MARKOV: list,
    m0: float = 50.0,
    m1: float = 2000.0,
    m2: float = 200.0,
) -> np.ndarray:
    yi = y[i_idx].astype(np.float64)
    prior = float(yi.mean())
    cols, field0 = [], []
    for g, C in enumerate(GROUPS):
        ncat = int(C.max()) + 1
        s = [np.bincount(C[i_idx, j], weights=yi, minlength=ncat) for j in range(C.shape[1])]
        n = [np.bincount(C[i_idx, j], minlength=ncat) for j in range(C.shape[1])]
        pool = (sum(s) + prior * m0) / (sum(n) + m0)
        for j in range(C.shape[1]):
            h = ((s[j] + m1 * pool) / (n[j] + m1))[C[o_idx, j]]
            cols.append(h)
            if g == 0:
                field0.append(h)
    for j, M in enumerate(MARKOV):
        ncat = int(M.max()) + 1
        s = np.bincount(M[i_idx], weights=yi, minlength=ncat)
        n = np.bincount(M[i_idx], minlength=ncat)
        cols.append((s[M[o_idx]] + m2 * field0[j]) / (n[M[o_idx]] + m2))
    return np.column_stack(cols).astype(np.float32)


def gen_fold_6seed_10fold(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    GROUPS: list,
    MARKOV: list,
    ntr: int,
    nte: int,
    inner: int = 10,
    seeds: tuple = (0, 1, 2, 3, 4, 5),
):
    ya = y[a].astype(np.float64)
    len_a = len(ya)
    sum_ya = float(ya.sum())
    m0, m1, m2 = 50.0, 2000.0, 200.0

    g_ncats = [int(C.max()) + 1 for C in GROUPS]
    g_s_full = [[np.bincount(C[a, j], weights=ya, minlength=nc) for j in range(C.shape[1])] for C, nc in zip(GROUPS, g_ncats)]
    g_n_full = [[np.bincount(C[a, j], minlength=nc) for j in range(C.shape[1])] for C, nc in zip(GROUPS, g_ncats)]

    m_ncats = [int(M.max()) + 1 for M in MARKOV]
    m_s_full = [np.bincount(M[a], weights=ya, minlength=nc) for M, nc in zip(MARKOV, m_ncats)]
    m_n_full = [np.bincount(M[a], minlength=nc) for M, nc in zip(MARKOV, m_ncats)]

    n_out_cols = sum(C.shape[1] for C in GROUPS) + len(MARKOV)
    Ga = np.zeros((len_a, n_out_cols), dtype=np.float32)
    w_seed = 1.0 / len(seeds)

    for sd in seeds:
        skf = StratifiedKFold(inner, shuffle=True, random_state=sd)
        for _, held in skf.split(np.zeros(len_a, dtype=np.int8), ya):
            yh = ya[held]
            p_in = (sum_ya - float(yh.sum())) / (len_a - len(yh))
            rows_h = a[held]
            cols_h, field0_h = [], []
            for g_idx, (C, nc) in enumerate(zip(GROUPS, g_ncats)):
                s_in = [g_s_full[g_idx][j] - np.bincount(C[rows_h, j], weights=yh, minlength=nc) for j in range(C.shape[1])]
                n_in = [g_n_full[g_idx][j] - np.bincount(C[rows_h, j], minlength=nc) for j in range(C.shape[1])]
                pool = (sum(s_in) + p_in * m0) / (sum(n_in) + m0)
                for j in range(C.shape[1]):
                    h_col = ((s_in[j] + m1 * pool) / (n_in[j] + m1))[C[rows_h, j]]
                    cols_h.append(h_col)
                    if g_idx == 0:
                        field0_h.append(h_col)
            for j, (M, nc) in enumerate(zip(MARKOV, m_ncats)):
                mh = M[rows_h]
                s_in_m = m_s_full[j] - np.bincount(mh, weights=yh, minlength=nc)
                n_in_m = m_n_full[j] - np.bincount(mh, minlength=nc)
                cols_h.append((s_in_m[mh] + m2 * field0_h[j]) / (n_in_m[mh] + m2))
            Ga[held] += w_seed * np.column_stack(cols_h).astype(np.float32)

    target_rows = np.concatenate([b, np.arange(ntr, ntr + nte)])
    E_out = gen_encode(a, target_rows, y, GROUPS, MARKOV, m0=m0, m1=m1, m2=m2)
    return Ga, E_out[: len(b)], E_out[len(b) :]


def _worker_catboost_jobs(
    gpu_id: str,
    job_specs: list,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    Runs assigned CatBoost (job_tag, depth, lr, l2_reg, seed, base_glm) jobs on gpu_id.
    Uses exact `catboost-glm-v1` GPU parameters (default GPU bootstrap, no forced Bernoulli override).
    """
    from catboost import CatBoostClassifier, CatBoostError, Pool
    import torch

    use_gpu = bool(torch.cuda.is_available()) and not smoke
    y = np.load(os.path.join(cache_dir, "y.npy"))
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    ONEHOT = np.load(os.path.join(cache_dir, "ONEHOT.npy"), mmap_mode="r")
    KCNT = np.load(os.path.join(cache_dir, "KCNT.npy"), mmap_mode="r")
    flag_pat = np.load(os.path.join(cache_dir, "flag_pat.npy"), mmap_mode="r")
    GLMZ = np.load(os.path.join(cache_dir, "GLMZ.npz"))
    has_gen = os.path.exists(os.path.join(cache_dir, "gen_0_a.npy"))

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    def assemble_cb(f_tag: str, part: str, idx: np.ndarray) -> np.ndarray:
        ea = np.load(os.path.join(cache_dir, f"ea_{f_tag}_{part}.npy"))
        blocks = [RAWV[idx], flag_pat[idx], ONEHOT[idx], ea]
        if has_gen:
            ga = np.load(os.path.join(cache_dir, f"gen_{f_tag}_{part}.npy"))
            blocks.append(ga)
        blocks.append(KCNT[idx])
        return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)

    for out_tag, depth, lr, l2_reg, sd, base_glm in job_specs:
        t_j = time.time()
        oof_s = np.zeros(ntr, dtype=np.float64)
        favg_s = np.zeros(nte, dtype=np.float64)
        iters_s = []

        for f_idx, (a, b) in enumerate(folds):
            Xa = assemble_cb(str(f_idx), "a", a)
            Xb = assemble_cb(str(f_idx), "b", b)
            Xt = assemble_cb(str(f_idx), "t", test_idx)
            za = GLMZ[f"{base_glm}_{f_idx}_za"]
            zb = GLMZ[f"{base_glm}_{f_idx}_zb"]
            zt = GLMZ[f"{base_glm}_{f_idx}_zt"]

            p_tr = Pool(data=Xa, label=y[a].astype(np.float32), baseline=za)
            p_va = Pool(data=Xb, label=y[b].astype(np.float32), baseline=zb)
            p_te = Pool(data=Xt, baseline=zt)

            cb_params = dict(
                iterations=20 if smoke else 20000,
                learning_rate=lr,
                depth=depth,
                l2_leaf_reg=l2_reg,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=10 if smoke else 250,
                random_seed=sd + f_idx,
                task_type="GPU" if use_gpu else "CPU",
                verbose=False,
            )
            if use_gpu:
                cb_params["devices"] = gpu_id

            try:
                cb = CatBoostClassifier(**cb_params)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)
            except CatBoostError:
                cb_params["eval_metric"] = "Logloss"
                cb = CatBoostClassifier(**cb_params)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)

            best_it = max(1, int(cb.get_best_iteration()) + 1)
            iters_s.append(best_it)
            oof_s[b] = cb.predict(p_va, prediction_type="RawFormulaVal")
            favg_s += cb.predict(p_te, prediction_type="RawFormulaVal") / len(folds)
            del Xa, Xb, Xt, p_tr, p_va, p_te, cb
            gc.collect()

        n_refit = max(5 if smoke else 10, int(round(np.mean(iters_s) * 1.25)))
        Xa_all = assemble_cb("all", "a", all_idx)
        Xt_all = assemble_cb("all", "t", test_idx)
        p_all = Pool(data=Xa_all, label=y.astype(np.float32), baseline=GLMZ[f"{base_glm}_all_za"])
        p_te_all = Pool(data=Xt_all, baseline=GLMZ[f"{base_glm}_all_zt"])

        ref_params = dict(
            iterations=n_refit,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=l2_reg,
            loss_function="Logloss",
            random_seed=sd,
            task_type="GPU" if use_gpu else "CPU",
            verbose=False,
        )
        if use_gpu:
            ref_params["devices"] = gpu_id
        cb_ref = CatBoostClassifier(**ref_params)
        cb_ref.fit(p_all)
        ref_s = cb_ref.predict(p_te_all, prediction_type="RawFormulaVal")
        del Xa_all, Xt_all, p_all, p_te_all, cb_ref
        gc.collect()

        out_base = os.path.join(cache_dir, out_tag)
        np.save(f"{out_base}_oof.npy", oof_s)
        np.save(f"{out_base}_favg.npy", favg_s)
        np.save(f"{out_base}_refit.npy", ref_s)
        with open(f"{out_base}_meta.json", "w") as f:
            json.dump({"iters": iters_s, "refit_iter": n_refit}, f)
        print(
            f"[{time.time() - T0:7.1f}s] CatBoost {out_tag} (d={depth}, seed={sd}, {base_glm}, gpu={gpu_id}) | "
            f"OOF AUC: {roc_auc_score(y, oof_s):.6f} | refit_it={n_refit} | {time.time() - t_j:.1f}s",
            flush=True,
        )


def _worker_xgb_seeds(
    device_str: str,
    seeds_specs: list,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    import xgboost as xgb

    y = np.load(os.path.join(cache_dir, "y.npy"))
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    KCNT = np.load(os.path.join(cache_dir, "KCNT.npy"), mmap_mode="r")
    flag_pat = np.load(os.path.join(cache_dir, "flag_pat.npy"), mmap_mode="r")
    GLMZ = np.load(os.path.join(cache_dir, "GLMZ.npz"))

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    def assemble_tree(f_tag: str, part: str, idx: np.ndarray) -> np.ndarray:
        ea = np.load(os.path.join(cache_dir, f"ea_{f_tag}_{part}.npy"))
        return np.ascontiguousarray(
            np.hstack([RAWV[idx], ea, KCNT[idx], flag_pat[idx]]),
            dtype=np.float32,
        )

    oof_by_tag = {tag: np.zeros(ntr, dtype=np.float64) for tag, _, _ in seeds_specs}
    favg_by_tag = {tag: np.zeros(nte, dtype=np.float64) for tag, _, _ in seeds_specs}
    iters_by_tag = {tag: [] for tag, _, _ in seeds_specs}

    base_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.015,
        "max_depth": 2,
        "subsample": 0.8,
        "colsample_bytree": 0.45,
        "min_child_weight": 8,
        "reg_lambda": 1.0,
        "max_bin": 256,
        "tree_method": "hist",
        "device": device_str,
    }
    if device_str == "cpu":
        base_params.pop("device", None)
        base_params["nthread"] = NJOBS

    for f_idx, (a, b) in enumerate(folds):
        Xa = assemble_tree(str(f_idx), "a", a)
        Xb = assemble_tree(str(f_idx), "b", b)
        Xt = assemble_tree(str(f_idx), "t", test_idx)
        dtr = xgb.DMatrix(Xa, label=y[a])
        dva = xgb.DMatrix(Xb, label=y[b])
        dte = xgb.DMatrix(Xt)

        for tag, sd, base_glm in seeds_specs:
            dtr.set_base_margin(GLMZ[f"{base_glm}_{f_idx}_za"])
            dva.set_base_margin(GLMZ[f"{base_glm}_{f_idx}_zb"])
            dte.set_base_margin(GLMZ[f"{base_glm}_{f_idx}_zt"])
            bst = xgb.train(
                dict(base_params, seed=sd + f_idx),
                dtr,
                num_boost_round=20 if smoke else 20000,
                evals=[(dva, "val")],
                early_stopping_rounds=10 if smoke else 300,
                verbose_eval=False,
            )
            best_it = int(bst.best_iteration) + 1
            iters_by_tag[tag].append(best_it)
            oof_by_tag[tag][b] = bst.predict(dva, iteration_range=(0, best_it), output_margin=True)
            favg_by_tag[tag] += bst.predict(dte, iteration_range=(0, best_it), output_margin=True) / len(folds)
            del bst
        del Xa, Xb, Xt, dtr, dva, dte
        gc.collect()

    Xa_all = assemble_tree("all", "a", all_idx)
    Xt_all = assemble_tree("all", "t", test_idx)
    d_all = xgb.DMatrix(Xa_all, label=y)
    d_te_all = xgb.DMatrix(Xt_all)

    for tag, sd, base_glm in seeds_specs:
        n_ref = max(5 if smoke else 10, int(round(np.mean(iters_by_tag[tag]) * 1.25)))
        d_all.set_base_margin(GLMZ[f"{base_glm}_all_za"])
        d_te_all.set_base_margin(GLMZ[f"{base_glm}_all_zt"])
        bst_r = xgb.train(dict(base_params, seed=sd), d_all, num_boost_round=n_ref, verbose_eval=False)
        ref_s = bst_r.predict(d_te_all, output_margin=True)
        out_base = os.path.join(cache_dir, tag)
        np.save(f"{out_base}_oof.npy", oof_by_tag[tag])
        np.save(f"{out_base}_favg.npy", favg_by_tag[tag])
        np.save(f"{out_base}_refit.npy", ref_s)
        with open(f"{out_base}_meta.json", "w") as f:
            json.dump({"iters": iters_by_tag[tag], "refit_iter": n_ref}, f)
        print(
            f"[{time.time() - T0:7.1f}s] XGB {tag} (seed={sd}, {base_glm}, {device_str}) | "
            f"OOF AUC: {roc_auc_score(y, oof_by_tag[tag]):.6f} | refit_it={n_ref}",
            flush=True,
        )
        del bst_r
    del Xa_all, Xt_all, d_all, d_te_all
    gc.collect()


def _worker_res_mlp_seeds(
    device_str: str,
    seeds_specs: list,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
):
    """
    GhostBatchNorm (GBN) Residual Bottleneck MLP (`hidden=[384, 192]`, SiLU, Dropout 0.25, WD 1e-3)
    initialized at exact `z_glm` via zero-init final layer: `logit = z_glm + residual_mlp(X_glm_scaled)`.
    Evaluates validation ROC-AUC at ep=0.0 AND every 0.25 epoch (RAW & EMA), plus 1.25x 700k refit!
    """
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
                out = [self.bn(c) if c.size(0) > 1 else F.batch_norm(
                    c, self.bn.running_mean, self.bn.running_var, self.bn.weight, self.bn.bias, False
                ) for c in chunks]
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
            # Small non-zero output weights + learnable residual gate so hidden layers receive
            # immediate step-1 gradients while initial perturbation around z_glm is < 0.01 logit!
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
    def predict_margin(m: nn.Module, X_gpu: torch.Tensor, z_gpu: torch.Tensor, bs_eval: int = 8192) -> np.ndarray:
        m.eval()
        out = torch.empty(X_gpu.size(0), dtype=torch.float32, device=X_gpu.device)
        for s in range(0, X_gpu.size(0), bs_eval):
            e = min(X_gpu.size(0), s + bs_eval)
            out[s:e] = m(X_gpu[s:e], z_gpu[s:e])
        return out.cpu().numpy().astype(np.float64)

    dev = torch.device(device_str)
    y = np.load(os.path.join(cache_dir, "y.npy"))
    CONT_STATIC = np.load(os.path.join(cache_dir, "MLP_STATIC.npy"), mmap_mode="r")
    GLMZ = np.load(os.path.join(cache_dir, "GLMZ.npz"))
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    bs = 128 if smoke else 1024
    vbs = 32 if smoke else 128
    n_epochs = 2 if smoke else 4

    def build_fold_scaled(f_tag: str, a_idx: np.ndarray, b_idx: np.ndarray):
        za_feat = np.load(os.path.join(cache_dir, f"za_scaled_{f_tag}_a.npy"))
        zt_feat = np.load(os.path.join(cache_dir, f"za_scaled_{f_tag}_t.npy"))
        z_cnt_a = GLMZ[f"bagv2_glm_cnt_{f_tag}_za"][:, None].astype(np.float32)
        z_gen_a = GLMZ[f"bagv2_glm_gen_{f_tag}_za"][:, None].astype(np.float32)
        z_cnt_t = GLMZ[f"bagv2_glm_cnt_{f_tag}_zt"][:, None].astype(np.float32)
        z_gen_t = GLMZ[f"bagv2_glm_gen_{f_tag}_zt"][:, None].astype(np.float32)

        raw_a = np.hstack([za_feat, CONT_STATIC[a_idx], z_cnt_a, z_gen_a])
        raw_t = np.hstack([zt_feat, CONT_STATIC[test_idx], z_cnt_t, z_gen_t])

        mean_a = raw_a.mean(axis=0, keepdims=True)
        std_a = raw_a.std(axis=0, keepdims=True) + 1e-6
        Xa = np.clip((raw_a - mean_a) / std_a, -8.0, 8.0).astype(np.float32)
        Xt = np.clip((raw_t - mean_a) / std_a, -8.0, 8.0).astype(np.float32)

        Xb = None
        if len(b_idx) > 0:
            zb_feat = np.load(os.path.join(cache_dir, f"za_scaled_{f_tag}_b.npy"))
            z_cnt_b = GLMZ[f"bagv2_glm_cnt_{f_tag}_zb"][:, None].astype(np.float32)
            z_gen_b = GLMZ[f"bagv2_glm_gen_{f_tag}_zb"][:, None].astype(np.float32)
            raw_b = np.hstack([zb_feat, CONT_STATIC[b_idx], z_cnt_b, z_gen_b])
            Xb = np.clip((raw_b - mean_a) / std_a, -8.0, 8.0).astype(np.float32)
        return Xa, Xb, Xt

    oof_by_tag = {tag: np.zeros(ntr, dtype=np.float64) for tag, _, _ in seeds_specs}
    favg_by_tag = {tag: np.zeros(nte, dtype=np.float64) for tag, _, _ in seeds_specs}
    steps_by_tag = {tag: [] for tag, _, _ in seeds_specs}

    for f_idx, (a, b) in enumerate(folds):
        Xa_np, Xb_np, Xt_np = build_fold_scaled(str(f_idx), a, b)
        Xa_g = torch.as_tensor(Xa_np, device=dev)
        Xb_g = torch.as_tensor(Xb_np, device=dev)
        Xt_g = torch.as_tensor(Xt_np, device=dev)
        ya_g = torch.as_tensor(y[a], dtype=torch.float32, device=dev)
        d_in = Xa_np.shape[1]
        del Xa_np, Xb_np, Xt_np

        for tag, sd, base_glm in seeds_specs:
            random.seed(sd * 100 + f_idx)
            np.random.seed(sd * 100 + f_idx)
            torch.manual_seed(sd * 100 + f_idx)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(sd * 100 + f_idx)

            za_g = torch.as_tensor(GLMZ[f"{base_glm}_{f_idx}_za"], dtype=torch.float32, device=dev)
            zb_np = GLMZ[f"{base_glm}_{f_idx}_zb"].astype(np.float64)
            zb_g = torch.as_tensor(zb_np, dtype=torch.float32, device=dev)
            zt_g = torch.as_tensor(GLMZ[f"{base_glm}_{f_idx}_zt"], dtype=torch.float32, device=dev)

            model = ResidualGBNMLP(d_in=d_in, vbs=vbs).to(dev)
            ema_model = copy.deepcopy(model).eval()
            opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)

            steps_per_ep = max(4, len(a) // bs)
            quarter_steps = max(1, steps_per_ep // 4)
            total_steps = steps_per_ep * n_epochs
            rng = np.random.RandomState(sd * 1000 + f_idx)

            # Initialize best checkpoint at exact step 0 (z_glm baseline)!
            best_auc = float(roc_auc_score(y[b], zb_np))
            best_val_margin = zb_np.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_step = 0
            g_step = 0

            def eval_ckpt():
                nonlocal best_auc, best_val_margin, best_state, best_step
                vm_raw = predict_margin(model, Xb_g, zb_g)
                vm_ema = predict_margin(ema_model, Xb_g, zb_g)
                auc_raw = float(roc_auc_score(y[b], vm_raw))
                auc_ema = float(roc_auc_score(y[b], vm_ema))
                if auc_ema >= auc_raw and auc_ema > best_auc + 1e-7:
                    best_auc = auc_ema
                    best_val_margin = vm_ema
                    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                    best_step = g_step
                elif auc_raw > best_auc + 1e-7:
                    best_auc = auc_raw
                    best_val_margin = vm_raw
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_step = g_step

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
                        eval_ckpt()
                        model.train()

            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            oof_by_tag[tag][b] = best_val_margin
            favg_by_tag[tag] += predict_margin(model, Xt_g, zt_g) / len(folds)
            steps_by_tag[tag].append(best_step)
            del model, ema_model, opt, best_state

        del Xa_g, Xb_g, Xt_g, ya_g
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 1.25x 700k Multi-Seed Full-Data Refits
    Xa_all_np, _, Xt_all_np = build_fold_scaled("all", all_idx, np.empty(0, dtype=np.int64))
    Xa_all_g = torch.as_tensor(Xa_all_np, device=dev)
    Xt_all_g = torch.as_tensor(Xt_all_np, device=dev)
    y_all_g = torch.as_tensor(y, dtype=torch.float32, device=dev)
    d_in_all = Xa_all_np.shape[1]
    del Xa_all_np, Xt_all_np

    for tag, sd, base_glm in seeds_specs:
        mean_best_step = float(np.mean(steps_by_tag[tag]))
        n_ref_steps = int(round(mean_best_step * 1.25))
        za_all_g = torch.as_tensor(GLMZ[f"{base_glm}_all_za"], dtype=torch.float32, device=dev)
        zt_all_np = GLMZ[f"{base_glm}_all_zt"].astype(np.float64)
        zt_all_g = torch.as_tensor(zt_all_np, dtype=torch.float32, device=dev)

        if n_ref_steps <= 0:
            ref_s = zt_all_np
        else:
            torch.manual_seed(sd)
            model_r = ResidualGBNMLP(d_in=d_in_all, vbs=vbs).to(dev)
            ema_r = copy.deepcopy(model_r).eval()
            opt_r = torch.optim.AdamW(model_r.parameters(), lr=7e-4, weight_decay=1e-3)
            rng_r = np.random.RandomState(sd * 999)
            steps_ep_all = max(4, ntr // bs)
            total_sched_steps = max(n_ref_steps, int(round(steps_ep_all * n_epochs * 1.25)))
            model_r.train()
            step_c = 0
            while step_c < n_ref_steps:
                perm = torch.as_tensor(rng_r.permutation(ntr)[: steps_ep_all * bs], dtype=torch.long, device=dev)
                batches = perm.view(steps_ep_all, bs)
                for s in range(steps_ep_all):
                    if step_c >= n_ref_steps:
                        break
                    step_c += 1
                    prog = step_c / max(1, total_sched_steps)
                    opt_r.param_groups[0]["lr"] = 7e-4 * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    bi = batches[s]
                    opt_r.zero_grad(set_to_none=True)
                    lg = model_r(Xa_all_g[bi], za_all_g[bi])
                    loss = F.binary_cross_entropy_with_logits(lg, y_all_g[bi])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model_r.parameters(), 1.0)
                    opt_r.step()
                    update_ema(ema_r, model_r, 0.992)
            ref_s = predict_margin(ema_r, Xt_all_g, zt_all_g)
            del model_r, ema_r, opt_r

        out_base = os.path.join(cache_dir, tag)
        np.save(f"{out_base}_oof.npy", oof_by_tag[tag])
        np.save(f"{out_base}_favg.npy", favg_by_tag[tag])
        np.save(f"{out_base}_refit.npy", ref_s)
        with open(f"{out_base}_meta.json", "w") as f:
            json.dump({"iters": steps_by_tag[tag], "refit_iter": n_ref_steps}, f)
        print(
            f"[{time.time() - T0:7.1f}s] ResGBN-MLP {tag} (seed={sd}, {base_glm}, {device_str}) | "
            f"OOF AUC: {roc_auc_score(y, oof_by_tag[tag]):.6f} | steps={steps_by_tag[tag]}",
            flush=True,
        )

    del Xa_all_g, Xt_all_g, y_all_g
    gc.collect()


def aggregate_and_save_tags(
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
    save_member_outputs(
        name=member_name,
        oof_margin=np.mean(oofs, axis=0),
        foldavg_margin=np.mean(favgs, axis=0),
        refit_margin=np.mean(refits, axis=0),
        y=y,
        folds=folds,
        best_iters=mean_iters,
        refit_iter=mean_refit,
        n_seeds=len(tags),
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

    KMAT, NCAT, GROUPS, MARKOV = build_exact_catboost_glm_v1_keys(
        full, train_path, test_path, y, ntr, nte, smoke=smoke
    )
    KCNT = np.column_stack([np.bincount(KMAT[:, j])[KMAT[:, j]] for j in range(KMAT.shape[1])]).astype(np.float32)

    RAW = full[NUMS + FLAGS].copy()
    for c in CATS:
        RAW[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
    for c in FLOATS:
        RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
    CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
    RAWV = RAW.values.astype(np.float32)

    flag_pat = np.zeros((len(full), 1), dtype=np.float32)
    for m_idx, fc in enumerate(FLAGS):
        flag_pat[:, 0] += full[fc].values.astype(np.float32) * (2**m_idx)

    ONEHOT = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
    BASE = np.hstack([full[FLAGS].values.astype(np.float32), ONEHOT])
    LOGC = np.log1p(KCNT)
    LOGC_norm = ((LOGC - LOGC.mean(0)) / (LOGC.std(0) + 1e-6)).astype(np.float32)
    BASEC = np.hstack([BASE, LOGC_norm])

    # Static continuous + categorical + density features for GBN Residual MLP
    skew_log = np.column_stack([np.log1p(np.maximum(full[c].values.astype(np.float32), 0.0)) for c in SKEW_NUMS])
    MLP_STATIC = np.hstack([
        LOGC_norm,
        full[NUMS].values.astype(np.float32),
        skew_log.astype(np.float32),
        full[FLAGS].values.astype(np.float32),
        ONEHOT,
    ]).astype(np.float32)

    del RAW, full, LOGC, LOGC_norm, skew_log
    gc.collect()

    cache_dir = os.path.join(OUT_DIR if smoke else "/tmp", "s6e11_glmboost_bag_v2_cache")
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "y.npy"), y)
    np.save(os.path.join(cache_dir, "RAWV.npy"), RAWV)
    np.save(os.path.join(cache_dir, "ONEHOT.npy"), ONEHOT)
    np.save(os.path.join(cache_dir, "KCNT.npy"), KCNT)
    np.save(os.path.join(cache_dir, "flag_pat.npy"), flag_pat)
    np.save(os.path.join(cache_dir, "MLP_STATIC.npy"), MLP_STATIC)
    del ONEHOT, MLP_STATIC
    gc.collect()

    ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
    SPLITS = list(enumerate(FOLDS)) + [("all", ALL_SPLIT)]
    enc_seeds = (0, 1) if smoke else (0, 1, 2, 3, 4, 5)
    enc_inner = 5 if smoke else 10

    log(f"Computing {len(enc_seeds)}-seed x {enc_inner}-fold single-scale (smooth=20) TE + GenPool + GLMs...")
    t_enc = time.time()
    GLM_SPECS = {"bagv2_glm_gen": BASE, "bagv2_glm_cnt": BASEC}
    glm_oof = {name: np.zeros(ntr, dtype=np.float64) for name in GLM_SPECS}
    glm_favg = {name: np.zeros(nte, dtype=np.float64) for name in GLM_SPECS}
    glm_refit = {}
    glmz_store = {}

    for f_key, (a, b) in SPLITS:
        f_tag = str(f_key)
        Ea, Eb, Et = te_fold_6seed_10fold_single_scale(
            a, b, KMAT, NCAT, y, ntr, smooth=20.0, inner=enc_inner, seeds=enc_seeds
        )
        np.save(os.path.join(cache_dir, f"ea_{f_tag}_a.npy"), Ea)
        np.save(os.path.join(cache_dir, f"ea_{f_tag}_t.npy"), Et)
        if len(b) > 0:
            np.save(os.path.join(cache_dir, f"ea_{f_tag}_b.npy"), Eb)

        if GROUPS is not None:
            Ga, Gb, Gt = gen_fold_6seed_10fold(
                a, b, y, GROUPS, MARKOV, ntr, nte, inner=enc_inner, seeds=enc_seeds
            )
            np.save(os.path.join(cache_dir, f"gen_{f_tag}_a.npy"), Ga)
            np.save(os.path.join(cache_dir, f"gen_{f_tag}_t.npy"), Gt)
            if len(b) > 0:
                np.save(os.path.join(cache_dir, f"gen_{f_tag}_b.npy"), Gb)
            Ea_m = np.hstack([Ea, Ga])
            Eb_m = np.hstack([Eb, Gb]) if len(b) > 0 else None
            Et_m = np.hstack([Et, Gt])
            del Ga, Gb, Gt
        else:
            Ea_m, Eb_m, Et_m = Ea, (Eb if len(b) > 0 else None), Et

        sc = StandardScaler().fit(logit_safe(Ea_m))
        Za = sc.transform(logit_safe(Ea_m))
        Zt = sc.transform(logit_safe(Et_m))
        Zb = sc.transform(logit_safe(Eb_m)) if len(b) > 0 else None

        np.save(os.path.join(cache_dir, f"za_scaled_{f_tag}_a.npy"), Za.astype(np.float32))
        np.save(os.path.join(cache_dir, f"za_scaled_{f_tag}_t.npy"), Zt.astype(np.float32))
        if Zb is not None:
            np.save(os.path.join(cache_dir, f"za_scaled_{f_tag}_b.npy"), Zb.astype(np.float32))

        for name, B_mat in GLM_SPECS.items():
            Xa_g = np.hstack([Za, B_mat[a]])
            Xt_g = np.hstack([Zt, B_mat[ntr:]])
            clf = LogisticRegression(C=0.3, max_iter=200, tol=1e-7, solver="newton-cholesky")
            clf.fit(Xa_g, y[a])
            za = clf.decision_function(Xa_g).astype(np.float64)
            zt = clf.decision_function(Xt_g).astype(np.float64)
            glmz_store[f"{name}_{f_tag}_za"] = za
            glmz_store[f"{name}_{f_tag}_zt"] = zt
            if f_key == "all":
                glm_refit[name] = zt
            else:
                zb = clf.decision_function(np.hstack([Zb, B_mat[b]])).astype(np.float64)
                glmz_store[f"{name}_{f_tag}_zb"] = zb
                glm_oof[name][b] = zb
                glm_favg[name] += zt / len(FOLDS)

        del Ea, Eb, Et, Ea_m, Eb_m, Et_m, Za, Zb, Zt
        gc.collect()

    np.savez(os.path.join(cache_dir, "GLMZ.npz"), **glmz_store)
    enc_glm_sec = time.time() - t_enc
    for name in ("bagv2_glm_gen", "bagv2_glm_cnt"):
        save_member_outputs(
            name=name,
            oof_margin=glm_oof[name],
            foldavg_margin=glm_favg[name],
            refit_margin=glm_refit[name],
            y=y,
            folds=FOLDS,
            best_iters=[200] * 5,
            refit_iter=200,
            n_seeds=1,
            elapsed_sec=enc_glm_sec / 2.0,
            smoke=smoke,
        )
    del KMAT, NCAT, GROUPS, MARKOV, BASE, BASEC
    gc.collect()

    ctx = mp.get_context("spawn")

    # =========================================================================
    # 2. CatBoost GPU Bagged Suite: bagv2_cat_d5_s4 + bagv2_cat_d6_s2 (+ d5d6_s6)
    # =========================================================================
    t_cb = time.time()
    cb_jobs_0 = [
        ("cb_d5_s0", 5, 0.025, 8.0, 42, "bagv2_glm_cnt"),
        ("cb_d5_s1", 5, 0.025, 8.0, 142, "bagv2_glm_cnt"),
        ("cb_d6_s0", 6, 0.025, 8.0, 42, "bagv2_glm_cnt"),
    ]
    cb_jobs_1 = [
        ("cb_d5_s2", 5, 0.025, 8.0, 242, "bagv2_glm_cnt"),
        ("cb_d5_s3", 5, 0.025, 8.0, 342, "bagv2_glm_gen"),
        ("cb_d6_s1", 6, 0.025, 8.0, 142, "bagv2_glm_gen"),
    ]
    if smoke:
        cb_jobs_0 = [cb_jobs_0[0], cb_jobs_0[2]]
        cb_jobs_1 = [cb_jobs_1[0], cb_jobs_1[2]]

    if gpu_count >= 2:
        p0 = ctx.Process(target=_worker_catboost_jobs, args=("0", cb_jobs_0, cache_dir, FOLDS, ntr, nte, smoke))
        p1 = ctx.Process(target=_worker_catboost_jobs, args=("1", cb_jobs_1, cache_dir, FOLDS, ntr, nte, smoke))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"CatBoost worker failed: ({p0.exitcode}, {p1.exitcode})")
    else:
        _worker_catboost_jobs("0", cb_jobs_0 + cb_jobs_1, cache_dir, FOLDS, ntr, nte, smoke)

    cb_sec = time.time() - t_cb
    d5_tags = [j[0] for j in (cb_jobs_0 + cb_jobs_1) if j[1] == 5]
    d6_tags = [j[0] for j in (cb_jobs_0 + cb_jobs_1) if j[1] == 6]
    aggregate_and_save_tags("bagv2_cat_d5_s4", d5_tags, cache_dir, y, FOLDS, cb_sec * 0.65, smoke)
    aggregate_and_save_tags("bagv2_cat_d6_s2", d6_tags, cache_dir, y, FOLDS, cb_sec * 0.35, smoke)
    aggregate_and_save_tags("bagv2_cat_d5d6_s6", d5_tags + d6_tags, cache_dir, y, FOLDS, cb_sec, smoke)

    # =========================================================================
    # 3. XGBoost Depth-2 CUDA Hist 5-Seed Bag: bagv2_xgb_d2_s5
    # =========================================================================
    t_xgb = time.time()
    xgb_0 = [
        ("xgb_s0", 42, "bagv2_glm_gen"),
        ("xgb_s1", 142, "bagv2_glm_cnt"),
        ("xgb_s2", 242, "bagv2_glm_gen"),
    ]
    xgb_1 = [
        ("xgb_s3", 342, "bagv2_glm_cnt"),
        ("xgb_s4", 442, "bagv2_glm_gen"),
    ]
    if smoke:
        xgb_0 = xgb_0[:1]
        xgb_1 = xgb_1[:1]

    if gpu_count >= 2:
        p0 = ctx.Process(target=_worker_xgb_seeds, args=("cuda:0", xgb_0, cache_dir, FOLDS, ntr, nte, smoke))
        p1 = ctx.Process(target=_worker_xgb_seeds, args=("cuda:1", xgb_1, cache_dir, FOLDS, ntr, nte, smoke))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"XGBoost worker failed: ({p0.exitcode}, {p1.exitcode})")
    else:
        dev_str = "cuda:0" if gpu_count == 1 else "cpu"
        _worker_xgb_seeds(dev_str, xgb_0 + xgb_1, cache_dir, FOLDS, ntr, nte, smoke)

    xgb_tags = [j[0] for j in (xgb_0 + xgb_1)]
    aggregate_and_save_tags("bagv2_xgb_d2_s5", xgb_tags, cache_dir, y, FOLDS, time.time() - t_xgb, smoke)

    # =========================================================================
    # 4. GhostBatchNorm Residual Bottleneck MLP 4-Seed Bag: bagv2_res_mlp_s4
    # =========================================================================
    t_mlp = time.time()
    mlp_0 = [
        ("mlp_s0", 42, "bagv2_glm_cnt"),
        ("mlp_s1", 142, "bagv2_glm_cnt"),
    ]
    mlp_1 = [
        ("mlp_s2", 242, "bagv2_glm_cnt"),
        ("mlp_s3", 342, "bagv2_glm_gen"),
    ]
    if smoke:
        mlp_0 = mlp_0[:1]
        mlp_1 = mlp_1[:1]

    if gpu_count >= 2:
        p0 = ctx.Process(target=_worker_res_mlp_seeds, args=("cuda:0", mlp_0, cache_dir, FOLDS, ntr, nte, smoke))
        p1 = ctx.Process(target=_worker_res_mlp_seeds, args=("cuda:1", mlp_1, cache_dir, FOLDS, ntr, nte, smoke))
        p0.start()
        p1.start()
        p0.join()
        p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"ResMLP worker failed: ({p0.exitcode}, {p1.exitcode})")
    else:
        dev_str = "cuda:0" if gpu_count == 1 else "cpu"
        _worker_res_mlp_seeds(dev_str, mlp_0 + mlp_1, cache_dir, FOLDS, ntr, nte, smoke)

    mlp_tags = [j[0] for j in (mlp_0 + mlp_1)]
    aggregate_and_save_tags("bagv2_res_mlp_s4", mlp_tags, cache_dir, y, FOLDS, time.time() - t_mlp, smoke)

    # =========================================================================
    # 5. LightGBM 4-Leaf 5-Seed Bag (Shared Pre-Binned Dataset): bagv2_lgb_l4_s5
    # =========================================================================
    import lightgbm as lgb

    t_lgb = time.time()
    lgb_specs = [
        ("lgb_s0", 42, "bagv2_glm_gen"),
        ("lgb_s1", 142, "bagv2_glm_cnt"),
        ("lgb_s2", 242, "bagv2_glm_gen"),
        ("lgb_s3", 342, "bagv2_glm_cnt"),
        ("lgb_s4", 442, "bagv2_glm_gen"),
    ]
    if smoke:
        lgb_specs = lgb_specs[:2]

    min_child_val = 10 if smoke else 100
    lgb_base_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.015,
        "num_leaves": 4,
        "min_child_samples": min_child_val,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.45,
        "reg_lambda": 1.0,
        "max_bin": 255,
        "verbose": -1,
        "n_jobs": NJOBS,
    }

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)
    lgb_oof = {tag: np.zeros(ntr, dtype=np.float64) for tag, _, _ in lgb_specs}
    lgb_favg = {tag: np.zeros(nte, dtype=np.float64) for tag, _, _ in lgb_specs}
    lgb_iters = {tag: [] for tag, _, _ in lgb_specs}

    for f_idx, (a, b) in enumerate(FOLDS):
        t_lf = time.time()
        ea_a = np.load(os.path.join(cache_dir, f"ea_{f_idx}_a.npy"))
        ea_b = np.load(os.path.join(cache_dir, f"ea_{f_idx}_b.npy"))
        ea_t = np.load(os.path.join(cache_dir, f"ea_{f_idx}_t.npy"))

        Xa = np.ascontiguousarray(np.hstack([RAWV[a], ea_a, KCNT[a], flag_pat[a]]), dtype=np.float32)
        Xb = np.ascontiguousarray(np.hstack([RAWV[b], ea_b, KCNT[b], flag_pat[b]]), dtype=np.float32)
        Xt = np.ascontiguousarray(np.hstack([RAWV[test_idx], ea_t, KCNT[test_idx], flag_pat[test_idx]]), dtype=np.float32)

        bin_kw = {"min_data_in_leaf": min_child_val, "max_bin": 255, "verbose": -1}
        dtr = lgb.Dataset(Xa, label=y[a], categorical_feature=CAT_IDX, params=bin_kw, free_raw_data=False).construct()
        dva = lgb.Dataset(Xb, label=y[b], reference=dtr, categorical_feature=CAT_IDX, params=bin_kw, free_raw_data=False).construct()

        for tag, sd, base_glm in lgb_specs:
            za = glmz_store[f"{base_glm}_{f_idx}_za"]
            zb = glmz_store[f"{base_glm}_{f_idx}_zb"]
            zt = glmz_store[f"{base_glm}_{f_idx}_zt"]
            dtr.set_init_score(za)
            dva.set_init_score(zb)
            bst = lgb.train(
                dict(lgb_base_params, seed=sd + f_idx),
                dtr,
                num_boost_round=20 if smoke else 6000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(10 if smoke else 250, verbose=False)],
            )
            best_it = int(bst.best_iteration)
            lgb_iters[tag].append(best_it)
            lgb_oof[tag][b] = zb + bst.predict(Xb, num_iteration=best_it, raw_score=True)
            lgb_favg[tag] += (zt + bst.predict(Xt, num_iteration=best_it, raw_score=True)) / len(FOLDS)
            del bst

        fold_blend = np.mean([lgb_oof[tag][b] for tag, _, _ in lgb_specs], axis=0)
        log(f"LGB 5-seed shared-bin fold {f_idx} finished in {time.time() - t_lf:.1f}s | bag AUC={roc_auc_score(y[b], fold_blend):.5f}")
        del ea_a, ea_b, ea_t, Xa, Xb, Xt, dtr, dva
        gc.collect()

    # 1.25x 700k Multi-Seed Full-Data Refits (shared pre-binned 700k Dataset)
    ea_all = np.load(os.path.join(cache_dir, "ea_all_a.npy"))
    ea_t_all = np.load(os.path.join(cache_dir, "ea_all_t.npy"))
    Xa_all = np.ascontiguousarray(np.hstack([RAWV[all_idx], ea_all, KCNT[all_idx], flag_pat[all_idx]]), dtype=np.float32)
    Xt_all = np.ascontiguousarray(np.hstack([RAWV[test_idx], ea_t_all, KCNT[test_idx], flag_pat[test_idx]]), dtype=np.float32)
    bin_kw = {"min_data_in_leaf": min_child_val, "max_bin": 255, "verbose": -1}
    d_all = lgb.Dataset(Xa_all, label=y, categorical_feature=CAT_IDX, params=bin_kw, free_raw_data=False).construct()
    p_ref_base = {k: v for k, v in lgb_base_params.items() if k != "metric"}

    lgb_refits = []
    for tag, sd, base_glm in lgb_specs:
        n_ref = max(5 if smoke else 10, int(round(np.mean(lgb_iters[tag]) * 1.25)))
        za_all = glmz_store[f"{base_glm}_all_za"]
        zt_all = glmz_store[f"{base_glm}_all_zt"]
        d_all.set_init_score(za_all)
        bst_r = lgb.train(dict(p_ref_base, seed=sd), d_all, num_boost_round=n_ref)
        lgb_refits.append(zt_all + bst_r.predict(Xt_all, raw_score=True))
        del bst_r
    del ea_all, ea_t_all, Xa_all, Xt_all, d_all
    gc.collect()

    save_member_outputs(
        name="bagv2_lgb_l4_s5",
        oof_margin=np.mean(list(lgb_oof.values()), axis=0),
        foldavg_margin=np.mean(list(lgb_favg.values()), axis=0),
        refit_margin=np.mean(lgb_refits, axis=0),
        y=y,
        folds=FOLDS,
        best_iters=[int(round(x)) for x in np.mean(list(lgb_iters.values()), axis=0)],
        refit_iter=int(round(np.mean([np.mean(v) * 1.25 for v in lgb_iters.values()]))),
        n_seeds=len(lgb_specs),
        elapsed_sec=time.time() - t_lgb,
        smoke=smoke,
    )

    if smoke:
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)

    log(f"ALL GLMBOOST-BAG-V2 MODELS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
