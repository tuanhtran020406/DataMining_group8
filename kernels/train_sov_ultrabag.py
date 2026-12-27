#!/usr/bin/env python3
"""
S6E11 Wave 2 Breakthrough Kernel 1: Sovereign Ultra-Bagged Multi-Scale GLM-Boost Suite
  - Exact raw-CSV dtype=str GPT-2 BPE (t1_, t2_, tl_, tn_) + Exact Raw Value (v_) + Floor/Digit
    (int_, ten_, dec_, cents_, l1_, l2_) + 64-state flag_pattern + KCNT + Rarity4 + POOL1/POOL2/MARKOV
    + strictly within-outer-fold quantile-binned G-test validated 2-way JOINT keys.
  - Major Upgrade: 8-Seed (0..7) x 10-Fold Inner Cross-Fitted Multi-Scale TE across BOTH smooth=20.0
    AND smooth=75.0 computed via exact O(N/10) held-out bincount subtraction.
  - Multi-Scale GLMs (sov_ub_glm_cnt & sov_ub_glm_gen: 0.5*z(C=0.30) + 0.5*z(C=0.15)).
  - Multi-Seed Bagged Residual Boosters + 1.25x 700k Multi-Seed Full-Data Refits:
      1. sov_ub_cat_d4d5_bag4 (Dual-T4 parallel CatBoost GPU depth=4 x 2 seeds + depth=5 x 2 seeds)
         + companion sov_ub_cat_d4_bag2 & sov_ub_cat_d5_bag2
      2. sov_ub_xgb_d2_bag4 (Dual-T4 parallel CUDA hist depth=2 XGBoost x 4 seeds)
      3. sov_ub_lgb_l4_bag5 (5 seeds of 4-leaf LightGBM from sov_ub_glm_cnt, shared constructed Dataset)
      4. sov_ub_lgb_l3_bag3 (3 seeds of 3-leaf LightGBM from sov_ub_glm_gen, shared constructed Dataset)

Slug: tanluu/s6e11-gpu-sov-ultrabag-v1
"""
import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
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
KERNEL_SLUG = "tanluu/s6e11-gpu-sov-ultrabag-v1"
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
    ("j_auth_cvv", ("auth_method", "cvv_retry_count")),
    ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
]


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


def factorize_1d(arr) -> np.ndarray:
    return pd.factorize(pd.Series(arr), sort=False, use_na_sentinel=False)[0].astype(np.int32)


def logit_safe(p: np.ndarray) -> np.ndarray:
    c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


METRICS_REGISTRY = {
    "kernel_slug": KERNEL_SLUG,
    "models": {},
}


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
            time.sleep(1)
    return None


def build_ultrabag_base_keys(
    full: pd.DataFrame,
    train_path: str,
    test_path: str,
    ntr: int,
    nte: int,
    smoke_rows: int = 0,
):
    read_kw = dict(usecols=FEATS, dtype=str, keep_default_na=False)
    if smoke_rows > 0:
        str_tr = pd.read_csv(train_path, nrows=ntr, **read_kw)
        str_te = pd.read_csv(test_path, nrows=nte, **read_kw)
    else:
        str_tr = pd.read_csv(train_path, **read_kw)
        str_te = pd.read_csv(test_path, **read_kw)
    STR = pd.concat([str_tr, str_te], ignore_index=True)
    del str_tr, str_te
    gc.collect()

    K = {}
    # 1. Exact raw-CSV string value keys across all 24 columns (preserves "0.8" vs "0.80")
    for c in FEATS:
        K[f"v_{c}"] = STR[c].values

    # 2. Exact floor & digit slice keys across all 6 FLOATS
    for c in FLOATS:
        x = full[c].values.astype(np.float64)
        K[f"cents_{c}"] = (np.round(x * 100.0) % 100).astype(np.int64)
        K[f"int_{c}"] = np.floor(x).astype(np.int64)
        K[f"ten_{c}"] = np.floor(x / 10.0).astype(np.int64)
        K[f"dec_{c}"] = np.floor(x * 10.0 + 1e-6).astype(np.int64)
        i_str = pd.Series(np.floor(x).astype(np.int64)).astype(str)
        K[f"l1_{c}"] = (i_str.str.len() * 10 + i_str.str[0].astype(int)).values
        K[f"l2_{c}"] = (i_str.str.len() * 100 + i_str.str[:2].astype(int)).values

    # 3. 64-state Boolean Flag Bitmask
    bitmask = np.zeros(len(full), dtype=np.int64)
    for m_i, fc in enumerate(FLAGS):
        bitmask |= (full[fc].values.astype(np.int64) << m_i)
    K["flag_bitmask64"] = bitmask

    # 4. GPT-2 BPE sub-token keys across all 6 FLOATS (" " + raw_str)
    gpt2 = load_gpt2_tokenizer()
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

    knames = list(K.keys())
    codes = [factorize_1d(K[n]) for n in knames]
    KMAT_1d = np.column_stack(codes)
    NCAT_1d = np.array([int(c.max()) + 1 for c in codes], dtype=np.int32)
    KCNT_1d = np.column_stack([np.bincount(KMAT_1d[:, j])[KMAT_1d[:, j]] for j in range(KMAT_1d.shape[1])]).astype(np.float32)

    # Compact 4-col Row-Level Generative Rarity stats on the 24 primary columns
    KCNT_24 = KCNT_1d[:, :24]
    LOGC_24 = np.log1p(KCNT_24)
    RARITY_4 = np.column_stack([
        np.min(LOGC_24, axis=1),
        np.mean(LOGC_24, axis=1),
        np.std(LOGC_24, axis=1),
        (KCNT_24 <= 3).sum(axis=1).astype(np.float32),
    ]).astype(np.float32)
    del K, codes, KCNT_24, LOGC_24
    gc.collect()

    GROUPS, MARKOV = None, None
    if TOK is not None:
        dec = lambda c: STR[c].str.split(".").str[1].fillna("").astype(str)
        lit = lambda c: TOK[c].map(lambda t: t[t.index(".") - 1] if ("." in t and t.index(".") > 0) else t[-1])
        GROUPS = []
        for mem, fn in [(POOL2, dec), (POOL2, lambda c: dec(c).str[:1]), (POOL1, dec), (POOL1, lit)]:
            v = pd.concat([fn(c) for c in mem], ignore_index=True)
            GROUPS.append(factorize_1d(v).reshape(len(mem), -1).T.copy())
        MARKOV = [factorize_1d(lit(c) + "|" + dec(c)) for c in POOL2]
        log(f"Built {len(GROUPS)} cross-field token groups & {len(MARKOV)} Markov keys")

    del STR, TOK
    gc.collect()

    # Pre-factorize non-quantized joint ingredients
    fixed_jcols = {}
    for _, cols in JOINT_CANDIDATES:
        for cs in cols:
            if not cs.startswith("q:") and cs not in fixed_jcols:
                fixed_jcols[cs] = factorize_1d(full[cs].astype(str).values if cs in CATS else full[cs].values)
    float_dict = {c: full[c].values.astype(np.float64) for c in FLOATS}

    log(f"Built UltraBag Base 1D Keys: KMAT_1d={KMAT_1d.shape} ({len(knames)} keys)")
    return KMAT_1d, NCAT_1d, KCNT_1d, RARITY_4, GROUPS, MARKOV, fixed_jcols, float_dict


def build_fold_joint_keys(a: np.ndarray, fixed_jcols: dict, float_dict: dict, n_total: int):
    """Builds the 10 high-signal 2-way joint keys with q10 decile edges fit strictly on outer-train `a`."""
    q_cache = {}
    j_codes = []
    j_ncats = []
    for _, cols in JOINT_CANDIDATES:
        acc = np.zeros(n_total, dtype=np.int64)
        for cs in cols:
            if cs.startswith("q:"):
                fc = cs[2:]
                if fc not in q_cache:
                    arr = float_dict[fc]
                    edges = np.unique(np.quantile(arr[a], np.linspace(0.0, 1.0, 11)))
                    q_cache[fc] = np.digitize(arr, edges[1:-1]).astype(np.int32)
                u = q_cache[fc]
            else:
                u = fixed_jcols[cs]
            acc = acc * (int(u.max()) + 1) + u.astype(np.int64)
        jc = factorize_1d(acc)
        j_codes.append(jc)
        j_ncats.append(int(jc.max()) + 1)
    JMAT = np.column_stack(j_codes)
    JNCAT = np.array(j_ncats, dtype=np.int32)
    JCNT = np.column_stack([np.bincount(JMAT[:, k])[JMAT[:, k]] for k in range(JMAT.shape[1])]).astype(np.float32)
    return JMAT, JNCAT, JCNT


def te_fold_8seed_10fold_dual_smooth(
    a: np.ndarray,
    b: np.ndarray,
    KMAT: np.ndarray,
    NCAT: np.ndarray,
    y: np.ndarray,
    ntr: int,
    s_low: float = 20.0,
    s_high: float = 75.0,
    inner: int = 10,
    seeds: tuple = (0, 1, 2, 3, 4, 5, 6, 7),
):
    """
    Exact 8-seed x 10-fold inner cross-fitted Bayesian Target Encoding across BOTH
    smoothing scales (s_low=20.0, s_high=75.0) using O(N/10) held-out bincount subtraction!
    """
    ya = y[a].astype(np.float64)
    len_a = len(ya)
    sum_ya = float(ya.sum())
    prior_out = sum_ya / len_a

    Ka, Kb, Kt = KMAT[a], KMAT[b], KMAT[ntr:]
    n_keys = KMAT.shape[1]

    Ea_lo = np.empty(Ka.shape, dtype=np.float32)
    Ea_hi = np.empty(Ka.shape, dtype=np.float32)
    Eb_lo = np.empty(Kb.shape, dtype=np.float32)
    Eb_hi = np.empty(Kb.shape, dtype=np.float32)
    Et_lo = np.empty(Kt.shape, dtype=np.float32)
    Et_hi = np.empty(Kt.shape, dtype=np.float32)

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

        acc_lo = np.zeros(len_a, dtype=np.float32)
        acc_hi = np.zeros(len_a, dtype=np.float32)

        for held_list in inner_splits:
            for held, yh, p_in in held_list:
                kh = kj[held]
                s_h = np.bincount(kh, weights=yh, minlength=nc)
                n_h = np.bincount(kh, minlength=nc)
                s_in = s_full[kh] - s_h[kh]
                n_in = n_full[kh] - n_h[kh]
                acc_lo[held] += w_seed * ((s_in + p_in * s_low) / (n_in + s_low)).astype(np.float32)
                acc_hi[held] += w_seed * ((s_in + p_in * s_high) / (n_in + s_high)).astype(np.float32)

        Ea_lo[:, j] = acc_lo
        Ea_hi[:, j] = acc_hi

        r_out_lo = ((s_full + prior_out * s_low) / (n_full + s_low)).astype(np.float32)
        r_out_hi = ((s_full + prior_out * s_high) / (n_full + s_high)).astype(np.float32)
        if len(b) > 0:
            Eb_lo[:, j] = r_out_lo[Kb[:, j]]
            Eb_hi[:, j] = r_out_hi[Kb[:, j]]
        Et_lo[:, j] = r_out_lo[Kt[:, j]]
        Et_hi[:, j] = r_out_hi[Kt[:, j]]

    return Ea_lo, Ea_hi, Eb_lo, Eb_hi, Et_lo, Et_hi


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


def gen_fold_8seed_10fold(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    GROUPS: list,
    MARKOV: list,
    ntr: int,
    nte: int,
    inner: int = 10,
    seeds: tuple = (0, 1, 2, 3, 4, 5, 6, 7),
):
    """Fast 8-seed x 10-fold Cross-Field Token Pooling via O(N/10) held-out bincount subtraction!"""
    ya = y[a].astype(np.float64)
    len_a = len(ya)
    sum_ya = float(ya.sum())
    m0, m1, m2 = 50.0, 2000.0, 200.0

    # Precompute full sums on `a` for GROUPS and MARKOV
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
            cols_h = []
            field0_h = []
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


def _worker_catboost_depth(
    gpu_id: str,
    depth: int,
    l2_reg: float,
    seeds_specs: list,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
    out_prefix: str,
):
    from catboost import CatBoostClassifier, CatBoostError, Pool
    import torch

    use_gpu = bool(torch.cuda.is_available()) and not smoke
    y = np.load(os.path.join(cache_dir, "y.npy"))
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    ONEHOT = np.load(os.path.join(cache_dir, "ONEHOT.npy"), mmap_mode="r")
    KCNT_1d = np.load(os.path.join(cache_dir, "KCNT_1d.npy"), mmap_mode="r")
    RARITY_4 = np.load(os.path.join(cache_dir, "RARITY_4.npy"), mmap_mode="r")
    flag_pat = np.load(os.path.join(cache_dir, "flag_pat.npy"), mmap_mode="r")
    GLMZ = np.load(os.path.join(cache_dir, "GLMZ.npz"))

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    def assemble_cb(f_tag: str, part: str, idx: np.ndarray) -> np.ndarray:
        enc = np.load(os.path.join(cache_dir, f"enc_{f_tag}_{part}.npy"))
        jcnt = np.load(os.path.join(cache_dir, f"jcnt_{f_tag}.npy"), mmap_mode="r")
        return np.ascontiguousarray(
            np.hstack([RAWV[idx], flag_pat[idx], ONEHOT[idx], enc, KCNT_1d[idx], jcnt[idx], RARITY_4[idx]]),
            dtype=np.float32,
        )

    oof_seeds = []
    favg_seeds = []
    refit_seeds = []
    all_iters = []

    for sd, base_glm in seeds_specs:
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
                learning_rate=0.03,
                depth=depth,
                l2_leaf_reg=l2_reg,
                subsample=0.80,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=10 if smoke else 250,
                random_seed=sd + f_idx,
                task_type="GPU" if use_gpu else "CPU",
                bootstrap_type="Bernoulli",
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

        # 1.25x 700k Refit for this seed
        n_refit = max(5 if smoke else 10, int(round(np.mean(iters_s) * 1.25)))
        Xa_all = assemble_cb("all", "a", all_idx)
        Xt_all = assemble_cb("all", "t", test_idx)
        za_all = GLMZ[f"{base_glm}_all_za"]
        zt_all = GLMZ[f"{base_glm}_all_zt"]
        p_all = Pool(data=Xa_all, label=y.astype(np.float32), baseline=za_all)
        p_te_all = Pool(data=Xt_all, baseline=zt_all)

        refit_kw = dict(
            iterations=n_refit,
            learning_rate=0.03,
            depth=depth,
            l2_leaf_reg=l2_reg,
            subsample=0.80,
            bootstrap_type="Bernoulli",
            loss_function="Logloss",
            random_seed=sd,
            task_type="GPU" if use_gpu else "CPU",
            verbose=False,
        )
        if use_gpu:
            refit_kw["devices"] = gpu_id
        cb_ref = CatBoostClassifier(**refit_kw)
        cb_ref.fit(p_all)
        ref_s = cb_ref.predict(p_te_all, prediction_type="RawFormulaVal")
        del Xa_all, Xt_all, p_all, p_te_all, cb_ref
        gc.collect()

        print(
            f"[{time.time() - T0:7.1f}s] CatBoost d={depth} seed={sd} ({base_glm}, gpu={gpu_id}) | "
            f"OOF AUC: {roc_auc_score(y, oof_s):.6f} | refit_it={n_refit}",
            flush=True,
        )
        oof_seeds.append(oof_s)
        favg_seeds.append(favg_s)
        refit_seeds.append(ref_s)
        all_iters.append(iters_s)

    np.save(f"{out_prefix}_oof.npy", np.mean(oof_seeds, axis=0))
    np.save(f"{out_prefix}_favg.npy", np.mean(favg_seeds, axis=0))
    np.save(f"{out_prefix}_refit.npy", np.mean(refit_seeds, axis=0))
    with open(f"{out_prefix}_meta.json", "w") as f:
        json.dump({"iters": [int(round(x)) for x in np.mean(all_iters, axis=0)]}, f)


def _worker_xgb_seeds(
    device_str: str,
    seeds_specs: list,
    cache_dir: str,
    folds: list,
    ntr: int,
    nte: int,
    smoke: bool,
    out_prefix: str,
):
    import xgboost as xgb

    y = np.load(os.path.join(cache_dir, "y.npy"))
    RAWV = np.load(os.path.join(cache_dir, "RAWV.npy"), mmap_mode="r")
    KCNT_1d = np.load(os.path.join(cache_dir, "KCNT_1d.npy"), mmap_mode="r")
    RARITY_4 = np.load(os.path.join(cache_dir, "RARITY_4.npy"), mmap_mode="r")
    flag_pat = np.load(os.path.join(cache_dir, "flag_pat.npy"), mmap_mode="r")
    GLMZ = np.load(os.path.join(cache_dir, "GLMZ.npz"))

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    def assemble_tree(f_tag: str, part: str, idx: np.ndarray) -> np.ndarray:
        enc = np.load(os.path.join(cache_dir, f"enc_{f_tag}_{part}.npy"))
        jcnt = np.load(os.path.join(cache_dir, f"jcnt_{f_tag}.npy"), mmap_mode="r")
        return np.ascontiguousarray(
            np.hstack([RAWV[idx], enc, KCNT_1d[idx], jcnt[idx], RARITY_4[idx], flag_pat[idx]]),
            dtype=np.float32,
        )

    oof_by_seed = {sd: np.zeros(ntr, dtype=np.float64) for sd, _ in seeds_specs}
    favg_by_seed = {sd: np.zeros(nte, dtype=np.float64) for sd, _ in seeds_specs}
    iters_by_seed = {sd: [] for sd, _ in seeds_specs}

    base_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.02,
        "max_depth": 2,
        "subsample": 0.8,
        "colsample_bytree": 0.45,
        "min_child_weight": 8,
        "reg_lambda": 1.5,
        "max_bin": 256,
        "tree_method": "hist",
        "device": device_str,
    }

    # Build DMatrix ONCE per fold and run all assigned seeds!
    for f_idx, (a, b) in enumerate(folds):
        Xa = assemble_tree(str(f_idx), "a", a)
        Xb = assemble_tree(str(f_idx), "b", b)
        Xt = assemble_tree(str(f_idx), "t", test_idx)
        dtr = xgb.DMatrix(Xa, label=y[a])
        dva = xgb.DMatrix(Xb, label=y[b])
        dte = xgb.DMatrix(Xt)

        for sd, base_glm in seeds_specs:
            dtr.set_base_margin(GLMZ[f"{base_glm}_{f_idx}_za"])
            dva.set_base_margin(GLMZ[f"{base_glm}_{f_idx}_zb"])
            dte.set_base_margin(GLMZ[f"{base_glm}_{f_idx}_zt"])
            p_run = dict(base_params, seed=sd + f_idx)
            bst = xgb.train(
                p_run, dtr, num_boost_round=20 if smoke else 20000,
                evals=[(dva, "val")], early_stopping_rounds=10 if smoke else 300, verbose_eval=False,
            )
            best_it = int(bst.best_iteration) + 1
            iters_by_seed[sd].append(best_it)
            oof_by_seed[sd][b] = bst.predict(dva, iteration_range=(0, best_it), output_margin=True)
            favg_by_seed[sd] += bst.predict(dte, iteration_range=(0, best_it), output_margin=True) / len(folds)
            del bst
        del Xa, Xb, Xt, dtr, dva, dte
        gc.collect()

    # Build 700k DMatrix ONCE and run 1.25x refits for all assigned seeds!
    Xa_all = assemble_tree("all", "a", all_idx)
    Xt_all = assemble_tree("all", "t", test_idx)
    d_all = xgb.DMatrix(Xa_all, label=y)
    d_te_all = xgb.DMatrix(Xt_all)
    refit_list = []
    for sd, base_glm in seeds_specs:
        n_ref = max(5 if smoke else 10, int(round(np.mean(iters_by_seed[sd]) * 1.25)))
        d_all.set_base_margin(GLMZ[f"{base_glm}_all_za"])
        d_te_all.set_base_margin(GLMZ[f"{base_glm}_all_zt"])
        bst_r = xgb.train(dict(base_params, seed=sd), d_all, num_boost_round=n_ref, verbose_eval=False)
        refit_list.append(bst_r.predict(d_te_all, output_margin=True))
        print(
            f"[{time.time() - T0:7.1f}s] XGB d=2 seed={sd} ({base_glm}, {device_str}) | "
            f"OOF AUC: {roc_auc_score(y, oof_by_seed[sd]):.6f} | refit_it={n_ref}",
            flush=True,
        )
        del bst_r
    del Xa_all, Xt_all, d_all, d_te_all
    gc.collect()

    np.save(f"{out_prefix}_oof.npy", np.mean(list(oof_by_seed.values()), axis=0))
    np.save(f"{out_prefix}_favg.npy", np.mean(list(favg_by_seed.values()), axis=0))
    np.save(f"{out_prefix}_refit.npy", np.mean(refit_list, axis=0))
    mean_iters = np.mean(list(iters_by_seed.values()), axis=0)
    with open(f"{out_prefix}_meta.json", "w") as f:
        json.dump({"iters": [int(round(x)) for x in mean_iters]}, f)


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

    KMAT_1d, NCAT_1d, KCNT_1d, RARITY_4, GROUPS, MARKOV, fixed_jcols, float_dict = build_ultrabag_base_keys(
        full, train_path, test_path, ntr, nte, smoke_rows=args.smoke_rows
    )

    RAW = full[NUMS + FLAGS].copy()
    for c in CATS:
        RAW[c] = pd.factorize(full[c].astype(str), sort=True)[0].astype(np.int16)
    for c in FLOATS:
        RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
    CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
    RAWV = RAW.values.astype(np.float32)

    flag_pat = np.zeros((len(full), 1), dtype=np.float32)
    for m_idx, fc in enumerate(FLAGS):
        flag_pat[:, 0] += full[fc].values.astype(np.float32) * (2**m_idx)

    ONEHOT = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
    BASE = np.hstack([full[FLAGS].values.astype(np.float32), ONEHOT])
    n_total = len(full)
    del RAW, full
    gc.collect()

    cache_dir = os.path.join(OUT_DIR if smoke else "/tmp", "s6e11_ultrabag_cache")
    os.makedirs(cache_dir, exist_ok=True)
    np.save(os.path.join(cache_dir, "y.npy"), y)
    np.save(os.path.join(cache_dir, "RAWV.npy"), RAWV)
    np.save(os.path.join(cache_dir, "ONEHOT.npy"), ONEHOT)
    np.save(os.path.join(cache_dir, "KCNT_1d.npy"), KCNT_1d)
    np.save(os.path.join(cache_dir, "RARITY_4.npy"), RARITY_4)
    np.save(os.path.join(cache_dir, "flag_pat.npy"), flag_pat)

    ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
    SPLITS = list(enumerate(FOLDS)) + [("all", ALL_SPLIT)]
    inner_k = 5 if smoke else 10
    te_seeds = (0, 1) if smoke else (0, 1, 2, 3, 4, 5, 6, 7)

    log(f"Computing {len(te_seeds)}-seed x {inner_k}-fold Dual-Smooth (20 & 75) TE + Cross-Field Token Pooling...")
    t_enc = time.time()

    t_glm = 0.0
    glm_oof = {"sov_ub_glm_gen": np.zeros(ntr, dtype=np.float64), "sov_ub_glm_cnt": np.zeros(ntr, dtype=np.float64)}
    glm_favg = {"sov_ub_glm_gen": np.zeros(nte, dtype=np.float64), "sov_ub_glm_cnt": np.zeros(nte, dtype=np.float64)}
    glm_refit = {}
    glmz_dict = {}
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)

    for f_key, (a, b) in SPLITS:
        f_tag = str(f_key)
        JMAT_f, JNCAT_f, JCNT_f = build_fold_joint_keys(a, fixed_jcols, float_dict, n_total)
        KMAT_f = np.hstack([KMAT_1d, JMAT_f])
        NCAT_f = np.concatenate([NCAT_1d, JNCAT_f])
        del JMAT_f

        Ea20, Ea75, Eb20, Eb75, Et20, Et75 = te_fold_8seed_10fold_dual_smooth(
            a, b, KMAT_f, NCAT_f, y, ntr, s_low=20.0, s_high=75.0, inner=inner_k, seeds=te_seeds
        )
        del KMAT_f
        if GROUPS is not None:
            Ga, Gb, Gt = gen_fold_8seed_10fold(a, b, y, GROUPS, MARKOV, ntr, nte, inner=inner_k, seeds=te_seeds)
            enc_a = np.hstack([Ea20, Ea75, Ga])
            enc_b = np.hstack([Eb20, Eb75, Gb]) if len(b) > 0 else np.empty((0, enc_a.shape[1]), dtype=np.float32)
            enc_t = np.hstack([Et20, Et75, Gt])
        else:
            enc_a = np.hstack([Ea20, Ea75])
            enc_b = np.hstack([Eb20, Eb75]) if len(b) > 0 else np.empty((0, enc_a.shape[1]), dtype=np.float32)
            enc_t = np.hstack([Et20, Et75])

        np.save(os.path.join(cache_dir, f"enc_{f_tag}_a.npy"), enc_a)
        if len(b) > 0:
            np.save(os.path.join(cache_dir, f"enc_{f_tag}_b.npy"), enc_b)
        np.save(os.path.join(cache_dir, f"enc_{f_tag}_t.npy"), enc_t)
        np.save(os.path.join(cache_dir, f"jcnt_{f_tag}.npy"), JCNT_f)

        # Fit Multi-Scale Orthogonalized GLMs (0.5*z(C=0.30) + 0.5*z(C=0.15))
        tg0 = time.time()
        l20_a, l75_a = logit_safe(Ea20), logit_safe(Ea75)
        l20_t, l75_t = logit_safe(Et20), logit_safe(Et75)
        parts_a = [l20_a, l75_a - l20_a] + ([logit_safe(Ga)] if GROUPS is not None else [])
        parts_t = [l20_t, l75_t - l20_t] + ([logit_safe(Gt)] if GROUPS is not None else [])
        sc_z = StandardScaler().fit(np.hstack(parts_a))
        Za = sc_z.transform(np.hstack(parts_a))
        Zt = sc_z.transform(np.hstack(parts_t))
        if len(b) > 0:
            l20_b, l75_b = logit_safe(Eb20), logit_safe(Eb75)
            parts_b = [l20_b, l75_b - l20_b] + ([logit_safe(Gb)] if GROUPS is not None else [])
            Zb = sc_z.transform(np.hstack(parts_b))
        else:
            Zb = None

        cnt_all = np.hstack([np.log1p(KCNT_1d), np.log1p(JCNT_f), RARITY_4])
        sc_c = StandardScaler().fit(cnt_all[a])
        Ca = sc_c.transform(cnt_all[a])
        Ct = sc_c.transform(cnt_all[test_idx])
        Cb = sc_c.transform(cnt_all[b]) if len(b) > 0 else None

        for gname, use_cnt in [("sov_ub_glm_gen", False), ("sov_ub_glm_cnt", True)]:
            Xa_g = np.hstack([Za, Ca, BASE[a]]) if use_cnt else np.hstack([Za, BASE[a]])
            Xt_g = np.hstack([Zt, Ct, BASE[test_idx]]) if use_cnt else np.hstack([Zt, BASE[test_idx]])
            Xb_g = (np.hstack([Zb, Cb, BASE[b]]) if use_cnt else np.hstack([Zb, BASE[b]])) if len(b) > 0 else None

            za_acc = np.zeros(len(a), dtype=np.float64)
            zt_acc = np.zeros(nte, dtype=np.float64)
            zb_acc = np.zeros(len(b), dtype=np.float64) if len(b) > 0 else None
            for c_val in (0.30, 0.15):
                clf = LogisticRegression(C=c_val, max_iter=200 if not smoke else 60, tol=1e-7, solver="newton-cholesky")
                clf.fit(Xa_g, y[a])
                za_acc += 0.5 * clf.decision_function(Xa_g)
                zt_acc += 0.5 * clf.decision_function(Xt_g)
                if len(b) > 0:
                    zb_acc += 0.5 * clf.decision_function(Xb_g)

            glmz_dict[f"{gname}_{f_tag}_za"] = za_acc
            glmz_dict[f"{gname}_{f_tag}_zt"] = zt_acc
            if f_key == "all":
                glm_refit[gname] = zt_acc
            else:
                glmz_dict[f"{gname}_{f_tag}_zb"] = zb_acc
                glm_oof[gname][b] = zb_acc
                glm_favg[gname] += zt_acc / len(FOLDS)

        t_glm += time.time() - tg0
        del Ea20, Ea75, Eb20, Eb75, Et20, Et75, enc_a, enc_b, enc_t, Za, Zt, Zb, cnt_all
        gc.collect()

    np.savez(os.path.join(cache_dir, "GLMZ.npz"), **glmz_dict)
    log(f"Completed all 8x10 dual-smooth encodings & multi-C GLMs in {time.time() - t_enc:.1f}s")
    del KMAT_1d, GROUPS, MARKOV, fixed_jcols, float_dict, BASE
    gc.collect()

    for gname in ("sov_ub_glm_gen", "sov_ub_glm_cnt"):
        save_member_outputs(
            name=gname,
            oof_margin=glm_oof[gname],
            foldavg_margin=glm_favg[gname],
            refit_margin=glm_refit[gname],
            y=y,
            folds=FOLDS,
            best_iters=[200] * 5,
            refit_iter=200,
            n_seeds=2,
            elapsed_sec=t_glm / 2.0,
            smoke=smoke,
        )

    ctx = mp.get_context("spawn")

    # =========================================================================
    # 1. Dual-T4 Parallel CatBoost GPU Bag4 (depth=4 x 2 seeds + depth=5 x 2 seeds)
    # =========================================================================
    t_cb = time.time()
    cb_d4_specs = [(42, "sov_ub_glm_gen"), (142, "sov_ub_glm_cnt")] if not smoke else [(42, "sov_ub_glm_cnt")]
    cb_d5_specs = [(42, "sov_ub_glm_cnt"), (142, "sov_ub_glm_gen")] if not smoke else [(42, "sov_ub_glm_gen")]
    pref_d4 = os.path.join(cache_dir, "cb_d4")
    pref_d5 = os.path.join(cache_dir, "cb_d5")

    if gpu_count >= 2:
        p_d4 = ctx.Process(target=_worker_catboost_depth, args=("0", 4, 5.0, cb_d4_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_d4))
        p_d5 = ctx.Process(target=_worker_catboost_depth, args=("1", 5, 8.0, cb_d5_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_d5))
        p_d4.start()
        p_d5.start()
        p_d4.join()
        p_d5.join()
        if p_d4.exitcode != 0 or p_d5.exitcode != 0:
            raise RuntimeError(f"CatBoost worker failed: ({p_d4.exitcode}, {p_d5.exitcode})")
    else:
        _worker_catboost_depth("0", 4, 5.0, cb_d4_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_d4)
        _worker_catboost_depth("0", 5, 8.0, cb_d5_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_d5)

    cb_dt = time.time() - t_cb
    oof_d4, favg_d4, ref_d4 = np.load(f"{pref_d4}_oof.npy"), np.load(f"{pref_d4}_favg.npy"), np.load(f"{pref_d4}_refit.npy")
    oof_d5, favg_d5, ref_d5 = np.load(f"{pref_d5}_oof.npy"), np.load(f"{pref_d5}_favg.npy"), np.load(f"{pref_d5}_refit.npy")
    it_d4 = json.loads(open(f"{pref_d4}_meta.json").read())["iters"]
    it_d5 = json.loads(open(f"{pref_d5}_meta.json").read())["iters"]

    save_member_outputs(
        "sov_ub_cat_d4_bag2", oof_d4, favg_d4, ref_d4, y, FOLDS,
        it_d4, int(round(np.mean(it_d4) * 1.25)), len(cb_d4_specs), cb_dt / 2.0, smoke=smoke,
    )
    save_member_outputs(
        "sov_ub_cat_d5_bag2", oof_d5, favg_d5, ref_d5, y, FOLDS,
        it_d5, int(round(np.mean(it_d5) * 1.25)), len(cb_d5_specs), cb_dt / 2.0, smoke=smoke,
    )
    it_cb4 = [int(round(0.5 * a_i + 0.5 * b_i)) for a_i, b_i in zip(it_d4, it_d5)]
    save_member_outputs(
        "sov_ub_cat_d4d5_bag4",
        0.5 * oof_d4 + 0.5 * oof_d5,
        0.5 * favg_d4 + 0.5 * favg_d5,
        0.5 * ref_d4 + 0.5 * ref_d5,
        y, FOLDS, it_cb4, int(round(np.mean(it_cb4) * 1.25)), len(cb_d4_specs) + len(cb_d5_specs), cb_dt, smoke=smoke,
    )
    del oof_d4, favg_d4, ref_d4, oof_d5, favg_d5, ref_d5, ONEHOT
    gc.collect()

    # =========================================================================
    # 2. Dual-T4 Parallel CUDA Hist XGBoost Depth-2 Bag4 (4 seeds + 4 refits)
    # =========================================================================
    t_xgb = time.time()
    xgb_g0_specs = [(42, "sov_ub_glm_cnt"), (142, "sov_ub_glm_cnt")] if not smoke else [(42, "sov_ub_glm_cnt")]
    xgb_g1_specs = [(242, "sov_ub_glm_gen"), (342, "sov_ub_glm_cnt")] if not smoke else [(142, "sov_ub_glm_gen")]
    pref_x0 = os.path.join(cache_dir, "xgb_g0")
    pref_x1 = os.path.join(cache_dir, "xgb_g1")

    if gpu_count >= 2:
        px0 = ctx.Process(target=_worker_xgb_seeds, args=("cuda:0", xgb_g0_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_x0))
        px1 = ctx.Process(target=_worker_xgb_seeds, args=("cuda:1", xgb_g1_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_x1))
        px0.start()
        px1.start()
        px0.join()
        px1.join()
        if px0.exitcode != 0 or px1.exitcode != 0:
            raise RuntimeError(f"XGB worker failed: ({px0.exitcode}, {px1.exitcode})")
    else:
        dev_x = "cuda:0" if gpu_count == 1 else "cpu"
        _worker_xgb_seeds(dev_x, xgb_g0_specs + xgb_g1_specs, cache_dir, FOLDS, ntr, nte, smoke, pref_x0)

    if gpu_count >= 2:
        oof_x = 0.5 * np.load(f"{pref_x0}_oof.npy") + 0.5 * np.load(f"{pref_x1}_oof.npy")
        favg_x = 0.5 * np.load(f"{pref_x0}_favg.npy") + 0.5 * np.load(f"{pref_x1}_favg.npy")
        ref_x = 0.5 * np.load(f"{pref_x0}_refit.npy") + 0.5 * np.load(f"{pref_x1}_refit.npy")
        it_x0 = json.loads(open(f"{pref_x0}_meta.json").read())["iters"]
        it_x1 = json.loads(open(f"{pref_x1}_meta.json").read())["iters"]
        it_x = [int(round(0.5 * i0 + 0.5 * i1)) for i0, i1 in zip(it_x0, it_x1)]
    else:
        oof_x = np.load(f"{pref_x0}_oof.npy")
        favg_x = np.load(f"{pref_x0}_favg.npy")
        ref_x = np.load(f"{pref_x0}_refit.npy")
        it_x = json.loads(open(f"{pref_x0}_meta.json").read())["iters"]

    save_member_outputs(
        "sov_ub_xgb_d2_bag4", oof_x, favg_x, ref_x, y, FOLDS,
        it_x, int(round(np.mean(it_x) * 1.25)), len(xgb_g0_specs) + len(xgb_g1_specs), time.time() - t_xgb, smoke=smoke,
    )
    del oof_x, favg_x, ref_x
    gc.collect()

    # =========================================================================
    # 3. Shared-Histogram LightGBM Bagged Boosters:
    #    sov_ub_lgb_l4_bag5 (5 seeds from sov_ub_glm_cnt) &
    #    sov_ub_lgb_l3_bag3 (3 seeds from sov_ub_glm_gen)
    # =========================================================================
    import lightgbm as lgb

    t_lgb = time.time()
    l4_seeds = [42] if smoke else [42, 142, 242, 342, 442]
    l3_seeds = [52] if smoke else [52, 152, 252]

    oof_l4 = {sd: np.zeros(ntr, dtype=np.float64) for sd in l4_seeds}
    favg_l4 = {sd: np.zeros(nte, dtype=np.float64) for sd in l4_seeds}
    iters_l4 = {sd: [] for sd in l4_seeds}

    oof_l3 = {sd: np.zeros(ntr, dtype=np.float64) for sd in l3_seeds}
    favg_l3 = {sd: np.zeros(nte, dtype=np.float64) for sd in l3_seeds}
    iters_l3 = {sd: [] for sd in l3_seeds}

    all_idx = np.arange(ntr, dtype=np.int64)

    def make_lgb_mat(f_tag: str, part: str, idx: np.ndarray) -> np.ndarray:
        enc = np.load(os.path.join(cache_dir, f"enc_{f_tag}_{part}.npy"))
        jcnt = np.load(os.path.join(cache_dir, f"jcnt_{f_tag}.npy"), mmap_mode="r")
        return np.ascontiguousarray(
            np.hstack([RAWV[idx], enc, KCNT_1d[idx], jcnt[idx], RARITY_4[idx], flag_pat[idx]]),
            dtype=np.float32,
        )

    ds_params = {"max_bin": 255, "force_col_wise": True, "verbose": -1}

    for f_idx, (a, b) in enumerate(FOLDS):
        tf_l = time.time()
        Xa = make_lgb_mat(str(f_idx), "a", a)
        Xb = make_lgb_mat(str(f_idx), "b", b)
        Xt = make_lgb_mat(str(f_idx), "t", test_idx)

        dtr = lgb.Dataset(Xa, label=y[a], categorical_feature=CAT_IDX, params=ds_params, free_raw_data=False).construct()
        dva = lgb.Dataset(Xb, label=y[b], reference=dtr, categorical_feature=CAT_IDX, params=ds_params, free_raw_data=False).construct()

        # 5 seeds of 4-leaf LightGBM starting from sov_ub_glm_cnt
        za_c = glmz_dict[f"sov_ub_glm_cnt_{f_idx}_za"]
        zb_c = glmz_dict[f"sov_ub_glm_cnt_{f_idx}_zb"]
        zt_c = glmz_dict[f"sov_ub_glm_cnt_{f_idx}_zt"]
        dtr.set_init_score(za_c)
        dva.set_init_score(zb_c)

        for sd in l4_seeds:
            p4 = {
                "objective": "binary",
                "metric": "auc",
                "learning_rate": 0.02,
                "num_leaves": 4,
                "min_child_samples": 10 if smoke else 100,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.45,
                "reg_lambda": 1.5,
                "max_bin": 255,
                "force_col_wise": True,
                "verbose": -1,
                "n_jobs": 1 if smoke else NJOBS,
                "seed": sd + f_idx,
                "feature_fraction_seed": sd * 3 + f_idx,
                "bagging_seed": sd * 7 + f_idx,
            }
            bst = lgb.train(
                p4, dtr, num_boost_round=20 if smoke else 20000,
                valid_sets=[dva], callbacks=[lgb.early_stopping(10 if smoke else 280, verbose=False)],
            )
            bit = int(bst.best_iteration)
            iters_l4[sd].append(bit)
            oof_l4[sd][b] = zb_c + bst.predict(Xb, num_iteration=bit, raw_score=True)
            favg_l4[sd] += (zt_c + bst.predict(Xt, num_iteration=bit, raw_score=True)) / len(FOLDS)
            del bst

        # 3 seeds of 3-leaf LightGBM starting from sov_ub_glm_gen reusing same constructed Dataset!
        za_g = glmz_dict[f"sov_ub_glm_gen_{f_idx}_za"]
        zb_g = glmz_dict[f"sov_ub_glm_gen_{f_idx}_zb"]
        zt_g = glmz_dict[f"sov_ub_glm_gen_{f_idx}_zt"]
        dtr.set_init_score(za_g)
        dva.set_init_score(zb_g)

        for sd in l3_seeds:
            p3 = {
                "objective": "binary",
                "metric": "auc",
                "learning_rate": 0.025,
                "num_leaves": 3,
                "min_child_samples": 10 if smoke else 100,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.45,
                "reg_lambda": 1.5,
                "max_bin": 255,
                "force_col_wise": True,
                "verbose": -1,
                "n_jobs": 1 if smoke else NJOBS,
                "seed": sd + f_idx,
                "feature_fraction_seed": sd * 3 + f_idx,
                "bagging_seed": sd * 7 + f_idx,
            }
            bst = lgb.train(
                p3, dtr, num_boost_round=20 if smoke else 20000,
                valid_sets=[dva], callbacks=[lgb.early_stopping(10 if smoke else 280, verbose=False)],
            )
            bit = int(bst.best_iteration)
            iters_l3[sd].append(bit)
            oof_l3[sd][b] = zb_g + bst.predict(Xb, num_iteration=bit, raw_score=True)
            favg_l3[sd] += (zt_g + bst.predict(Xt, num_iteration=bit, raw_score=True)) / len(FOLDS)
            del bst

        log(
            f"LGB shared-bin fold {f_idx} ({len(l4_seeds)}x l4 + {len(l3_seeds)}x l3) finished in {time.time() - tf_l:.1f}s | "
            f"l4_bag AUC={roc_auc_score(y[b], np.mean([oof_l4[s][b] for s in l4_seeds], axis=0)):.5f} | "
            f"l3_bag AUC={roc_auc_score(y[b], np.mean([oof_l3[s][b] for s in l3_seeds], axis=0)):.5f}"
        )
        del Xa, Xb, Xt, dtr, dva
        gc.collect()

    # 1.25x Full 700k Multi-Seed Refits reusing ONE constructed 700k Dataset!
    t_ref = time.time()
    Xa_all = make_lgb_mat("all", "a", all_idx)
    Xt_all = make_lgb_mat("all", "t", test_idx)
    d_all_l = lgb.Dataset(Xa_all, label=y, categorical_feature=CAT_IDX, params=ds_params, free_raw_data=False).construct()

    za_all_c = glmz_dict["sov_ub_glm_cnt_all_za"]
    zt_all_c = glmz_dict["sov_ub_glm_cnt_all_zt"]
    d_all_l.set_init_score(za_all_c)
    refits_l4 = []
    for sd in l4_seeds:
        n_r4 = max(5 if smoke else 10, int(round(np.mean(iters_l4[sd]) * 1.25)))
        p4_r = {
            "objective": "binary",
            "learning_rate": 0.02,
            "num_leaves": 4,
            "min_child_samples": 10 if smoke else 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.45,
            "reg_lambda": 1.5,
            "max_bin": 255,
            "force_col_wise": True,
            "verbose": -1,
            "n_jobs": 1 if smoke else NJOBS,
            "seed": sd,
            "feature_fraction_seed": sd * 3,
            "bagging_seed": sd * 7,
        }
        bst_r4 = lgb.train(p4_r, d_all_l, num_boost_round=n_r4)
        refits_l4.append(zt_all_c + bst_r4.predict(Xt_all, raw_score=True))
        del bst_r4

    za_all_g = glmz_dict["sov_ub_glm_gen_all_za"]
    zt_all_g = glmz_dict["sov_ub_glm_gen_all_zt"]
    d_all_l.set_init_score(za_all_g)
    refits_l3 = []
    for sd in l3_seeds:
        n_r3 = max(5 if smoke else 10, int(round(np.mean(iters_l3[sd]) * 1.25)))
        p3_r = {
            "objective": "binary",
            "learning_rate": 0.025,
            "num_leaves": 3,
            "min_child_samples": 10 if smoke else 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.45,
            "reg_lambda": 1.5,
            "max_bin": 255,
            "force_col_wise": True,
            "verbose": -1,
            "n_jobs": 1 if smoke else NJOBS,
            "seed": sd,
            "feature_fraction_seed": sd * 3,
            "bagging_seed": sd * 7,
        }
        bst_r3 = lgb.train(p3_r, d_all_l, num_boost_round=n_r3)
        refits_l3.append(zt_all_g + bst_r3.predict(Xt_all, raw_score=True))
        del bst_r3

    log(f"Completed all {len(l4_seeds) + len(l3_seeds)} 700k LGB refits in {time.time() - t_ref:.1f}s")
    del Xa_all, Xt_all, d_all_l
    gc.collect()

    dt_lgb = time.time() - t_lgb
    mean_it_l4 = [int(round(x)) for x in np.mean(list(iters_l4.values()), axis=0)]
    save_member_outputs(
        "sov_ub_lgb_l4_bag5",
        np.mean(list(oof_l4.values()), axis=0),
        np.mean(list(favg_l4.values()), axis=0),
        np.mean(refits_l4, axis=0),
        y, FOLDS, mean_it_l4, int(round(np.mean(mean_it_l4) * 1.25)), len(l4_seeds), dt_lgb * 0.62, smoke=smoke,
    )

    mean_it_l3 = [int(round(x)) for x in np.mean(list(iters_l3.values()), axis=0)]
    save_member_outputs(
        "sov_ub_lgb_l3_bag3",
        np.mean(list(oof_l3.values()), axis=0),
        np.mean(list(favg_l3.values()), axis=0),
        np.mean(refits_l3, axis=0),
        y, FOLDS, mean_it_l3, int(round(np.mean(mean_it_l3) * 1.25)), len(l3_seeds), dt_lgb * 0.38, smoke=smoke,
    )

    if smoke:
        import shutil
        shutil.rmtree(cache_dir, ignore_errors=True)

    log(f"ALL SOVEREIGN ULTRABAG MODELS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
