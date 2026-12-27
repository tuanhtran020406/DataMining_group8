#!/usr/bin/env python3
"""
S6E11 Beyond-SOTA Sovereign Cloud GPU Kernel:
  - Raw-CSV dtype=str GPT-2 BPE sub-tokens (floats + multi-digit ints)
  - Exact raw-CSV string format/length/trailing-zero signatures ("0.8" vs "0.80")
  - Multi-Seed (0..3) Inner Cross-Fitted Bayesian TE + Cross-Field Token Pooling (POOL1/POOL2/MARKOV)
  - KCNT + Row-Level Generative Rarity Stats (min/mean/std/max/q25 log1p(KCNT), ultra-rare counts KCNT <= 1, 3, 10)
  - Strictly Within-Outer-Fold Deviance (G-test) Screening across all 277 2-Way Categorical/Flag/Quantized-Float Pairs
  - GLM (newton-cholesky) + CatBoost GPU depth=4 & depth=5 GLM-Boost + XGB GPU & LGB GLM-Boost + 1.25x 700k Refits

Slug: tanluu/s6e11-gpu-sovereign-innov-v1
"""
import argparse
import gc
import hashlib
import json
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
KERNEL_SLUG = "tanluu/s6e11-gpu-sovereign-innov-v1"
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
DISC_INTS = [c for c in NUMS if c not in FLOATS]
INT_BPE_COLS = ["txn_count_last_24h", "card_age_months", "customer_age", "time_of_day_hour"]
POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1 = ["velocity_score", "merchant_risk_score"]
K_TOP_JOINTS = 16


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
        f"SAVED {name} | Pooled OOF AUC: {pooled_auc:.6f} | Mean Fold: {mean_fold_auc:.6f} | "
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


def build_sovereign_features(
    full: pd.DataFrame,
    train_path: str,
    test_path: str,
    ntr: int,
    nte: int,
    smoke_rows: int = 0,
):
    """
    Constructs:
      - KMAT_base: 1D exact raw-CSV string keys, float value keys, digit slice keys,
        GPT-2 BPE sub-token keys, string format signature keys, and 6-bit flag bitmask
      - KCNT_base: Unconditional density counts across train + test
      - RARITY_MAT: 12 row-level generative rarity features across the 24 columns & BPE keys
      - STR_FMT_MAT: 28 continuous string format/length/trailing-zero features
      - GROUPS, MARKOV: Cross-field token pooling & Markov transition structures
      - SCREEN_FIXED: Pre-factorized discrete variables (CATS + FLAGS + DISC_INTS + exact_mrs)
        for ultra-fast strictly-within-fold 2-way G-test deviance screening
    """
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
    # 1. Exact raw-CSV string value keys across all 24 columns (preserves "0.8" vs "0.80"!)
    raw24_key_names = []
    for c in FEATS:
        kn = f"v_raw_{c}"
        K[kn] = STR[c].values
        raw24_key_names.append(kn)

    # 2. Parsed numeric float value keys + exact digit slice keys
    for c in FLOATS:
        x = full[c].values.astype(np.float64)
        K[f"v_flt_{c}"] = x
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

    # 4. Raw CSV String Format, Length & Trailing-Zero Features
    fmt_cols = []
    slen_mat = []
    dlen_mat = []
    tzero_mat = []
    for c in FLOATS:
        s_col = STR[c]
        slen = s_col.str.len().values.astype(np.int32)
        dec_part = s_col.str.split(".").str[1].fillna("")
        dlen = dec_part.str.len().values.astype(np.int32)
        tzero = ((dlen > 0) & s_col.str.endswith("0").values).astype(np.int32)
        dzero = ((dlen == 0) | s_col.str.endswith(".00").values).astype(np.int32)
        lchar = s_col.str[-1].values

        K[f"lchar_{c}"] = lchar
        K[f"fmtsig_{c}"] = slen * 10 + dlen * 2 + tzero

        fmt_cols.extend([
            slen.astype(np.float32),
            dlen.astype(np.float32),
            tzero.astype(np.float32),
            dzero.astype(np.float32),
        ])
        slen_mat.append(slen)
        dlen_mat.append(dlen)
        tzero_mat.append(tzero)

    slen_arr = np.column_stack(slen_mat).astype(np.float32)
    dlen_arr = np.column_stack(dlen_mat).astype(np.int32)
    tzero_arr = np.column_stack(tzero_mat).astype(np.int32)
    fmt_cols.extend([
        (dlen_arr == 1).sum(axis=1).astype(np.float32),
        tzero_arr.sum(axis=1).astype(np.float32),
        slen_arr.mean(axis=1).astype(np.float32),
        slen_arr.std(axis=1).astype(np.float32),
    ])
    STR_FMT_MAT = np.column_stack(fmt_cols).astype(np.float32)  # (N_ALL, 28)
    del slen_arr, dlen_arr, tzero_arr, fmt_cols

    # 5. GPT-2 BPE Sub-Tokens across all 6 FLOATS + 4 multi-digit integer columns
    gpt2 = load_gpt2_tokenizer()
    TOK_FLT = None
    bpe_key_names = []
    if gpt2 is not None:
        TOK_FLT = {}
        for c in FLOATS:
            uniq = STR[c].unique()
            tmap = {v: gpt2.encode(" " + v).tokens for v in uniq}
            p = TOK_FLT[c] = STR[c].map(tmap)
            K[f"t1_{c}"] = p.str[0].values
            K[f"t2_{c}"] = p.map(lambda t: t[1] if len(t) > 1 else "").values
            K[f"tl_{c}"] = p.str[-1].values
            K[f"tn_{c}"] = p.str.len().values
            bpe_key_names.extend([f"t1_{c}", f"t2_{c}", f"tl_{c}", f"tn_{c}"])
        for c in INT_BPE_COLS:
            uniq = STR[c].unique()
            tmap = {v: gpt2.encode(" " + v).tokens for v in uniq}
            p = STR[c].map(tmap)
            K[f"t1_int_{c}"] = p.str[0].values
            K[f"tl_int_{c}"] = p.str[-1].values
            bpe_key_names.extend([f"t1_int_{c}", f"tl_int_{c}"])
        log(f"Extracted {len(bpe_key_names)} GPT-2 BPE sub-token keys from raw CSV strings")
    else:
        log("WARNING: GPT-2 tokenizer unavailable, proceeding with digit/char keys")

    knames = list(K.keys())
    codes = [factorize_1d(K[n]) for n in knames]
    KMAT_base = np.column_stack(codes)
    NCAT_base = np.array([int(c.max()) + 1 for c in codes], dtype=np.int32)
    KCNT_base = np.column_stack([np.bincount(KMAT_base[:, j])[KMAT_base[:, j]] for j in range(KMAT_base.shape[1])]).astype(np.float32)

    # 6. Row-Level Generative Rarity Stats across the 24 exact columns & BPE sub-tokens
    idx_raw24 = [knames.index(kn) for kn in raw24_key_names]
    flt_pos_in_24 = [FEATS.index(c) for c in FLOATS]
    KCNT_24 = KCNT_base[:, idx_raw24]
    LOG_KCNT_24 = np.log1p(KCNT_24)

    rarity_cols = [
        np.min(LOG_KCNT_24, axis=1),
        np.mean(LOG_KCNT_24, axis=1),
        np.std(LOG_KCNT_24, axis=1),
        np.max(LOG_KCNT_24, axis=1),
        np.percentile(LOG_KCNT_24, 25, axis=1),
        (KCNT_24 <= 3).sum(axis=1).astype(np.float32),
        (KCNT_24 == 1).sum(axis=1).astype(np.float32),
        (KCNT_24 <= 10).sum(axis=1).astype(np.float32),
        np.min(LOG_KCNT_24[:, flt_pos_in_24], axis=1),
        np.mean(LOG_KCNT_24[:, flt_pos_in_24], axis=1),
    ]
    if bpe_key_names:
        idx_bpe = [knames.index(kn) for kn in bpe_key_names]
        KCNT_bpe = KCNT_base[:, idx_bpe]
        LOG_KCNT_bpe = np.log1p(KCNT_bpe)
        rarity_cols.extend([
            np.mean(LOG_KCNT_bpe, axis=1),
            np.min(LOG_KCNT_bpe, axis=1),
            (KCNT_bpe <= 3).sum(axis=1).astype(np.float32),
        ])
    RARITY_MAT = np.column_stack(rarity_cols).astype(np.float32)
    del K, codes, KCNT_24, LOG_KCNT_24
    gc.collect()

    # 7. Cross-Field Token Pooling (POOL1/POOL2/MARKOV)
    GROUPS, MARKOV = None, None
    if TOK_FLT is not None:
        dec = lambda c: STR[c].str.split(".").str[1].fillna("").astype(str)
        lit = lambda c: TOK_FLT[c].map(lambda t: t[t.index(".") - 1] if ("." in t and t.index(".") > 0) else t[-1])
        GROUPS = []
        for mem, fn in [(POOL2, dec), (POOL2, lambda c: dec(c).str[:1]), (POOL1, dec), (POOL1, lit)]:
            v = pd.concat([fn(c) for c in mem], ignore_index=True)
            GROUPS.append(factorize_1d(v).reshape(len(mem), -1).T.copy())
        MARKOV = [factorize_1d(lit(c) + "|" + dec(c)) for c in POOL2]
        log(f"Built {len(GROUPS)} cross-field token groups & {len(MARKOV)} Markov keys")

    del STR, TOK_FLT
    gc.collect()

    # 8. Pre-factorize non-float screening columns (CATS + FLAGS + DISC_INTS + exact_mrs)
    screen_fixed = {}
    for c in CATS + FLAGS + DISC_INTS:
        cd = factorize_1d(full[c].astype(str).values if c in CATS else full[c].values)
        screen_fixed[c] = (cd, int(cd.max()) + 1)
    exact_mrs_cd = factorize_1d(np.round(full["merchant_risk_score"].values * 100).astype(np.int64))
    float_vals = np.ascontiguousarray(full[FLOATS].values, dtype=np.float64)

    log(
        f"Built Sovereign Base Features: KMAT_base={KMAT_base.shape}, "
        f"RARITY_MAT={RARITY_MAT.shape}, STR_FMT_MAT={STR_FMT_MAT.shape}"
    )
    return (
        KMAT_base,
        NCAT_base,
        KCNT_base,
        RARITY_MAT,
        STR_FMT_MAT,
        GROUPS,
        MARKOV,
        screen_fixed,
        exact_mrs_cd,
        float_vals,
    )


def te_rate(k: np.ndarray, t: np.ndarray, ncat: int, prior: float, smooth: float) -> np.ndarray:
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)


def te_fold_bagged(
    a: np.ndarray,
    b: np.ndarray,
    KMAT: np.ndarray,
    NCAT: np.ndarray,
    y: np.ndarray,
    ntr: int,
    smooth: float = 20.0,
    inner: int = 5,
    seeds: tuple = (0, 1, 2, 3),
):
    ya = y[a].astype(np.float64)
    Ka, Kb, Kt = KMAT[a], KMAT[b], KMAT[ntr:]
    n_keys = KMAT.shape[1]

    Ea = np.zeros(Ka.shape, dtype=np.float32)
    Eb = np.zeros(Kb.shape, dtype=np.float32)
    Et = np.zeros(Kt.shape, dtype=np.float32)

    inner_splits = [
        list(StratifiedKFold(inner, shuffle=True, random_state=sd).split(np.zeros(len(a)), ya))
        for sd in seeds
    ]
    w_seed = 1.0 / len(seeds)

    for j in range(n_keys):
        nc = int(NCAT[j])
        kj = Ka[:, j]
        col_acc = np.zeros(len(a), dtype=np.float32)
        for splits in inner_splits:
            for i_idx, o_idx in splits:
                rates_in = te_rate(kj[i_idx], ya[i_idx], nc, float(ya[i_idx].mean()), smooth)
                col_acc[o_idx] += w_seed * rates_in[kj[o_idx]].astype(np.float32)
        Ea[:, j] = col_acc

        rates_out = te_rate(kj, ya, nc, float(ya.mean()), smooth)
        if len(b) > 0:
            Eb[:, j] = rates_out[Kb[:, j]]
        Et[:, j] = rates_out[Kt[:, j]]

    return Ea, Eb, Et


def screen_and_encode_joints_fold(
    f_key,
    a: np.ndarray,
    b: np.ndarray,
    screen_fixed: dict,
    exact_mrs_cd: np.ndarray,
    float_vals: np.ndarray,
    y: np.ndarray,
    ntr: int,
    top_k: int = K_TOP_JOINTS,
    smooth: float = 50.0,
    inner: int = 5,
    seeds: tuple = (0, 1, 2, 3),
):
    """
    Strictly within-outer-fold Deviance (G-test) screening across all 277 2-way pairs
    of (5 CATS + 6 FLAGS + 7 DISC_INTS + 6 fold-quantized q10 FLOATS + exact cat_x_mrs).
    Quantile edges AND G-test statistics use ONLY outer-train indices `a`!
    """
    ya = y[a].astype(np.float64)
    prior = float(ya.mean())
    l0 = float(np.log(np.clip(prior, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(prior, 1e-6, 1.0 - 1e-6))))

    vars_pool = []
    for name, (cd, nc) in screen_fixed.items():
        vars_pool.append((name, cd, nc))

    # Quantize floats to deciles strictly on outer-train `a`
    for j, c in enumerate(FLOATS):
        edges = np.unique(np.quantile(float_vals[a, j], np.linspace(0.0, 1.0, 11)))
        q_cd = np.digitize(float_vals[:, j], edges[1:-1]).astype(np.int32)
        vars_pool.append((f"q10:{c}", q_cd, int(q_cd.max()) + 1))

    # Precompute 1D smoothed marginal logits on `a` for all 24 variables
    marg_logits = []
    for _, cd, nc in vars_pool:
        ca = cd[a]
        p_u = (np.bincount(ca, weights=ya, minlength=nc) + prior * 2.0) / (np.bincount(ca, minlength=nc) + 2.0)
        marg_logits.append(logit_safe(p_u)[ca])

    scored_pairs = []
    n_vars = len(vars_pool)
    for i in range(n_vars):
        ni, cdi, nci = vars_pool[i]
        li = marg_logits[i]
        cai = cdi[a].astype(np.int64)
        for j in range(i + 1, n_vars):
            nj, cdj, ncj = vars_pool[j]
            lj = marg_logits[j]
            caj = cdj[a].astype(np.int64)
            n_comb = nci * ncj
            comb_a = cai * ncj + caj
            s = np.bincount(comb_a, weights=ya, minlength=n_comb)
            n = np.bincount(comb_a, minlength=n_comb)
            p_add = expit(np.clip(li + lj - l0, -25.0, 25.0))
            r = np.bincount(comb_a, weights=p_add, minlength=n_comb) / np.maximum(n, 1)
            r = np.clip(r, 1e-7, 1.0 - 1e-7)
            with np.errstate(divide="ignore", invalid="ignore"):
                g = np.where(s > 0, s * np.log(s / (n * r)), 0.0) + np.where(
                    n > s, (n - s) * np.log((n - s) / (n * (1.0 - r))), 0.0
                )
            G_stat = 2.0 * float(np.nansum(g))
            df_stat = max(1, int((n > 0).sum()) - 1 - (nci - 1) - (ncj - 1))
            excess = G_stat - 1.35 * df_stat
            scored_pairs.append((excess, G_stat, df_stat, f"{ni}__x__{nj}", cdi, cdj, ncj))

    # Also test exact (merchant_category, exact merchant_risk_score) strictly on `a`
    mc_cd, mc_nc = screen_fixed["merchant_category"]
    mrs_nc = int(exact_mrs_cd.max()) + 1
    p_mc = (np.bincount(mc_cd[a], weights=ya, minlength=mc_nc) + prior * 2.0) / (np.bincount(mc_cd[a], minlength=mc_nc) + 2.0)
    p_mr = (np.bincount(exact_mrs_cd[a], weights=ya, minlength=mrs_nc) + prior * 2.0) / (np.bincount(exact_mrs_cd[a], minlength=mrs_nc) + 2.0)
    comb_ex_all = factorize_1d(mc_cd.astype(np.int64) * mrs_nc + exact_mrs_cd.astype(np.int64))
    nc_ex = int(comb_ex_all.max()) + 1
    comb_ex_a = comb_ex_all[a]
    s_ex = np.bincount(comb_ex_a, weights=ya, minlength=nc_ex)
    n_ex = np.bincount(comb_ex_a, minlength=nc_ex)
    p_add_ex = expit(np.clip(logit_safe(p_mc)[mc_cd[a]] + logit_safe(p_mr)[exact_mrs_cd[a]] - l0, -25.0, 25.0))
    r_ex = np.clip(np.bincount(comb_ex_a, weights=p_add_ex, minlength=nc_ex) / np.maximum(n_ex, 1), 1e-7, 1.0 - 1e-7)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_ex = np.where(s_ex > 0, s_ex * np.log(s_ex / (n_ex * r_ex)), 0.0) + np.where(
            n_ex > s_ex, (n_ex - s_ex) * np.log((n_ex - s_ex) / (n_ex * (1.0 - r_ex))), 0.0
        )
    G_ex = 2.0 * float(np.nansum(g_ex))
    df_ex = max(1, int((n_ex > 0).sum()) - 1 - (mc_nc - 1) - (mrs_nc - 1))
    scored_pairs.append((G_ex - 1.35 * df_ex, G_ex, df_ex, "merchant_category__x__exact_mrs", None, None, nc_ex))

    scored_pairs.sort(key=lambda t: t[0], reverse=True)
    chosen = scored_pairs[:top_k]

    j_codes = []
    j_ncats = []
    j_names = []
    for excess, G_st, df_st, pname, cdi, cdj, ncj in chosen:
        if cdi is None:
            jc = comb_ex_all
            jnc = nc_ex
        else:
            jc = factorize_1d(cdi.astype(np.int64) * ncj + cdj.astype(np.int64))
            jnc = int(jc.max()) + 1
        j_codes.append(jc)
        j_ncats.append(jnc)
        j_names.append(f"{pname}(G={G_st:.0f},df={df_st})")

    JMAT = np.column_stack(j_codes)
    JNCAT = np.array(j_ncats, dtype=np.int32)
    JCNT = np.column_stack([np.bincount(JMAT[:, k])[JMAT[:, k]] for k in range(JMAT.shape[1])]).astype(np.float32)

    if f_key in (0, "all"):
        log(f"Fold {f_key} screened 277 pairs -> top-{top_k}: {j_names[:6]} ...")

    Ja, Jb, Jt = te_fold_bagged(a, b, JMAT, JNCAT, y, ntr, smooth=smooth, inner=inner, seeds=seeds)
    return Ja, Jb, Jt, JCNT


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


def gen_fold_bagged(
    a: np.ndarray,
    b: np.ndarray,
    y: np.ndarray,
    GROUPS: list,
    MARKOV: list,
    ntr: int,
    nte: int,
    inner: int = 5,
    seeds: tuple = (0, 1, 2, 3),
):
    Ga = None
    w_seed = 1.0 / len(seeds)
    for sd in seeds:
        skf = StratifiedKFold(inner, shuffle=True, random_state=sd)
        for i_idx, o_idx in skf.split(np.zeros(len(a)), y[a]):
            E = gen_encode(a[i_idx], a[o_idx], y, GROUPS, MARKOV)
            if Ga is None:
                Ga = np.zeros((len(a), E.shape[1]), dtype=np.float32)
            Ga[o_idx] += w_seed * E
    target_rows = np.concatenate([b, np.arange(ntr, ntr + nte)])
    E_out = gen_encode(a, target_rows, y, GROUPS, MARKOV)
    return Ga, E_out[: len(b)], E_out[len(b) :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-rows", type=int, default=0, help="Local smoke test row count")
    args = ap.parse_args()
    smoke = args.smoke_rows > 0

    log(f"Starting {KERNEL_SLUG} | CPUs={NJOBS} | smoke={smoke}")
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

    (
        KMAT_base,
        NCAT_base,
        KCNT_base,
        RARITY_MAT,
        STR_FMT_MAT,
        GROUPS,
        MARKOV,
        screen_fixed,
        exact_mrs_cd,
        float_vals,
    ) = build_sovereign_features(full, train_path, test_path, ntr, nte, smoke_rows=args.smoke_rows)

    # Build raw numeric + factorized cat + cents + flag_pattern views
    RAW = full[NUMS + FLAGS].copy()
    for c in CATS:
        RAW[c] = pd.factorize(full[c].astype(str), sort=True)[0].astype(np.int16)
    for c in FLOATS:
        RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
    CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
    RAWV = RAW.values.astype(np.float32)

    flag_pattern = np.zeros((len(full), 1), dtype=np.float32)
    for m_idx, fc in enumerate(FLAGS):
        flag_pattern[:, 0] += full[fc].values.astype(np.float32) * (2**m_idx)

    ONEHOT = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
    BASE = np.hstack([full[FLAGS].values.astype(np.float32), ONEHOT])
    del RAW, full
    gc.collect()

    ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
    SPLITS = list(enumerate(FOLDS)) + [("all", ALL_SPLIT)]

    log("Computing 4-seed Cross-Fitted TE, Cross-Field Token Pooling & Fold-Screened 2-Way G-test Pairs...")
    t_enc = time.time()
    ENC_CACHE = {}
    GEN_CACHE = {}
    JOINT_CACHE = {}
    for f_key, (a, b) in SPLITS:
        ENC_CACHE[f_key] = te_fold_bagged(a, b, KMAT_base, NCAT_base, y, ntr, smooth=20.0, inner=5, seeds=(0, 1, 2, 3))
        if GROUPS is not None:
            GEN_CACHE[f_key] = gen_fold_bagged(a, b, y, GROUPS, MARKOV, ntr, nte, inner=5, seeds=(0, 1, 2, 3))
        JOINT_CACHE[f_key] = screen_and_encode_joints_fold(
            f_key, a, b, screen_fixed, exact_mrs_cd, float_vals, y, ntr,
            top_k=K_TOP_JOINTS, smooth=50.0, inner=5, seeds=(0, 1, 2, 3),
        )
    log(f"Finished all 4-seed bagged encodings + fold-screened interactions in {time.time() - t_enc:.1f}s")
    del KMAT_base, GROUPS, MARKOV, screen_fixed, exact_mrs_cd, float_vals
    gc.collect()

    # =========================================================================
    # 1. Fit Sovereign Generator-Aware GLM: sov_glm_innov (newton-cholesky)
    # =========================================================================
    t_glm = time.time()
    GLMZ = {}
    glm_oof = np.zeros(ntr, dtype=np.float64)
    glm_favg = np.zeros(nte, dtype=np.float64)
    glm_refit = None
    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    LOGC_base = np.log1p(KCNT_base)
    AUX_CONT = np.hstack([LOGC_base, RARITY_MAT, STR_FMT_MAT]).astype(np.float32)
    del LOGC_base
    gc.collect()

    for f_key, (a, b) in SPLITS:
        Ea, Eb, Et = ENC_CACHE[f_key]
        Ja, Jb, Jt, JCNT_f = JOINT_CACHE[f_key]
        if f_key in GEN_CACHE:
            Ga, Gb, Gt = GEN_CACHE[f_key]
            Pa = np.hstack([Ea, Ja, Ga])
            Pb = np.hstack([Eb, Jb, Gb]) if len(b) > 0 else None
            Pt = np.hstack([Et, Jt, Gt])
        else:
            Pa = np.hstack([Ea, Ja])
            Pb = np.hstack([Eb, Jb]) if len(b) > 0 else None
            Pt = np.hstack([Et, Jt])

        # Fit scalers strictly on outer-train `a`!
        sc_logit = StandardScaler().fit(logit_safe(Pa))
        Za = sc_logit.transform(logit_safe(Pa))
        Zt = sc_logit.transform(logit_safe(Pt))
        Zb = sc_logit.transform(logit_safe(Pb)) if len(b) > 0 else None

        aux_f = np.hstack([AUX_CONT, np.log1p(JCNT_f)])
        sc_aux = StandardScaler().fit(aux_f[a])
        Aa = sc_aux.transform(aux_f[a])
        At = sc_aux.transform(aux_f[test_idx])
        Ab = sc_aux.transform(aux_f[b]) if len(b) > 0 else None

        Xa_g = np.hstack([Za, Aa, BASE[a]])
        Xt_g = np.hstack([Zt, At, BASE[test_idx]])
        clf = LogisticRegression(C=0.25, max_iter=200 if not smoke else 60, tol=1e-7, solver="newton-cholesky")
        clf.fit(Xa_g, y[a])
        za = clf.decision_function(Xa_g).astype(np.float64)
        zt = clf.decision_function(Xt_g).astype(np.float64)
        if f_key == "all":
            glm_refit = zt
            GLMZ["all"] = (za, None, zt)
        else:
            zb = clf.decision_function(np.hstack([Zb, Ab, BASE[b]])).astype(np.float64)
            glm_oof[b] = zb
            glm_favg += zt / len(FOLDS)
            GLMZ[f_key] = (za, zb, zt)
        del Xa_g, Xt_g, aux_f
        gc.collect()

    save_member_outputs(
        name="sov_glm_innov",
        oof_margin=glm_oof,
        foldavg_margin=glm_favg,
        refit_margin=glm_refit,
        y=y,
        folds=FOLDS,
        best_iters=[200] * 5,
        refit_iter=200,
        elapsed_sec=time.time() - t_glm,
        smoke=smoke,
    )
    del BASE, AUX_CONT
    gc.collect()

    def make_boost_matrix(idx: np.ndarray, E_part: np.ndarray, J_part: np.ndarray, JCNT_f: np.ndarray, G_part: np.ndarray = None, include_ohe: bool = False) -> np.ndarray:
        blocks = [
            RAWV[idx],
            flag_pattern[idx],
            E_part,
            J_part,
            KCNT_base[idx],
            JCNT_f[idx],
            RARITY_MAT[idx],
            STR_FMT_MAT[idx],
        ]
        if G_part is not None:
            blocks.insert(4, G_part)
        if include_ohe:
            blocks.insert(2, ONEHOT[idx])
        return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)

    # =========================================================================
    # 2. CatBoost GPU GLM-Boosters (depth=4 & depth=5 + 1.25x 700k Refits)
    # =========================================================================
    from catboost import CatBoostClassifier, CatBoostError, Pool
    import torch

    use_gpu = bool(torch.cuda.is_available()) and not smoke

    def run_catboost_innov(name: str, depth: int, l2_reg: float):
        t_m = time.time()
        oof_m = np.zeros(ntr, dtype=np.float64)
        favg_m = np.zeros(nte, dtype=np.float64)
        iters = []

        for f_idx, (a, b) in enumerate(FOLDS):
            Ea, Eb, Et = ENC_CACHE[f_idx]
            Ja, Jb, Jt, JCNT_f = JOINT_CACHE[f_idx]
            Ga, Gb, Gt = GEN_CACHE[f_idx] if f_idx in GEN_CACHE else (None, None, None)
            za, zb, zt = GLMZ[f_idx]

            Xa = make_boost_matrix(a, Ea, Ja, JCNT_f, Ga, include_ohe=True)
            Xb = make_boost_matrix(b, Eb, Jb, JCNT_f, Gb, include_ohe=True)
            Xt = make_boost_matrix(test_idx, Et, Jt, JCNT_f, Gt, include_ohe=True)

            p_tr = Pool(data=Xa, label=y[a].astype(np.float32), baseline=za)
            p_va = Pool(data=Xb, label=y[b].astype(np.float32), baseline=zb)
            p_te = Pool(data=Xt, baseline=zt)

            cb_params = dict(
                iterations=20 if smoke else 20000,
                learning_rate=0.03,
                depth=depth,
                l2_leaf_reg=l2_reg,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=10 if smoke else 250,
                random_seed=42 + f_idx,
                task_type="GPU" if use_gpu else "CPU",
                verbose=False,
            )
            if use_gpu:
                cb_params["devices"] = "0"

            try:
                cb = CatBoostClassifier(**cb_params)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)
            except CatBoostError as err:
                log(f"CatBoost AUC eval fallback to Logloss ({err})")
                cb_params["eval_metric"] = "Logloss"
                cb = CatBoostClassifier(**cb_params)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)

            best_it = max(1, int(cb.get_best_iteration()) + 1)
            iters.append(best_it)
            oof_m[b] = cb.predict(p_va, prediction_type="RawFormulaVal")
            favg_m += cb.predict(p_te, prediction_type="RawFormulaVal") / len(FOLDS)
            log(
                f"{name} fold {f_idx}: GLM {roc_auc_score(y[b], zb):.5f} -> "
                f"Boosted {roc_auc_score(y[b], oof_m[b]):.5f} ({best_it} trees)"
            )
            del Xa, Xb, Xt, p_tr, p_va, p_te, cb
            gc.collect()

        # 1.25x Full 700k Refit
        Ea_all, _, Et_all = ENC_CACHE["all"]
        Ja_all, _, Jt_all, JCNT_all = JOINT_CACHE["all"]
        Ga_all, _, Gt_all = GEN_CACHE["all"] if "all" in GEN_CACHE else (None, None, None)
        za_all, _, zt_all = GLMZ["all"]
        n_refit = max(5 if smoke else 10, int(round(np.mean(iters) * 1.25)))

        Xa_all = make_boost_matrix(all_idx, Ea_all, Ja_all, JCNT_all, Ga_all, include_ohe=True)
        Xt_all = make_boost_matrix(test_idx, Et_all, Jt_all, JCNT_all, Gt_all, include_ohe=True)
        p_all = Pool(data=Xa_all, label=y.astype(np.float32), baseline=za_all)
        p_te_all = Pool(data=Xt_all, baseline=zt_all)

        refit_kw = dict(
            iterations=n_refit,
            learning_rate=0.03,
            depth=depth,
            l2_leaf_reg=l2_reg,
            loss_function="Logloss",
            random_seed=42,
            task_type="GPU" if use_gpu else "CPU",
            verbose=False,
        )
        if use_gpu:
            refit_kw["devices"] = "0"
        cb_refit = CatBoostClassifier(**refit_kw)
        cb_refit.fit(p_all)
        refit_m = cb_refit.predict(p_te_all, prediction_type="RawFormulaVal")
        del Xa_all, Xt_all, p_all, p_te_all, cb_refit
        gc.collect()

        save_member_outputs(
            name=name,
            oof_margin=oof_m,
            foldavg_margin=favg_m,
            refit_margin=refit_m,
            y=y,
            folds=FOLDS,
            best_iters=iters,
            refit_iter=n_refit,
            elapsed_sec=time.time() - t_m,
            smoke=smoke,
        )

    run_catboost_innov("sov_catboost_glm_d4", depth=4, l2_reg=5.0)
    run_catboost_innov("sov_catboost_glm_d5", depth=5, l2_reg=8.0)

    # =========================================================================
    # 3. XGBoost Depth-2 GPU GLM-Booster (+ 1.25x 700k Refit)
    # =========================================================================
    import xgboost as xgb

    t_xgb = time.time()
    oof_x = np.zeros(ntr, dtype=np.float64)
    favg_x = np.zeros(nte, dtype=np.float64)
    iters_x = []
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.02,
        "max_depth": 2,
        "subsample": 0.8,
        "colsample_bytree": 0.45,
        "min_child_weight": 5,
        "reg_lambda": 1.5,
        "max_bin": 256,
        "tree_method": "hist",
        "device": "cuda" if use_gpu else "cpu",
        "seed": 42,
    }
    for f_idx, (a, b) in enumerate(FOLDS):
        Ea, Eb, Et = ENC_CACHE[f_idx]
        Ja, Jb, Jt, JCNT_f = JOINT_CACHE[f_idx]
        Ga, Gb, Gt = GEN_CACHE[f_idx] if f_idx in GEN_CACHE else (None, None, None)
        za, zb, zt = GLMZ[f_idx]
        Xa = make_boost_matrix(a, Ea, Ja, JCNT_f, Ga, include_ohe=False)
        Xb = make_boost_matrix(b, Eb, Jb, JCNT_f, Gb, include_ohe=False)
        Xt = make_boost_matrix(test_idx, Et, Jt, JCNT_f, Gt, include_ohe=False)

        dtr = xgb.DMatrix(Xa, label=y[a], base_margin=za)
        dva = xgb.DMatrix(Xb, label=y[b], base_margin=zb)
        dte = xgb.DMatrix(Xt, base_margin=zt)
        p_fold = dict(xgb_params, seed=42 + f_idx)
        bst = xgb.train(
            p_fold, dtr, num_boost_round=20 if smoke else 20000, evals=[(dva, "val")],
            early_stopping_rounds=10 if smoke else 300, verbose_eval=False,
        )
        best_it = int(bst.best_iteration) + 1
        iters_x.append(best_it)
        oof_x[b] = bst.predict(dva, iteration_range=(0, best_it), output_margin=True)
        favg_x += bst.predict(dte, iteration_range=(0, best_it), output_margin=True) / len(FOLDS)
        log(f"sov_xgb_glm_boost fold {f_idx}: GLM {roc_auc_score(y[b], zb):.5f} -> Boosted {roc_auc_score(y[b], oof_x[b]):.5f} ({best_it} trees)")
        del Xa, Xb, Xt, dtr, dva, dte, bst
        gc.collect()

    Ea_all, _, Et_all = ENC_CACHE["all"]
    Ja_all, _, Jt_all, JCNT_all = JOINT_CACHE["all"]
    Ga_all, _, Gt_all = GEN_CACHE["all"] if "all" in GEN_CACHE else (None, None, None)
    za_all, _, zt_all = GLMZ["all"]
    n_refit_x = max(5 if smoke else 10, int(round(np.mean(iters_x) * 1.25)))
    d_all = xgb.DMatrix(make_boost_matrix(all_idx, Ea_all, Ja_all, JCNT_all, Ga_all, include_ohe=False), label=y, base_margin=za_all)
    d_te_all = xgb.DMatrix(make_boost_matrix(test_idx, Et_all, Jt_all, JCNT_all, Gt_all, include_ohe=False), base_margin=zt_all)
    bst_refit = xgb.train(xgb_params, d_all, num_boost_round=n_refit_x, verbose_eval=False)
    refit_x = bst_refit.predict(d_te_all, output_margin=True)
    del d_all, d_te_all, bst_refit
    gc.collect()

    save_member_outputs(
        name="sov_xgb_glm_boost",
        oof_margin=oof_x,
        foldavg_margin=favg_x,
        refit_margin=refit_x,
        y=y,
        folds=FOLDS,
        best_iters=iters_x,
        refit_iter=n_refit_x,
        elapsed_sec=time.time() - t_xgb,
        smoke=smoke,
    )

    # =========================================================================
    # 4. LightGBM 4-Leaf GLM-Booster (+ 1.25x 700k Refit)
    # =========================================================================
    if smoke or (time.time() - T0) < 22 * 60:
        import lightgbm as lgb

        t_lgb = time.time()
        oof_l = np.zeros(ntr, dtype=np.float64)
        favg_l = np.zeros(nte, dtype=np.float64)
        iters_l = []
        lgb_params = {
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
            "verbose": -1,
            "n_jobs": 1 if smoke else NJOBS,
            "seed": 42,
        }
        for f_idx, (a, b) in enumerate(FOLDS):
            Ea, Eb, Et = ENC_CACHE[f_idx]
            Ja, Jb, Jt, JCNT_f = JOINT_CACHE[f_idx]
            Ga, Gb, Gt = GEN_CACHE[f_idx] if f_idx in GEN_CACHE else (None, None, None)
            za, zb, zt = GLMZ[f_idx]
            Xa = make_boost_matrix(a, Ea, Ja, JCNT_f, Ga, include_ohe=False)
            Xb = make_boost_matrix(b, Eb, Jb, JCNT_f, Gb, include_ohe=False)
            Xt = make_boost_matrix(test_idx, Et, Jt, JCNT_f, Gt, include_ohe=False)

            dtr = lgb.Dataset(Xa, label=y[a], init_score=za, categorical_feature=CAT_IDX)
            dva = lgb.Dataset(Xb, label=y[b], init_score=zb, reference=dtr, categorical_feature=CAT_IDX)
            bst = lgb.train(
                dict(lgb_params, seed=42 + f_idx),
                dtr,
                num_boost_round=20 if smoke else 20000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(10 if smoke else 300, verbose=False)],
            )
            best_it = int(bst.best_iteration)
            iters_l.append(best_it)
            oof_l[b] = zb + bst.predict(Xb, num_iteration=best_it, raw_score=True)
            favg_l += (zt + bst.predict(Xt, num_iteration=best_it, raw_score=True)) / len(FOLDS)
            log(f"sov_lgb_glm_boost fold {f_idx}: GLM {roc_auc_score(y[b], zb):.5f} -> Boosted {roc_auc_score(y[b], oof_l[b]):.5f} ({best_it} trees)")
            del Xa, Xb, Xt, dtr, dva, bst
            gc.collect()

        n_refit_l = max(5 if smoke else 10, int(round(np.mean(iters_l) * 1.25)))
        Xa_all = make_boost_matrix(all_idx, Ea_all, Ja_all, JCNT_all, Ga_all, include_ohe=False)
        Xt_all = make_boost_matrix(test_idx, Et_all, Jt_all, JCNT_all, Gt_all, include_ohe=False)
        d_all_l = lgb.Dataset(Xa_all, label=y, init_score=za_all, categorical_feature=CAT_IDX)
        p_refit_l = {k: v for k, v in lgb_params.items() if k != "metric"}
        bst_refit_l = lgb.train(p_refit_l, d_all_l, num_boost_round=n_refit_l)
        refit_l = zt_all + bst_refit_l.predict(Xt_all, raw_score=True)
        del Xa_all, Xt_all, d_all_l, bst_refit_l
        gc.collect()

        save_member_outputs(
            name="sov_lgb_glm_boost",
            oof_margin=oof_l,
            foldavg_margin=favg_l,
            refit_margin=refit_l,
            y=y,
            folds=FOLDS,
            best_iters=iters_l,
            refit_iter=n_refit_l,
            elapsed_sec=time.time() - t_lgb,
            smoke=smoke,
        )

    log(f"ALL SOVEREIGN INNOV MODELS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
