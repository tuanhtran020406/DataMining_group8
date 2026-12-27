#!/usr/bin/env python3
"""
S6E11 Cloud GPU Kernel 1: Generator-Aware GLM + CatBoost GPU Residual Boosters + Multi-Seed Bagged GBDT Suite
Slug: tanluu/s6e11-gpu-catboost-glm-v1
"""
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
KERNEL_SLUG = "tanluu/s6e11-gpu-catboost-glm-v1"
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
    ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
    ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
    ("j_age_cardage", ("customer_age", "card_age_months")),
    ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
    ("j_txn_age", ("txn_count_last_24h", "customer_age")),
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
            raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")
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
):
    """
    Saves <name>_oof.npy (float64) and <name>_test.npy (float64) with exact
    0.5 * rank(foldavg) + 0.5 * rank(refit) test ordering mapped onto the
    natural calibrated test probability marginal so KS(oof, test) < 0.01.
    """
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
            time.sleep(2)
    return None


def build_keys_and_tokens(full: pd.DataFrame, train_path: str, test_path: str, y: np.ndarray, ntr: int):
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
    STR = pd.concat(
        [
            pd.read_csv(train_path, usecols=FLOATS, dtype=str, keep_default_na=False),
            pd.read_csv(test_path, usecols=FLOATS, dtype=str, keep_default_na=False),
        ],
        ignore_index=True,
    )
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

    # Likelihood-ratio scan for 2-way joint keys
    lgt1 = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def joint_col(df, col_spec):
        if col_spec.startswith("q:"):
            return pd.qcut(df[col_spec[2:]], 10, labels=False, duplicates="drop")
        return df[col_spec]

    def joint_code(df, cols):
        acc = np.zeros(len(df), dtype=np.int64)
        for col_spec in cols:
            u = pd.factorize(joint_col(df, col_spec), use_na_sentinel=False)[0].astype(np.int64)
            acc = acc * (int(u.max()) + 1) + u
        return pd.factorize(acc, use_na_sentinel=False)[0].astype(np.int32)

    kept_jcodes = []
    kept_jnames = []
    for name, cols in JOINT_CANDIDATES:
        jc = joint_code(full, cols)
        k_tr = jc[:ntr]
        add = np.full(ntr, -(len(cols) - 1) * lgt1(y.mean()), dtype=np.float64)
        dof = 0
        for col_spec in cols:
            u = pd.factorize(joint_col(full, col_spec), use_na_sentinel=False)[0][:ntr]
            add += lgt1(np.bincount(u, weights=y) / np.bincount(u))[u]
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
        if G_stat > 1.2 * df_stat:
            kept_jnames.append(name)
            kept_jcodes.append(jc)

    KMAT = np.column_stack([KMAT_base] + kept_jcodes) if kept_jcodes else KMAT_base
    NCAT = np.append(NCAT_base, [int(jc.max()) + 1 for jc in kept_jcodes]).astype(np.int32)
    knames += kept_jnames
    log(f"Built KMAT {KMAT.shape} ({n_base} base keys + {len(kept_jnames)} joint keys: {kept_jnames})")

    # Build POOL1/POOL2/MARKOV groups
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
    return KMAT, NCAT, n_base, GROUPS, MARKOV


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
    """4-seed inner cross-fitted target encoding (reduces inner-split variance)."""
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


def logit_safe(p: np.ndarray) -> np.ndarray:
    c = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def main():
    log(f"Starting {KERNEL_SLUG} | CPUs={NJOBS}")
    train_path = locate_input_file("train.csv", required=True)
    test_path = locate_input_file("test.csv", required=True)

    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)
    for df in (tr, te):
        df[FLAGS] = df[FLAGS].astype("int8")

    y = tr[TARGET].astype(np.int32).values
    ntr, nte = len(tr), len(te)
    assert ntr == NTR_EXPECTED, f"Expected {NTR_EXPECTED} train rows, got {ntr}"
    assert nte == NTE_EXPECTED, f"Expected {NTE_EXPECTED} test rows, got {nte}"
    assert int(y.sum()) == POS_EXPECTED, f"Expected {POS_EXPECTED} positives, got {int(y.sum())}"

    FOLDS = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(ntr), y))
    val_sums = [int(b.sum()) for _, b in FOLDS]
    assert val_sums == EXPECTED_VAL_SUMS, f"Fold index checksum mismatch: {val_sums}"
    log(f"Verified canonical 5-fold splits & dataset constants (NTR={ntr}, NTE={nte}, pos={int(y.sum())})")

    full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
    del tr, te
    gc.collect()

    # Build key encodings and raw tabular views
    KMAT, NCAT, n_base, GROUPS, MARKOV = build_keys_and_tokens(full, train_path, test_path, y, ntr)
    KCNT = np.column_stack([np.bincount(KMAT[:, j])[KMAT[:, j]] for j in range(KMAT.shape[1])]).astype(np.float32)

    RAW = full[NUMS + FLAGS].copy()
    for c in CATS:
        RAW[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
    for c in FLOATS:
        RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
    CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
    RAWV = RAW.values.astype(np.float32)

    flag_pattern = np.zeros((len(full), 1), dtype=np.float32)
    for m_idx, fc in enumerate(FLAGS):
        flag_pattern[:, 0] += full[fc].values.astype(np.float32) * (2**m_idx)

    ONEHOT = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
    BASE = np.hstack([full[FLAGS].values.astype(np.float32), ONEHOT])
    LOGC = np.log1p(KCNT)
    LOGC_norm = (LOGC - LOGC.mean(0)) / (LOGC.std(0) + 1e-6)
    BASEC = np.hstack([BASE, LOGC_norm.astype(np.float32)])
    del RAW, full, LOGC, LOGC_norm
    gc.collect()

    ALL_SPLIT = (np.arange(ntr, dtype=np.int64), np.empty(0, dtype=np.int64))
    SPLITS = list(enumerate(FOLDS)) + [("all", ALL_SPLIT)]

    log("Computing 4-seed encoder-bagged TE & Cross-Field Token Pooling across 5 folds + 700k refit...")
    t_enc = time.time()
    ENC_CACHE = {}
    GEN_CACHE = {}
    for f_key, (a, b) in SPLITS:
        ENC_CACHE[f_key] = te_fold_bagged(a, b, KMAT, NCAT, y, ntr, smooth=20.0, inner=5, seeds=(0, 1, 2, 3))
        if GROUPS is not None:
            GEN_CACHE[f_key] = gen_fold_bagged(a, b, y, GROUPS, MARKOV, ntr, nte, inner=5, seeds=(0, 1, 2, 3))
    log(f"Finished all 4-seed bagged encodings in {time.time() - t_enc:.1f}s")
    del KMAT, GROUPS, MARKOV
    gc.collect()

    # =========================================================================
    # 1. Fit Generator-Aware GLMs: glm_gen & glm_cnt (newton-cholesky, C=0.3)
    # =========================================================================
    t_glm = time.time()
    GLM_SPECS = {"glm_gen": BASE, "glm_cnt": BASEC}
    GLMZ = {name: {} for name in GLM_SPECS}
    glm_oof = {name: np.zeros(ntr, dtype=np.float64) for name in GLM_SPECS}
    glm_favg = {name: np.zeros(nte, dtype=np.float64) for name in GLM_SPECS}
    glm_refit = {}

    for f_key, (a, b) in SPLITS:
        Ea, Eb, Et = ENC_CACHE[f_key]
        if f_key in GEN_CACHE:
            Ga, Gb, Gt = GEN_CACHE[f_key]
            Ea_m = np.hstack([Ea, Ga])
            Eb_m = np.hstack([Eb, Gb]) if len(b) > 0 else None
            Et_m = np.hstack([Et, Gt])
        else:
            Ea_m, Eb_m, Et_m = Ea, (Eb if len(b) > 0 else None), Et

        sc = StandardScaler().fit(logit_safe(Ea_m))
        Za = sc.transform(logit_safe(Ea_m))
        Zt = sc.transform(logit_safe(Et_m))
        Zb = sc.transform(logit_safe(Eb_m)) if len(b) > 0 else None

        for name, B_mat in GLM_SPECS.items():
            Xa_g = np.hstack([Za, B_mat[a]])
            Xt_g = np.hstack([Zt, B_mat[ntr:]])
            clf = LogisticRegression(C=0.3, max_iter=200, tol=1e-7, solver="newton-cholesky")
            clf.fit(Xa_g, y[a])
            za = clf.decision_function(Xa_g).astype(np.float64)
            zt = clf.decision_function(Xt_g).astype(np.float64)
            if f_key == "all":
                glm_refit[name] = zt
                GLMZ[name]["all"] = (za, None, zt)
            else:
                zb = clf.decision_function(np.hstack([Zb, B_mat[b]])).astype(np.float64)
                glm_oof[name][b] = zb
                glm_favg[name] += zt / len(FOLDS)
                GLMZ[name][f_key] = (za, zb, zt)

    glm_elapsed = time.time() - t_glm
    for name in ("glm_gen", "glm_cnt"):
        save_member_outputs(
            name=name,
            oof_margin=glm_oof[name],
            foldavg_margin=glm_favg[name],
            refit_margin=glm_refit[name],
            y=y,
            folds=FOLDS,
            best_iters=[200] * 5,
            refit_iter=200,
            elapsed_sec=glm_elapsed / 2.0,
        )
    del BASE, BASEC
    gc.collect()

    test_idx = np.arange(ntr, ntr + nte, dtype=np.int64)
    all_idx = np.arange(ntr, dtype=np.int64)

    def make_cb_matrix(idx: np.ndarray, E_part: np.ndarray, G_part: np.ndarray = None) -> np.ndarray:
        blocks = [RAWV[idx], flag_pattern[idx], ONEHOT[idx], E_part, KCNT[idx]]
        if G_part is not None:
            blocks.insert(4, G_part)
        return np.ascontiguousarray(np.hstack(blocks), dtype=np.float32)

    def make_tree_matrix(idx: np.ndarray, E_part: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.hstack([RAWV[idx], E_part, KCNT[idx], flag_pattern[idx]]), dtype=np.float32)

    # =========================================================================
    # 2. CatBoost GPU GLM-Offset Residual Boosters (depth=4 & depth=5 + 1.25x Refit)
    # =========================================================================
    from catboost import CatBoostClassifier, CatBoostError, Pool

    def run_catboost_glm_member(name: str, depth: int, l2_reg: float, base_glm: str):
        t_m = time.time()
        oof_m = np.zeros(ntr, dtype=np.float64)
        favg_m = np.zeros(nte, dtype=np.float64)
        iters = []

        for f_idx, (a, b) in enumerate(FOLDS):
            Ea, Eb, Et = ENC_CACHE[f_idx]
            Ga, Gb, Gt = GEN_CACHE[f_idx] if f_idx in GEN_CACHE else (None, None, None)
            za, zb, zt = GLMZ[base_glm][f_idx]

            Xa = make_cb_matrix(a, Ea, Ga)
            Xb = make_cb_matrix(b, Eb, Gb)
            Xt = make_cb_matrix(test_idx, Et, Gt)

            p_tr = Pool(data=Xa, label=y[a].astype(np.float32), baseline=za)
            p_va = Pool(data=Xb, label=y[b].astype(np.float32), baseline=zb)
            p_te = Pool(data=Xt, baseline=zt)

            cb_params = dict(
                iterations=20000,
                learning_rate=0.03,
                depth=depth,
                l2_leaf_reg=l2_reg,
                loss_function="Logloss",
                eval_metric="AUC",
                early_stopping_rounds=250,
                random_seed=42 + f_idx,
                task_type="GPU",
                devices="0",
                verbose=False,
            )
            try:
                cb = CatBoostClassifier(**cb_params)
                cb.fit(p_tr, eval_set=p_va, use_best_model=True)
            except CatBoostError as err:
                log(f"CatBoost GPU AUC eval fallback to Logloss ({err})")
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
        Ga_all, _, Gt_all = GEN_CACHE["all"] if "all" in GEN_CACHE else (None, None, None)
        za_all, _, zt_all = GLMZ[base_glm]["all"]
        n_refit = max(10, int(round(np.mean(iters) * 1.25)))

        Xa_all = make_cb_matrix(all_idx, Ea_all, Ga_all)
        Xt_all = make_cb_matrix(test_idx, Et_all, Gt_all)
        p_all = Pool(data=Xa_all, label=y.astype(np.float32), baseline=za_all)
        p_te_all = Pool(data=Xt_all, baseline=zt_all)

        cb_refit = CatBoostClassifier(
            iterations=n_refit,
            learning_rate=0.03,
            depth=depth,
            l2_leaf_reg=l2_reg,
            loss_function="Logloss",
            random_seed=42,
            task_type="GPU",
            devices="0",
            verbose=False,
        )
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
        )

    run_catboost_glm_member("catboost_glm_d4", depth=4, l2_reg=5.0, base_glm="glm_gen")
    run_catboost_glm_member("catboost_glm_d5", depth=5, l2_reg=8.0, base_glm="glm_cnt")

    # =========================================================================
    # 3. XGBoost Depth-2 GPU Residual Booster (4-Seed Bagged Encodings + 1.25x Refit)
    # =========================================================================
    import xgboost as xgb

    def run_xgb_glm_member(name: str, base_glm: str):
        t_m = time.time()
        oof_m = np.zeros(ntr, dtype=np.float64)
        favg_m = np.zeros(nte, dtype=np.float64)
        iters = []

        xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "learning_rate": 0.02,
            "max_depth": 2,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "min_child_weight": 5,
            "reg_lambda": 1.0,
            "max_bin": 256,
            "tree_method": "hist",
            "device": "cuda",
            "seed": 42,
        }

        for f_idx, (a, b) in enumerate(FOLDS):
            Ea, Eb, Et = ENC_CACHE[f_idx]
            za, zb, zt = GLMZ[base_glm][f_idx]
            Xa = make_tree_matrix(a, Ea)
            Xb = make_tree_matrix(b, Eb)
            Xt = make_tree_matrix(test_idx, Et)

            dtr = xgb.DMatrix(Xa, label=y[a], base_margin=za)
            dva = xgb.DMatrix(Xb, label=y[b], base_margin=zb)
            dte = xgb.DMatrix(Xt, base_margin=zt)

            p_fold = dict(xgb_params, seed=42 + f_idx)
            try:
                bst = xgb.train(
                    p_fold, dtr, num_boost_round=20000, evals=[(dva, "val")],
                    early_stopping_rounds=300, verbose_eval=False
                )
            except Exception:
                p_fold.pop("device", None)
                p_fold["nthread"] = NJOBS
                bst = xgb.train(
                    p_fold, dtr, num_boost_round=20000, evals=[(dva, "val")],
                    early_stopping_rounds=300, verbose_eval=False
                )

            best_it = int(bst.best_iteration) + 1
            iters.append(best_it)
            oof_m[b] = bst.predict(dva, iteration_range=(0, best_it), output_margin=True)
            favg_m += bst.predict(dte, iteration_range=(0, best_it), output_margin=True) / len(FOLDS)
            log(
                f"{name} fold {f_idx}: GLM {roc_auc_score(y[b], zb):.5f} -> "
                f"Boosted {roc_auc_score(y[b], oof_m[b]):.5f} ({best_it} trees)"
            )
            del Xa, Xb, Xt, dtr, dva, dte, bst
            gc.collect()

        Ea_all, _, Et_all = ENC_CACHE["all"]
        za_all, _, zt_all = GLMZ[base_glm]["all"]
        n_refit = max(10, int(round(np.mean(iters) * 1.25)))
        d_all = xgb.DMatrix(make_tree_matrix(all_idx, Ea_all), label=y, base_margin=za_all)
        d_te_all = xgb.DMatrix(make_tree_matrix(test_idx, Et_all), base_margin=zt_all)
        try:
            bst_refit = xgb.train(xgb_params, d_all, num_boost_round=n_refit, verbose_eval=False)
        except Exception:
            p_cpu = dict(xgb_params)
            p_cpu.pop("device", None)
            p_cpu["nthread"] = NJOBS
            bst_refit = xgb.train(p_cpu, d_all, num_boost_round=n_refit, verbose_eval=False)
        refit_m = bst_refit.predict(d_te_all, output_margin=True)
        del d_all, d_te_all, bst_refit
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
        )

    run_xgb_glm_member("xgb_glm_boost", base_glm="glm_gen")

    # =========================================================================
    # 4. LightGBM 4-Leaf Residual Boosters (from glm_gen & glm_cnt + 1.25x Refit)
    # =========================================================================
    import lightgbm as lgb

    def run_lgb_glm_member(name: str, base_glm: str):
        t_m = time.time()
        oof_m = np.zeros(ntr, dtype=np.float64)
        favg_m = np.zeros(nte, dtype=np.float64)
        iters = []

        lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.02,
            "num_leaves": 4,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "reg_lambda": 1.0,
            "max_bin": 255,
            "verbose": -1,
            "n_jobs": NJOBS,
            "seed": 42,
        }

        for f_idx, (a, b) in enumerate(FOLDS):
            Ea, Eb, Et = ENC_CACHE[f_idx]
            za, zb, zt = GLMZ[base_glm][f_idx]
            Xa = make_tree_matrix(a, Ea)
            Xb = make_tree_matrix(b, Eb)
            Xt = make_tree_matrix(test_idx, Et)

            dtr = lgb.Dataset(Xa, label=y[a], init_score=za, categorical_feature=CAT_IDX)
            dva = lgb.Dataset(Xb, label=y[b], init_score=zb, reference=dtr, categorical_feature=CAT_IDX)
            p_fold = dict(lgb_params, seed=42 + f_idx)
            bst = lgb.train(
                p_fold,
                dtr,
                num_boost_round=20000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(300, verbose=False)],
            )
            best_it = int(bst.best_iteration)
            iters.append(best_it)
            oof_m[b] = zb + bst.predict(Xb, num_iteration=best_it, raw_score=True)
            favg_m += (zt + bst.predict(Xt, num_iteration=best_it, raw_score=True)) / len(FOLDS)
            log(
                f"{name} fold {f_idx}: GLM {roc_auc_score(y[b], zb):.5f} -> "
                f"Boosted {roc_auc_score(y[b], oof_m[b]):.5f} ({best_it} trees)"
            )
            del Xa, Xb, Xt, dtr, dva, bst
            gc.collect()

        Ea_all, _, Et_all = ENC_CACHE["all"]
        za_all, _, zt_all = GLMZ[base_glm]["all"]
        n_refit = max(10, int(round(np.mean(iters) * 1.25)))
        Xa_all = make_tree_matrix(all_idx, Ea_all)
        Xt_all = make_tree_matrix(test_idx, Et_all)
        d_all = lgb.Dataset(Xa_all, label=y, init_score=za_all, categorical_feature=CAT_IDX)
        p_refit = {k: v for k, v in lgb_params.items() if k != "metric"}
        bst_refit = lgb.train(p_refit, d_all, num_boost_round=n_refit)
        refit_m = zt_all + bst_refit.predict(Xt_all, raw_score=True)
        del Xa_all, Xt_all, d_all, bst_refit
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
        )

    if (time.time() - T0) < 42 * 60:
        run_lgb_glm_member("lgb_glm_boost", base_glm="glm_gen")
    if (time.time() - T0) < 44 * 60:
        run_lgb_glm_member("lgb_glm_boost_c", base_glm="glm_cnt")

    log(f"ALL MODELS COMPLETED CLEANLY! Total time: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
