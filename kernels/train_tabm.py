#!/usr/bin/env python3
"""
S6E11 Cloud GPU Kernel 3: Dual-T4 Multi-Seed TabM-D (Piecewise-Linear Embeddings + BatchEnsemble Heads)
  - Fixed sklearn 1.5+/Pandas 3.0 Categorical StringDtype cast bug by integer-factorizing all categoricals
    into int32 codes (0..K-1) before wrapping in pd.CategoricalDtype + passing cat_col_names explicitly.
  - Augmented with raw-CSV dtype=str decimal-length & trailing-zero format categories ("0.8" vs "0.80").
  - Parallelized across Dual Nvidia Tesla T4 GPUs (cuda:0 & cuda:1) for fast ~12-15 min multi-seed completion.

Slug: tanluu/s6e11-gpu-tabm-v1
"""
import argparse
import gc
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder

warnings.filterwarnings("ignore")

T0 = time.time()
KERNEL_SLUG = "tanluu/s6e11-gpu-tabm-v1"
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT_DIR", ".")
os.makedirs(OUT_DIR, exist_ok=True)


def log(*args):
    print(f"[{time.time() - T0:7.1f}s]", *args, flush=True)


NTR_EXPECTED = 699960
NTE_EXPECTED = 299984
POS_EXPECTED = 11689
EXPECTED_VAL_SUMS = [49084416611, 48964201180, 49022199286, 49005944928, 48894888815]

ID_COL = "id"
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
FLOATS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
IMPORTANT_COMBOS = [
    ("merchant_category", "card_type", "txn_count_last_24h"),
    ("merchant_category", "customer_age"),
]


def ensure_pytabkit():
    try:
        import torch
        import pytabkit
        from pytabkit import TabM_D_Classifier
        return torch, TabM_D_Classifier
    except ImportError:
        log("Installing pytabkit...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pytabkit"])
        import torch
        import pytabkit
        from pytabkit import TabM_D_Classifier
        return torch, TabM_D_Classifier


def seed_everything(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def locate_input_file(filename: str) -> str:
    search_roots = ["/kaggle/input", os.environ.get("INPUT_DIR", ""), "data"]
    candidates = []
    for root in search_roots:
        if root and os.path.isdir(root):
            for dirpath, _, filenames in os.walk(root):
                if filename in filenames:
                    candidates.append(os.path.join(dirpath, filename))
    if not candidates:
        raise FileNotFoundError(f"Could not locate {filename}")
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


def build_value_as_category_frames(
    X: pd.DataFrame,
    X_test: pd.DataFrame,
    train_path: str,
    test_path: str,
    smoke_rows: int = 0,
):
    ntr, nte = len(X), len(X_test)
    df_all = pd.concat([X[NUMS + FLAGS + CATS], X_test[NUMS + FLAGS + CATS]], ignore_index=True)

    read_kw = dict(usecols=FLOATS, dtype=str, keep_default_na=False)
    if smoke_rows > 0:
        s_tr = pd.read_csv(train_path, nrows=ntr, **read_kw)
        s_te = pd.read_csv(test_path, nrows=nte, **read_kw)
    else:
        s_tr = pd.read_csv(train_path, **read_kw)
        s_te = pd.read_csv(test_path, **read_kw)
    s_all = pd.concat([s_tr, s_te], ignore_index=True)
    del s_tr, s_te

    cat_col_names = []
    num_col_names = list(NUMS)

    dec_cols = []
    for col in FLOATS:
        dname = f"_{col}_decimal"
        dec_cols.append(dname)
        num_col_names.append(dname)
        df_all[dname] = ((df_all[col] % 1).round(2)).astype("float32")

        s_col = s_all[col]
        dlen = s_col.str.split(".").str[1].fillna("").str.len().values.astype("int32")
        tzero = ((dlen > 0) & s_col.str.endswith("0").values).astype("int32")
        fmt_name = f"{col}_strfmt_cat_"
        fmt_codes = pd.factorize(pd.Series(dlen * 2 + tzero), sort=False, use_na_sentinel=False)[0].astype("int32")
        df_all[fmt_name] = pd.Series(fmt_codes, dtype="category")
        cat_col_names.append(fmt_name)
    del s_all

    df_all["_day_x_velocity"] = (df_all["day_of_week"] * df_all["velocity_score"]).astype("float32")
    num_col_names.append("_day_x_velocity")

    for col in NUMS + dec_cols:
        cname = f"{col}_cat_" if col in NUMS else f"{col[1:]}_cat_"
        vals = np.floor(df_all[col].values) if col in NUMS else df_all[col].values
        codes = pd.factorize(pd.Series(vals), sort=False, use_na_sentinel=False)[0].astype("int32")
        df_all[cname] = pd.Series(codes, dtype="category")
        cat_col_names.append(cname)

    bin_config = {"merchant_risk_score": [7], "hours_since_last_txn": [500, 1000]}
    for col, bins_list in bin_config.items():
        for n_bins in bins_list:
            eff_bins = min(n_bins, max(4, ntr // 10))
            bname = f"{col}_{n_bins}_quantile_bin_"
            kb = KBinsDiscretizer(n_bins=eff_bins, encode="ordinal", strategy="quantile", subsample=None)
            tr_bin = kb.fit_transform(df_all.iloc[:ntr][[col]]).ravel().astype("int32")
            te_bin = kb.transform(df_all.iloc[ntr:][[col]]).ravel().astype("int32")
            df_all[bname] = pd.Series(np.concatenate([tr_bin, te_bin]), dtype="category")
            cat_col_names.append(bname)

    combo_names = []
    for cols in IMPORTANT_COMBOS:
        cname = "_".join(cols) + "_"
        combo_names.append(cname)
        s = df_all[cols[0]].astype(str)
        for c in cols[1:]:
            s = s + "_" + df_all[c].astype(str)
        codes = pd.factorize(s, sort=False, use_na_sentinel=False)[0].astype("int32")
        df_all[cname] = pd.Series(codes, dtype="category")
        cat_col_names.append(cname)

    for c in CATS + FLAGS:
        s_val = df_all[c].astype(str) if c in CATS else df_all[c].astype("int8")
        codes = pd.factorize(s_val, sort=False, use_na_sentinel=False)[0].astype("int32")
        df_all[c] = pd.Series(codes, dtype="category")
        cat_col_names.append(c)

    for c in num_col_names:
        df_all[c] = df_all[c].astype("float32")

    X_out = df_all.iloc[:ntr].reset_index(drop=True)
    X_test_out = df_all.iloc[ntr:].reset_index(drop=True)
    _ = X_out.iloc[:8].astype(np.float64)
    log(
        f"Prepared TabM frames: X={X_out.shape}, X_test={X_test_out.shape} "
        f"(cat_cols={len(cat_col_names)}, num_cols={len(num_col_names)})"
    )
    return X_out, X_test_out, combo_names, cat_col_names


def make_tabm_params(TabM_D_Classifier, seed: int, tabm_k: int, d_block: int, n_epochs: int, device: str) -> dict:
    raw_params = {
        "device": device,
        "random_state": seed,
        "verbosity": 0,
        "val_metric_name": "1-auc_ovr",
        "arch_type": "tabm",
        "tabm_k": tabm_k,
        "n_epochs": n_epochs,
        "patience": n_epochs + 2,
        "batch_size": "auto",
        "lr": 0.0017,
        "weight_decay": 0.0015,
        "num_emb_type": "pwl",
        "d_embedding": 12,
        "num_emb_n_bins": 8,
        "n_blocks": 3,
        "d_block": d_block,
        "dropout": 0.02,
    }
    sig = inspect.signature(TabM_D_Classifier.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return raw_params
    return {k: v for k, v in raw_params.items() if k in sig.parameters}


def _worker_run_tabm_seed(
    device: str,
    seed: int,
    tabm_k: int,
    d_block: int,
    n_epochs: int,
    tag: str,
    x_pkl: str,
    xt_pkl: str,
    y_npy: str,
    folds: list,
    te_cols: list,
    cat_col_names: list,
    out_prefix: str,
):
    import torch
    from pytabkit import TabM_D_Classifier

    seed_everything(seed)
    X = pd.read_pickle(x_pkl)
    X_test = pd.read_pickle(xt_pkl)
    y_arr = np.load(y_npy)
    y_ser = pd.Series(y_arr)

    ntr, nte = len(X), len(X_test)
    oof_pred = np.zeros(ntr, dtype=np.float64)
    test_pred = np.zeros(nte, dtype=np.float64)
    te_names = [f"_{c}TE" for c in te_cols]

    fit_sig = inspect.signature(TabM_D_Classifier.fit)
    accepts_cat_names = "cat_col_names" in fit_sig.parameters

    for f_idx, (tr_idx, val_idx) in enumerate(folds):
        t_f = time.time()
        X_tr = X.iloc[tr_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_tr = y_ser.iloc[tr_idx]
        y_val = y_ser.iloc[val_idx]
        X_tst = X_test.copy()

        enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=seed + f_idx)
        X_tr[te_names] = enc.fit_transform(X_tr[te_cols], y_tr).astype("float32")
        X_val[te_names] = enc.transform(X_val[te_cols]).astype("float32")
        X_tst[te_names] = enc.transform(X_tst[te_cols]).astype("float32")

        params = make_tabm_params(TabM_D_Classifier, seed=seed + f_idx * 100, tabm_k=tabm_k, d_block=d_block, n_epochs=n_epochs, device=device)
        model = TabM_D_Classifier(**params)
        if accepts_cat_names:
            model.fit(X_tr, y_tr, X_val, y_val, cat_col_names=cat_col_names)
        else:
            model.fit(X_tr, y_tr, X_val, y_val)

        vp = model.predict_proba(X_val)[:, 1].astype(np.float64)
        tp = model.predict_proba(X_tst)[:, 1].astype(np.float64)
        oof_pred[val_idx] = vp
        test_pred += tp / len(folds)

        f_auc = roc_auc_score(y_val.values, vp)
        print(f"[{time.time() - T0:7.1f}s] {tag} [seed={seed}, dev={device}] fold {f_idx}: AUC {f_auc:.6f} ({time.time() - t_f:.1f}s)", flush=True)
        del X_tr, X_val, X_tst, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[{time.time() - T0:7.1f}s] {tag} [seed={seed}, dev={device}] FULL 5-Fold OOF AUC: {roc_auc_score(y_arr, oof_pred):.6f}", flush=True)
    np.save(f"{out_prefix}_oof.npy", oof_pred)
    np.save(f"{out_prefix}_test.npy", test_pred)


def aggregate_and_save(
    name: str,
    oof_seeds: list,
    test_seeds: list,
    y: np.ndarray,
    folds: list,
    seeds_run: list,
    tabm_k: int,
    n_epochs: int,
    elapsed_sec: float,
    metrics_registry: dict,
):
    ntr = len(y)
    nte = len(test_seeds[0])

    oof_final = np.zeros(ntr, dtype=np.float64)
    nat_pool_all = []
    for _, b in folds:
        nb = len(b)
        r_b = sum(rankdata(arr[b]) / nb for arr in oof_seeds) / len(oof_seeds)
        nat_b = np.sort(np.mean([arr[b] for arr in oof_seeds], axis=0))
        nat_pool_all.append(nat_b)
        oof_final[b] = np.interp(
            (rankdata(r_b) - 0.5) / nb,
            (np.arange(nb, dtype=np.float64) + 0.5) / nb,
            nat_b,
        )
    nat_ref = np.sort(np.concatenate(nat_pool_all))
    r_t = sum(rankdata(arr) / nte for arr in test_seeds) / len(test_seeds)
    test_final = np.interp(
        (rankdata(r_t) - 0.5) / nte,
        (np.arange(len(nat_ref), dtype=np.float64) + 0.5) / len(nat_ref),
        nat_ref,
    ).astype(np.float64)

    assert oof_final.shape == (NTR_EXPECTED,) and oof_final.dtype == np.float64
    assert test_final.shape == (NTE_EXPECTED,) and test_final.dtype == np.float64
    assert np.isfinite(oof_final).all() and np.isfinite(test_final).all()

    pooled_auc = float(roc_auc_score(y, oof_final))
    fold_aucs = [float(roc_auc_score(y[b], oof_final[b])) for _, b in folds]
    mean_fold_auc = float(np.mean(fold_aucs))
    ks_val = float(ks_2samp(oof_final, test_final).statistic)

    oof_path = os.path.join(OUT_DIR, f"{name}_oof.npy")
    test_path = os.path.join(OUT_DIR, f"{name}_test.npy")
    np.save(oof_path, oof_final)
    np.save(test_path, test_final)

    oof_sha = sha256_file(oof_path)
    test_sha = sha256_file(test_path)

    manifest = {
        "model_name": name,
        "tabm_k": tabm_k,
        "num_emb_type": "pwl",
        "n_epochs": n_epochs,
        "seeds_completed": seeds_run,
        "pooled_auc": round(pooled_auc, 7),
        "mean_fold_auc": round(mean_fold_auc, 7),
        "fold_aucs": [round(x, 7) for x in fold_aucs],
        "best_iterations": [n_epochs] * 5,
        "ks_oof_vs_test": round(ks_val, 6),
        "runtime_sec": round(elapsed_sec, 2),
        "oof_file": f"{name}_oof.npy",
        "test_file": f"{name}_test.npy",
        "sha256": oof_sha,
        "sha256_test": test_sha,
        "oof_shape": list(oof_final.shape),
        "test_shape": list(test_final.shape),
    }
    with open(os.path.join(OUT_DIR, f"manifest_{name}.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    metrics_registry["models"][name] = manifest
    metrics_registry["total_runtime_sec"] = round(time.time() - T0, 2)
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_registry, f, indent=2)

    log(
        f"SAVED {name} (seeds={seeds_run}) | Pooled OOF AUC: {pooled_auc:.6f} | "
        f"Mean Fold: {mean_fold_auc:.6f} | KS: {ks_val:.4f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only-rows", type=int, default=0, help="Local preprocessing + check_X_y verification only")
    args = ap.parse_args()

    if args.prep_only_rows > 0:
        from sklearn.utils.validation import check_X_y
        train_path = locate_input_file("train.csv")
        test_path = locate_input_file("test.csv")
        tr = pd.read_csv(train_path, nrows=args.prep_only_rows)
        te = pd.read_csv(test_path, nrows=max(100, args.prep_only_rows // 2))
        y = tr[TARGET].astype(np.int32).values
        X, X_test, combo_names, cat_col_names = build_value_as_category_frames(
            tr.drop(columns=[ID_COL, TARGET]),
            te.drop(columns=[ID_COL]),
            train_path,
            test_path,
            smoke_rows=args.prep_only_rows,
        )
        te_cols = combo_names + ["hours_since_last_txn"]
        enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=42)
        te_names = [f"_{c}TE" for c in te_cols]
        X[te_names] = enc.fit_transform(X[te_cols], y).astype("float32")
        X_test[te_names] = enc.transform(X_test[te_cols]).astype("float32")
        check_X_y(X, y, ensure_all_finite="allow-nan", multi_output=True, dtype=None)
        _ = X.astype(np.float64)
        _ = X_test.astype(np.float64)
        log("LOCAL TABM PREP-ONLY + CHECK_X_Y + FLOAT64 CAST VERIFICATION 100% PASSED!")
        return

    torch, _ = ensure_pytabkit()
    gpu_count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    log(f"Starting {KERNEL_SLUG} | CUDA={torch.cuda.is_available()} (GPUs={gpu_count})")

    metrics_registry = {
        "kernel_slug": KERNEL_SLUG,
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_count": gpu_count,
        "models": {},
    }

    train_path = locate_input_file("train.csv")
    test_path = locate_input_file("test.csv")

    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)
    y = tr[TARGET].astype(np.int32).values

    assert len(tr) == NTR_EXPECTED, f"Expected {NTR_EXPECTED} train rows, got {len(tr)}"
    assert len(te) == NTE_EXPECTED, f"Expected {NTE_EXPECTED} test rows, got {len(te)}"
    assert int(y.sum()) == POS_EXPECTED, f"Expected {POS_EXPECTED} positives, got {int(y.sum())}"

    FOLDS = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(tr)), y))
    val_sums = [int(b.sum()) for _, b in FOLDS]
    assert val_sums == EXPECTED_VAL_SUMS, f"Fold index checksum mismatch: {val_sums}"
    log("Verified canonical 5-fold splits & dataset constants")

    X_raw = tr.drop(columns=[ID_COL, TARGET])
    X_test_raw = te.drop(columns=[ID_COL])
    del tr, te
    gc.collect()

    X, X_test, combo_names, cat_col_names = build_value_as_category_frames(X_raw, X_test_raw, train_path, test_path)
    del X_raw, X_test_raw
    gc.collect()
    te_cols = combo_names + ["hours_since_last_txn"]

    tmp_dir = "/tmp/s6e11_tabm_cache"
    os.makedirs(tmp_dir, exist_ok=True)
    x_pkl = os.path.join(tmp_dir, "X.pkl")
    xt_pkl = os.path.join(tmp_dir, "X_test.pkl")
    y_npy = os.path.join(tmp_dir, "y.npy")
    X.to_pickle(x_pkl)
    X_test.to_pickle(xt_pkl)
    np.save(y_npy, y)
    del X, X_test
    gc.collect()

    ctx = mp.get_context("spawn")
    oof_list, test_list, seeds_done = [], [], []
    tabm_time = 0.0

    def run_wave(wave_specs):
        procs = []
        t_w = time.time()
        for dev, sd, k_heads, d_blk, n_ep, tag in wave_specs:
            pref = os.path.join(tmp_dir, f"{tag}_s{sd}")
            p = ctx.Process(
                target=_worker_run_tabm_seed,
                args=(dev, sd, k_heads, d_blk, n_ep, tag, x_pkl, xt_pkl, y_npy, FOLDS, te_cols, cat_col_names, pref),
            )
            p.start()
            procs.append((p, sd, pref))
        results = []
        for p, sd, pref in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"TabM worker seed={sd} exited with code {p.exitcode}")
            o_arr = np.load(f"{pref}_oof.npy")
            t_arr = np.load(f"{pref}_test.npy")
            os.remove(f"{pref}_oof.npy")
            os.remove(f"{pref}_test.npy")
            results.append((sd, o_arr, t_arr))
        return results, time.time() - t_w

    if gpu_count >= 2:
        # Wave 1 (~12 min wall-clock on Dual T4): Seed 42 (tabm_k=12) on cuda:0 + Seed 43 (tabm_k=12) on cuda:1
        res_w1, dt_w1 = run_wave([
            ("cuda:0", 42, 12, 512, 2, "tabm_pwl"),
            ("cuda:1", 43, 12, 512, 2, "tabm_pwl"),
        ])
        tabm_time += dt_w1
        for sd, o_arr, t_arr in res_w1:
            oof_list.append(o_arr)
            test_list.append(t_arr)
            seeds_done.append(sd)
        aggregate_and_save("tabm", oof_list, test_list, y, FOLDS, seeds_done, 12, 2, tabm_time, metrics_registry)

        # Optional Wave 2 if fast enough (< 18 min total)
        if (time.time() - T0) + dt_w1 * 1.05 < 18 * 60:
            res_w2, dt_w2 = run_wave([
                ("cuda:0", 44, 16, 384, 2, "tabm_pwl"),
                ("cuda:1", 45, 16, 384, 2, "tabm_pwl"),
            ])
            tabm_time += dt_w2
            for sd, o_arr, t_arr in res_w2:
                oof_list.append(o_arr)
                test_list.append(t_arr)
                seeds_done.append(sd)
            aggregate_and_save("tabm", oof_list, test_list, y, FOLDS, seeds_done, 16, 2, tabm_time, metrics_registry)
    else:
        dev = "cuda:0" if gpu_count == 1 else "cpu"
        res_s1, dt_s1 = run_wave([(dev, 42, 12, 512, 2, "tabm_pwl")])
        tabm_time += dt_s1
        oof_list.append(res_s1[0][1])
        test_list.append(res_s1[0][2])
        seeds_done.append(42)
        aggregate_and_save("tabm", oof_list, test_list, y, FOLDS, seeds_done, 12, 2, tabm_time, metrics_registry)

    log(f"ALL TABM RUNS COMPLETED CLEANLY! Total runtime: {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
