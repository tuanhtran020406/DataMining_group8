"""
Cloud Dual-T4 GPU High-Yield Orthogonal Duo (~85-95 min total):
Slug: tuantran7881/s6e11-gpu-lm5ep-tabicl-te-v1
Dataset Input: tuantran7881/s6e11-data-bundle (non-competing compute node)

Duo Architecture:
1. `sov_tabiclv2_digte_bag4` (~28 min on Dual T4):
   - Strictly inner-fold cross-fitted Digit + Value + GPT-2 BPE Target Encodings (`smooth=20`)
     + `log1p(KCNT)` rarity counts + cross-fitted linear GLM log-odds anchor + 24 raw features
     (61 ultra-dense leak-free columns, < 5 GB host RAM).
   - Fed into All-Positives (`9,351` fold frauds + `90,649` negatives = `100k` context) `TabICLv2`
     across 4 independent negative-subsample seeds (`2` seeds on `cuda:0`, `2` seeds on `cuda:1`
     for every canonical outer fold) with exact Bayes prior-shift log-odds calibration.
   - Immediately saves `sov_tabiclv2_digte_{oof,test}.npy` to `/kaggle/working`.

2. `sov_compact_gpt2_6ep_s777` (~60 min on Dual T4):
   - Immediately after `TabICLv2-DigTE` persists to disk, trains a 6-Epoch (`3x` deeper than Wave 5!)
     `K_OOF=16, K_TEST=10` Compact `GPT-2 Base (124M)` Target-First LM (`seed=777777`) with
     60-epoch DDP Stage-1 original-20k pretraining + symmetric 2.5-fold Dual-T4 Stage-2
     (`cuda:0` -> `[0,1]`, `cuda:1` -> `[3,4]`, then 2-GPU DDP co-train & co-score Fold `2`).
   - Saves `sov_compact_gpt2_6ep_{poe,lse,hyb}_{oof,test}.npy` + `metrics.json`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

TARGET = "is_fraud"
CANONICAL_SPLIT_SEED = 42
TABICL_BASE_SEED = 20260777
GPT2_6EP_SEED = 777777
N_OUTER_FOLDS = 5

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
INT_NUMS = [c for c in NUMS if c not in FLOATS]
FEATS = NUMS + FLAGS + CATS


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)


def save_torch_atomic(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def prob_to_logit(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray | float:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def logit_to_prob(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def parse_binary_target(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip()
    return s.isin(["1", "1.0", "True", "true"]).to_numpy(dtype=np.int8)


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int = 200) -> float:
    if step < warmup_steps:
        return lr_max * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return lr_min
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def discover_data_paths(smoke: bool = False) -> tuple[Path, Path, Path | None, Path | None]:
    train_csv: Path | None = None
    test_csv: Path | None = None
    orig_csv: Path | None = None
    folds_pq: Path | None = None

    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for root, _, files in os.walk(kaggle_in):
            for fn in files:
                full = Path(root) / fn
                low = fn.lower()
                if low == "train.csv" and ("s6e11" in root.lower() or train_csv is None):
                    train_csv = full
                elif low == "test.csv" and ("s6e11" in root.lower() or test_csv is None):
                    test_csv = full
                elif "credit_card_fraud" in low and low.endswith(".csv"):
                    orig_csv = full
                elif low == "folds.parquet":
                    folds_pq = full

    local_data = Path("data")
    if train_csv is None and (local_data / "train.csv").is_file():
        train_csv = local_data / "train.csv"
    if test_csv is None and (local_data / "test.csv").is_file():
        test_csv = local_data / "test.csv"
    if folds_pq is None and (local_data / "folds.parquet").is_file():
        folds_pq = local_data / "folds.parquet"
    if orig_csv is None:
        for cand in [
            local_data / "credit_card_fraud_2026.csv",
            local_data / "original" / "credit_card_fraud_2026.csv",
        ]:
            if cand.is_file():
                orig_csv = cand
                break

    if train_csv is None or test_csv is None:
        raise FileNotFoundError("Could not find train.csv and test.csv!")
    if orig_csv is None and not smoke:
        raise FileNotFoundError("Could not find credit_card_fraud_2026.csv!")
    return train_csv, test_csv, orig_csv, folds_pq


# ==============================================================================
# PART 1: TabICLv2 + Inner-Fold Digit + Value + BPE TE + log1p(KCNT) (4-Bag)
# ==============================================================================


def ensure_tabicl_installed(allow_mock: bool = False):
    try:
        from tabicl import TabICLClassifier  # type: ignore

        return TabICLClassifier, False
    except ImportError:
        if allow_mock:
            class MockTabICLClassifier:
                def __init__(self, n_estimators=1, batch_size=1, kv_cache=True, device=None, random_state=42, **kwargs):
                    self.classes_ = np.array([0, 1])
                    self._lr = LogisticRegression(max_iter=200, random_state=random_state)
                    self._cols: list[str] = []

                def fit(self, X: pd.DataFrame, y: np.ndarray):
                    self._cols = list(X.select_dtypes(include=[np.number]).columns)
                    mat = X[self._cols].fillna(0.0).to_numpy(dtype=np.float64)
                    self._lr.fit(mat, np.asarray(y, dtype=np.int64))
                    self.classes_ = self._lr.classes_
                    return self

                def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
                    mat = X[self._cols].fillna(0.0).to_numpy(dtype=np.float64)
                    return self._lr.predict_proba(mat)

            return MockTabICLClassifier, True

        log("Installing open-source tabicl package...")
        uv_bin = shutil.which("uv")
        ok = False
        if uv_bin:
            res = subprocess.run([uv_bin, "pip", "install", "tabicl", "--system", "-q"], check=False)
            ok = res.returncode == 0
        if not ok:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabicl"], check=True)
        from tabicl import TabICLClassifier  # type: ignore

        return TabICLClassifier, False


def prewarm_tabicl_checkpoint(cls, is_mock: bool, ckpt_version: str) -> None:
    if is_mock:
        return
    X_tiny = pd.DataFrame({"a": np.linspace(0.0, 1.0, 40, dtype=np.float32), "b": np.arange(40, dtype=np.float32)})
    y_tiny = np.array([0, 1] * 20, dtype=np.int8)
    sig = inspect.signature(cls.__init__)
    kw: dict[str, Any] = {"n_estimators": 1, "device": "cpu"}
    if "checkpoint_version" in sig.parameters:
        kw["checkpoint_version"] = ckpt_version
    m = cls(**kw)
    m.fit(X_tiny, y_tiny)
    _ = m.predict_proba(X_tiny[:8])
    del m
    gc.collect()
    log(f"Pre-warmed TabICLv2 checkpoint `{ckpt_version}` cleanly.")


def _te_centered_lo(codes: np.ndarray, y_vec: np.ndarray, ncat: int, prior: float, smooth: float = 20.0) -> np.ndarray:
    pos = np.bincount(codes, weights=y_vec, minlength=ncat)
    cnt = np.bincount(codes, minlength=ncat)
    rate = (pos + smooth * prior) / (cnt + smooth)
    prior_lo = float(prob_to_logit(prior))
    return (prob_to_logit(rate) - prior_lo).astype(np.float32)


def build_per_fold_digte_payloads(
    train_csv: Path,
    test_csv: Path,
    folds_pq: Path | None,
    work_dir: Path,
    smoke: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Constructs strictly inner-fold cross-fitted Value + Digit + GPT-2 BPE TE (smooth=20)
    + log1p(KCNT) + cross-fitted linear GLM log-odds anchor + 24 raw features, saving
    one compact per-fold `.pkl` at a time so parent host RAM stays ultra-lean.
    """
    from transformers import GPT2TokenizerFast

    nrows_tr = 360 if smoke else None
    nrows_te = 140 if smoke else None

    tr_df = pd.read_csv(train_csv, nrows=nrows_tr)
    te_df = pd.read_csv(test_csv, nrows=nrows_te)
    y = tr_df[TARGET].astype(np.int8).to_numpy()
    test_ids = te_df["id"].astype(np.int64).to_numpy()
    ntr, nte = len(tr_df), len(te_df)

    if not smoke:
        assert ntr == 699_960 and nte == 299_984 and int(y.sum()) == 11_689

    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y))
    if not smoke and folds_pq is not None and folds_pq.is_file():
        fdf = pd.read_parquet(folds_pq)
        fcol = "fold_5" if "fold_5" in fdf.columns else ("fold" if "fold" in fdf.columns else fdf.columns[1])
        skf_arr = np.empty(ntr, dtype=np.int64)
        for fk, (_, v_idx) in enumerate(folds):
            skf_arr[v_idx] = fk
        assert np.array_equal(skf_arr, fdf[fcol].to_numpy(dtype=np.int64)), f"Canonical fold split mismatch on {fcol}!"
        log(f"Verified 100% exact fold alignment against folds.parquet[{fcol}]!")

    # Clean & downcast 24 raw columns
    raw_full = pd.concat([tr_df[FEATS], te_df[FEATS]], ignore_index=True)
    del tr_df, te_df
    gc.collect()

    clean_cols: dict[str, Any] = {}
    for c in NUMS:
        clean_cols[c] = raw_full[c].astype(np.float32)
    for c in FLAGS:
        s_f = raw_full[c]
        if pd.api.types.is_bool_dtype(s_f) or pd.api.types.is_numeric_dtype(s_f):
            clean_cols[c] = s_f.astype(np.int8)
        else:
            clean_cols[c] = s_f.astype(str).isin(["True", "true", "1", "1.0"]).astype(np.int8)
    for c in CATS:
        vals = sorted(raw_full[c].astype(str).unique())
        clean_cols[c] = pd.Categorical(raw_full[c].astype(str), categories=vals)
    base_df = pd.DataFrame(clean_cols)
    del clean_cols

    # Read exact float strings for GPT-2 BPE token keys + unsupervised KCNT
    tr_str = pd.read_csv(train_csv, usecols=FEATS, dtype=str, keep_default_na=False, nrows=nrows_tr)
    te_str = pd.read_csv(test_csv, usecols=FEATS, dtype=str, keep_default_na=False, nrows=nrows_te)
    str_full = pd.concat([tr_str, te_str], ignore_index=True)
    del tr_str, te_str
    gc.collect()

    try:
        tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    except Exception:
        tok = GPT2TokenizerFast.from_pretrained("gpt2")

    # Build integer factorized codes for Value (24), Digit (42), and BPE (24) = 90 keys + log1p(KCNT)
    key_specs: list[tuple[str, str, np.ndarray, int]] = []  # (key_name, group_tag, int32_codes, ncat)
    kcnt_per_col: dict[str, np.ndarray] = {}
    all_kcnt_list: list[np.ndarray] = []

    for c in FEATS:
        codes_v, _ = pd.factorize(str_full[c], sort=False)
        codes_v32 = codes_v.astype(np.int32)
        nc_v = int(codes_v32.max()) + 1
        cnt_v = np.bincount(codes_v32, minlength=nc_v)[codes_v32].astype(np.float32)
        lk = np.log1p(cnt_v)
        all_kcnt_list.append(lk)
        if c in FLOATS:
            kcnt_per_col[f"kcnt_{c}"] = lk
            key_specs.append((f"val_{c}", f"val_{c}", codes_v32, nc_v))
        elif c in INT_NUMS:
            key_specs.append((f"val_{c}", "int_nums", codes_v32, nc_v))
        elif c in CATS:
            key_specs.append((f"val_{c}", "cats", codes_v32, nc_v))
        else:
            key_specs.append((f"val_{c}", "flags", codes_v32, nc_v))

    for c in FLOATS:
        x = raw_full[c].to_numpy(dtype=np.float64)
        cents_abs = np.rint(np.abs(x) * 100.0).astype(np.int64)
        cents_mod = cents_abs % 100
        d1 = (cents_abs // 10) % 10
        d2 = cents_abs % 10
        u1 = (cents_abs // 100) % 10
        ip = np.floor(x).astype(np.int64)
        dec1 = np.floor(x * 10.0 + 1e-6).astype(np.int64)
        ip_str = pd.Series(np.abs(ip)).astype(str)
        l1 = (ip_str.str.len() * 10 + ip_str.str[0].astype(int)).to_numpy(dtype=np.int64)

        c_cents, _ = pd.factorize(cents_mod, sort=False)
        key_specs.append((f"cents_{c}", f"cents_{c}", c_cents.astype(np.int32), int(c_cents.max()) + 1))
        for sub_nm, arr_d in [("d1", d1), ("d2", d2), ("u1", u1), ("int", ip), ("dec", dec1), ("l1", l1)]:
            cd, _ = pd.factorize(arr_d, sort=False)
            key_specs.append((f"{sub_nm}_{c}", f"dig_{c}", cd.astype(np.int32), int(cd.max()) + 1))

        # GPT-2 BPE keys from exact CSV string representation
        s_col = str_full[c]
        u_codes_s, uniq_s = pd.factorize(s_col, sort=False)
        bpe_lists = [tok.encode(" " + (str(v).strip() or "0")) for v in uniq_s]
        t1_u = np.array([b[0] if len(b) >= 1 else -1 for b in bpe_lists], dtype=np.int32)[u_codes_s]
        t2_u = np.array([b[1] if len(b) >= 2 else -1 for b in bpe_lists], dtype=np.int32)[u_codes_s]
        tl_u = np.array([b[-1] if len(b) >= 1 else -1 for b in bpe_lists], dtype=np.int32)[u_codes_s]
        tn_u = np.array([len(b) for b in bpe_lists], dtype=np.int32)[u_codes_s]
        for bnm, barr in [("t1", t1_u), ("t2", t2_u), ("tl", tl_u), ("tn", tn_u)]:
            cb, _ = pd.factorize(barr, sort=False)
            key_specs.append((f"{bnm}_{c}", f"bpe_{c}", cb.astype(np.int32), int(cb.max()) + 1))

    kmat_all = np.column_stack(all_kcnt_list)
    kcnt_per_col["row_kcnt_mean"] = kmat_all.mean(axis=1).astype(np.float32)
    kcnt_per_col["row_kcnt_min"] = kmat_all.min(axis=1).astype(np.float32)
    del str_full, raw_full, all_kcnt_list, kmat_all
    gc.collect()

    kcnt_df = pd.DataFrame(kcnt_per_col)
    del kcnt_per_col
    base_plus_kcnt = pd.concat([base_df, kcnt_df], axis=1)
    del base_df, kcnt_df
    gc.collect()

    # Ordered group buckets -> 27 compact TE columns + 1 total NB log-odds + 1 inner-OOF GLM log-odds = 29 TE cols!
    group_order = (
        [f"val_{c}" for c in FLOATS]
        + [f"cents_{c}" for c in FLOATS]
        + [f"dig_{c}" for c in FLOATS]
        + [f"bpe_{c}" for c in FLOATS]
        + ["int_nums", "cats", "flags"]
    )
    grp_to_idx = {g_nm: idx for idx, g_nm in enumerate(group_order)}
    n_grps = len(group_order)
    te_col_names = [f"te_{g_nm}" for g_nm in group_order] + ["te_all90_nb_lo", "te_inner_glm_lo"]

    log(f"Building leak-free inner-5-fold cross-fitted payloads across {len(key_specs)} keys -> {n_grps + 2} TE cols...")
    for f, (tr_idx, va_idx) in enumerate(folds):
        t_f0 = time.time()
        y_tr_f = y[tr_idx].astype(np.float64)
        prior_f = float(y_tr_f.mean())
        inner_splits = list(
            StratifiedKFold(5, shuffle=True, random_state=CANONICAL_SPLIT_SEED + 1 + f).split(
                np.zeros(len(tr_idx)), y[tr_idx]
            )
        )

        g_tr = np.zeros((len(tr_idx), n_grps), dtype=np.float32)
        g_va = np.zeros((len(va_idx), n_grps), dtype=np.float32)
        g_te = np.zeros((nte, n_grps), dtype=np.float32)

        for _, grp_tag, codes_all, ncat in key_specs:
            gi = grp_to_idx[grp_tag]
            c_tr = codes_all[tr_idx]
            c_va = codes_all[va_idx]
            c_te = codes_all[ntr:]

            lut_full = _te_centered_lo(c_tr, y_tr_f, ncat, prior_f, smooth=20.0)
            g_va[:, gi] += lut_full[c_va]
            g_te[:, gi] += lut_full[c_te]

            for in_a, in_b in inner_splits:
                pr_in = float(y_tr_f[in_a].mean())
                lut_in = _te_centered_lo(c_tr[in_a], y_tr_f[in_a], ncat, pr_in, smooth=20.0)
                g_tr[in_b, gi] += lut_in[c_tr[in_b]]

        nb_tr = g_tr.sum(axis=1, keepdims=True)
        nb_va = g_va.sum(axis=1, keepdims=True)
        nb_te = g_te.sum(axis=1, keepdims=True)

        # Strictly inner-fold cross-fitted linear GLM anchor on the 27 TE buckets (zero label leakage!)
        glm_tr = np.zeros((len(tr_idx), 1), dtype=np.float32)
        for in_a, in_b in inner_splits:
            sc_in = StandardScaler()
            Xa_in = sc_in.fit_transform(g_tr[in_a])
            Xb_in = sc_in.transform(g_tr[in_b])
            lr_in = LogisticRegression(C=0.2, max_iter=200, random_state=42 + f)
            lr_in.fit(Xa_in, y[tr_idx][in_a])
            glm_tr[in_b, 0] = lr_in.decision_function(Xb_in).astype(np.float32)

        sc_full = StandardScaler()
        X_tr_sc = sc_full.fit_transform(g_tr)
        lr_full = LogisticRegression(C=0.2, max_iter=200, random_state=42 + f)
        lr_full.fit(X_tr_sc, y[tr_idx])
        glm_va = lr_full.decision_function(sc_full.transform(g_va)).astype(np.float32)[:, None]
        glm_te = lr_full.decision_function(sc_full.transform(g_te)).astype(np.float32)[:, None]

        te_mat_tr = np.hstack([g_tr, nb_tr, glm_tr])
        te_mat_va = np.hstack([g_va, nb_va, glm_va])
        te_mat_te = np.hstack([g_te, nb_te, glm_te])

        X_fit_f = pd.concat(
            [base_plus_kcnt.iloc[tr_idx].reset_index(drop=True), pd.DataFrame(te_mat_tr, columns=te_col_names)],
            axis=1,
        )
        X_va_f = pd.concat(
            [base_plus_kcnt.iloc[va_idx].reset_index(drop=True), pd.DataFrame(te_mat_va, columns=te_col_names)],
            axis=1,
        )
        X_te_f = pd.concat(
            [base_plus_kcnt.iloc[ntr:].reset_index(drop=True), pd.DataFrame(te_mat_te, columns=te_col_names)],
            axis=1,
        )

        val_glm_auc = float(roc_auc_score(y[va_idx], glm_va[:, 0])) if len(np.unique(y[va_idx])) > 1 else 0.5
        pd.to_pickle(
            {"X_fit": X_fit_f, "y_fit": y[tr_idx], "X_va": X_va_f, "y_va": y[va_idx], "X_te": X_te_f},
            work_dir / f"digte_f{f}.pkl",
        )
        log(
            f"  [DigTE Prep] Fold {f}: {X_fit_f.shape[1]} cols built in {time.time()-t_f0:.1f}s "
            f"(inner-GLM val AUC={val_glm_auc:.6f})"
        )
        del X_fit_f, X_va_f, X_te_f, g_tr, g_va, g_te, te_mat_tr, te_mat_va, te_mat_te
        gc.collect()

    del base_plus_kcnt, key_specs
    gc.collect()
    return y, test_ids, folds


def majority_downsample_indices(y_fit: np.ndarray, target_rows: int, seed: int) -> tuple[np.ndarray, float]:
    pos_idx = np.flatnonzero(y_fit == 1)
    neg_idx = np.flatnonzero(y_fit == 0)
    n_pos = len(pos_idx)
    n_neg_full = len(neg_idx)
    rng = np.random.RandomState(int(seed % (2**31 - 1)))
    if len(y_fit) <= target_rows or n_pos >= target_rows:
        return rng.permutation(len(y_fit)), 0.0
    m_neg = target_rows - n_pos
    chosen_neg = rng.choice(neg_idx, size=m_neg, replace=False)
    sel = rng.permutation(np.concatenate([pos_idx, chosen_neg]))
    shift_offset = float(math.log(float(n_neg_full) / float(m_neg)))
    return sel, shift_offset


def build_tabicl_estimator(cls, device_str: str, n_estimators: int, batch_size: int, kv_cache: bool, ckpt_version: str, seed: int, offload_dir: Path):
    sig = inspect.signature(cls.__init__)
    kw: dict[str, Any] = {"n_estimators": n_estimators, "device": device_str, "random_state": seed}
    if "batch_size" in sig.parameters:
        kw["batch_size"] = batch_size
    if "kv_cache" in sig.parameters:
        kw["kv_cache"] = kv_cache
    if "use_amp" in sig.parameters:
        kw["use_amp"] = True if device_str.startswith("cuda") else False
    if "checkpoint_version" in sig.parameters:
        kw["checkpoint_version"] = ckpt_version
    if "offload_mode" in sig.parameters:
        kw["offload_mode"] = "auto"
    if "disk_offload_dir" in sig.parameters:
        offload_dir.mkdir(parents=True, exist_ok=True)
        kw["disk_offload_dir"] = str(offload_dir)
    if "verbose" in sig.parameters:
        kw["verbose"] = False
    return cls(**kw)


def predict_chunked(clf, X: pd.DataFrame, chunk_size: int) -> np.ndarray:
    fraud_col = list(clf.classes_).index(1)
    parts: list[np.ndarray] = []
    for s in range(0, len(X), chunk_size):
        p = clf.predict_proba(X.iloc[s : s + chunk_size])[:, fraud_col]
        parts.append(np.asarray(p, dtype=np.float64))
    return np.concatenate(parts, axis=0)


def _tabicl_bag_worker(
    gpu_idx: int,
    my_bags: list[int],
    work_dir_str: str,
    ckpt_version: str,
    ctx_rows: int,
    n_est_per_bag: int,
    allow_mock: bool,
    use_cuda: bool,
) -> None:
    if use_cuda and torch.cuda.is_available():
        torch.cuda.set_device(gpu_idx)
        device_str = f"cuda:{gpu_idx}"
    else:
        device_str = "cpu"

    cls, _ = ensure_tabicl_installed(allow_mock=allow_mock)
    work_dir = Path(work_dir_str)
    offload_dir = work_dir / f"offload_g{gpu_idx}"

    for f in range(N_OUTER_FOLDS):
        pkl_p = work_dir / f"digte_f{f}.pkl"
        payload = pd.read_pickle(pkl_p)
        X_fit: pd.DataFrame = payload["X_fit"]
        y_fit: np.ndarray = payload["y_fit"]
        X_va: pd.DataFrame = payload["X_va"]
        y_va: np.ndarray = payload["y_va"]
        X_te: pd.DataFrame = payload["X_te"]
        del payload
        gc.collect()

        for bag in my_bags:
            t0 = time.time()
            job_seed = TABICL_BASE_SEED + f * 100 + bag * 17
            sel_local, shift_offset = majority_downsample_indices(y_fit, ctx_rows, job_seed)
            X_ctx = X_fit.iloc[sel_local]
            y_ctx = y_fit[sel_local]

            configs = [(True, 1, 45_000), (False, 1, 60_000)]
            p_va: np.ndarray | None = None
            p_te: np.ndarray | None = None
            for attempt, (use_kv, bsz, c_sz) in enumerate(configs):
                clf = None
                try:
                    clf = build_tabicl_estimator(cls, device_str, n_est_per_bag, bsz, use_kv, ckpt_version, job_seed, offload_dir)
                    clf.fit(X_ctx, y_ctx)
                    p_va = predict_chunked(clf, X_va, c_sz)
                    p_te = predict_chunked(clf, X_te, c_sz)
                    if not (np.isfinite(p_va).all() and np.isfinite(p_te).all()):
                        raise RuntimeError("Non-finite TabICLv2 probabilities")
                    break
                except Exception as exc:
                    log(f"  [WARN][TabICLv2-DigTE][{device_str}] f={f} bag={bag} attempt={attempt} ({exc})")
                    if clf is not None:
                        del clf
                    shutil.rmtree(offload_dir, ignore_errors=True)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if attempt == len(configs) - 1:
                        raise
                finally:
                    if clf is not None:
                        del clf
                    shutil.rmtree(offload_dir, ignore_errors=True)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            assert p_va is not None and p_te is not None
            z_va = np.asarray(prob_to_logit(p_va, eps=1e-7), dtype=np.float64) - shift_offset
            z_te = np.asarray(prob_to_logit(p_te, eps=1e-7), dtype=np.float64) - shift_offset
            save_npy_atomic(work_dir / f"tabicl_f{f}_b{bag}_va.npy", z_va.astype(np.float32))
            save_npy_atomic(work_dir / f"tabicl_f{f}_b{bag}_te.npy", z_te.astype(np.float32))
            auc_b = float(roc_auc_score(y_va, z_va)) if len(np.unique(y_va)) > 1 else 0.5
            log(
                f"  [TabICLv2-DigTE][{device_str}] Fold {f} Bag {bag}: AUC={auc_b:.6f} "
                f"(ctx={len(X_ctx):,}, pos={int(y_ctx.sum()):,}, cols={X_ctx.shape[1]}) in {time.time()-t0:.1f}s"
            )

        del X_fit, y_fit, X_va, y_va, X_te
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_part1_tabiclv2_digte(
    train_csv: Path,
    test_csv: Path,
    folds_pq: Path | None,
    out_dir: Path,
    work_dir: Path,
    n_gpus: int,
    smoke: bool,
    allow_mock: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    t0 = time.time()
    TabICLCls, is_mock = ensure_tabicl_installed(allow_mock=allow_mock)
    ckpt_v2 = "tabicl-classifier-v2-20260212.ckpt"
    prewarm_tabicl_checkpoint(TabICLCls, is_mock, ckpt_v2)

    y, test_ids, folds = build_per_fold_digte_payloads(train_csv, test_csv, folds_pq, work_dir, smoke=smoke)
    ctx_rows = 240 if smoke else 100_000
    n_est_per_bag = 1
    n_bags = 2 if smoke else 4

    if n_gpus >= 2 and n_bags >= 2:
        bags_g0 = list(range(0, n_bags // 2))
        bags_g1 = list(range(n_bags // 2, n_bags))
        log(f"Part 1: Spawning Dual-T4 TabICLv2-DigTE workers (cuda:0 -> bags {bags_g0} | cuda:1 -> bags {bags_g1})...")
        ctx = mp.get_context("spawn")
        procs = []
        for gi, blist in [(0, bags_g0), (1, bags_g1)]:
            p = ctx.Process(
                target=_tabicl_bag_worker,
                args=(gi, blist, str(work_dir), ckpt_v2, ctx_rows, n_est_per_bag, allow_mock, True),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"TabICLv2-DigTE worker exited with code {p.exitcode}")
    else:
        _tabicl_bag_worker(0, list(range(n_bags)), str(work_dir), ckpt_v2, ctx_rows, n_est_per_bag, allow_mock, n_gpus == 1)

    oof_z = np.zeros(len(y), dtype=np.float64)
    test_z = np.zeros(len(test_ids), dtype=np.float64)
    fold_aucs: list[float] = []

    for f, (_, va_idx) in enumerate(folds):
        va_bags = [np.load(work_dir / f"tabicl_f{f}_b{b}_va.npy").astype(np.float64) for b in range(n_bags)]
        te_bags = [np.load(work_dir / f"tabicl_f{f}_b{b}_te.npy").astype(np.float64) for b in range(n_bags)]
        zf_va = np.mean(va_bags, axis=0)
        zf_te = np.mean(te_bags, axis=0)
        oof_z[va_idx] = zf_va
        test_z += zf_te / N_OUTER_FOLDS
        f_auc = float(roc_auc_score(y[va_idx], zf_va)) if len(np.unique(y[va_idx])) > 1 else 0.5
        fold_aucs.append(f_auc)
        (work_dir / f"digte_f{f}.pkl").unlink(missing_ok=True)
        for b in range(n_bags):
            (work_dir / f"tabicl_f{f}_b{b}_va.npy").unlink(missing_ok=True)
            (work_dir / f"tabicl_f{f}_b{b}_te.npy").unlink(missing_ok=True)

    save_npy_atomic(out_dir / "sov_tabiclv2_digte_oof.npy", oof_z.astype(np.float32))
    save_npy_atomic(out_dir / "sov_tabiclv2_digte_test.npy", test_z.astype(np.float32))

    pooled_auc = float(roc_auc_score(y, oof_z)) if len(np.unique(y)) > 1 else 0.5
    dur_sec = time.time() - t0
    info = {
        "pooled_auc": pooled_auc,
        "fold_aucs": fold_aucs,
        "n_bags": n_bags,
        "ctx_rows": ctx_rows,
        "oof_mean": float(np.mean(oof_z)),
        "oof_std": float(np.std(oof_z)),
        "test_mean": float(np.mean(test_z)),
        "test_std": float(np.std(test_z)),
        "runtime_min": dur_sec / 60.0,
    }
    log(f"Part 1 [sov_tabiclv2_digte] SAVED! Pooled OOF AUC={pooled_auc:.6f} | Folds={[round(x,6) for x in fold_aucs]} in {dur_sec/60:.2f} min.")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return oof_z, test_z, y, test_ids, info


# ==============================================================================
# PART 2: 6-Epoch K=16/10 Compact GPT-2 Base (124M) Target-First LM (seed=777777)
# ==============================================================================


def build_compact_cache(
    cache_path: Path,
    train_csv: Path,
    test_csv: Path,
    orig_csv: Path | None,
    smoke: bool = False,
) -> dict[str, Any]:
    from transformers import GPT2TokenizerFast

    try:
        tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    except Exception:
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
    nrows_tr = 360 if smoke else None
    nrows_te = 140 if smoke else None
    nrows_og = 120 if smoke else None

    rd = lambda p, n: pd.read_csv(p, dtype=str, keep_default_na=False, nrows=n)
    tr = rd(train_csv, nrows_tr)
    te = rd(test_csv, nrows_te)
    og = rd(orig_csv, nrows_og) if (orig_csv is not None and orig_csv.is_file()) else tr.iloc[:100].copy()

    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    assert len(cols) == 24
    y_tr = parse_binary_target(tr[TARGET])
    y_og = parse_binary_target(og[TARGET])
    test_ids = te["id"].astype(np.int64).to_numpy()

    allv = pd.concat([tr[cols], te[cols], og[cols]], ignore_index=True)
    used: set[int] = set()
    per: list[tuple[np.ndarray, list[list[int]]]] = []
    max_val_bpe = 1
    for c in cols:
        codes, uniq = pd.factorize(allv[c], sort=False)
        ids = [tok.encode(" " + (str(v).strip() or "None")) for v in uniq]
        max_val_bpe = max(max_val_bpe, max(len(x) for x in ids))
        used.update(i for x in ids for i in x)
        per.append((codes, ids))

    lmax = max(6, max_val_bpe + 1)
    vocab = np.array(sorted(used), dtype=np.int32)
    remap = {int(g): i for i, g in enumerate(vocab)}
    col0 = len(vocab) + 4
    toks = np.full((len(allv), len(cols), lmax), -1, dtype=np.int16)
    for j, (codes, ids) in enumerate(per):
        t = np.full((len(ids), lmax), -1, dtype=np.int16)
        t[:, 0] = col0 + j
        for i, x in enumerate(ids):
            t[i, 1 : 1 + len(x)] = [remap[int(g)] for g in x]
        toks[:, j, :] = t[codes]

    y_all = np.concatenate([y_tr, np.full(len(te), -1, dtype=np.int8), y_og])
    colids = np.full((len(cols), 8), -1, dtype=np.int64)
    for j, c in enumerate(cols):
        x = tok.encode(" " + c)[:8]
        colids[j, : len(x)] = x
    lab = np.array([tok.encode(" False")[0], tok.encode(" True")[0]], dtype=np.int64)
    comma = np.array(tok.encode(","), dtype=np.int64)

    np.savez(
        cache_path,
        toks=toks,
        y=y_all,
        vocab=vocab,
        colids=colids,
        ntr=len(tr),
        nte=len(te),
        nog=len(og),
        lmax=lmax,
        lab=lab,
        comma=comma,
        test_ids=test_ids,
    )
    del tr, te, og, allv, per
    gc.collect()
    return load_compact_cache(cache_path)


def load_compact_cache(cache_path: Path) -> dict[str, Any]:
    z = np.load(cache_path)
    g: dict[str, Any] = {k: z[k] for k in ("toks", "vocab", "colids", "lab", "comma", "test_ids")}
    g["y"] = z["y"].astype(np.int64)
    for k in ("ntr", "nte", "nog", "lmax"):
        g[k] = int(z[k])
    g["V"] = int(len(g["vocab"]))
    g["END"], g["PAD"], g["LAB"], g["COL0"] = g["V"], g["V"] + 1, g["V"] + 2, g["V"] + 4
    g["NC"] = int(g["toks"].shape[1])
    g["BOS"] = g["COL0"] + g["NC"]
    g["NTOK"] = g["BOS"] + 1
    g["LABID"] = [g["LAB"], g["LAB"] + 1]
    raw_t = int((g["toks"] >= 0).sum((1, 2)).max()) + 1
    g["T"] = int(((raw_t + 7) // 8) * 8)
    return g


class RowsGPU:
    def __init__(self, g: dict[str, Any], device: torch.device):
        self.dev = device
        self.g = g
        self.T = int(g["T"])
        self.lmax = int(g["lmax"])
        self.t = torch.from_numpy(g["toks"]).to(device)
        self.lens = (g["toks"] >= 0).sum((1, 2)) + 1
        self.labid = torch.tensor(g["LABID"], dtype=torch.long, device=device)

    def perm(self, n: int, gen: torch.Generator) -> torch.Tensor:
        return torch.rand(n, self.g["NC"], device=self.dev, generator=gen).argsort(1)

    def aligned_t(self, raw_len: int) -> int:
        return min(self.T, max(8, ((int(raw_len) + 7) // 8) * 8))

    def batches(self, rows: np.ndarray, bs: int, rs: np.random.RandomState, group: int = 64) -> tuple[torch.Tensor, list[int]]:
        n_usable = (len(rows) // bs) * bs
        o = rs.permutation(rows)[:n_usable]
        for c in range(0, len(o), bs * group):
            s = o[c : c + bs * group]
            o[c : c + bs * group] = s[np.argsort(self.lens[s], kind="stable")]
        b = o.reshape(-1, bs)[rs.permutation(len(o) // bs)]
        t_list = [self.aligned_t(m) for m in self.lens[b].max(1).tolist()]
        return torch.as_tensor(b, dtype=torch.long, device=self.dev), t_list

    def assemble(self, idx: torch.Tensor, lab: torch.Tensor, perm: torch.Tensor, T_cur: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.g
        T = int(T_cur or self.T)
        bsz = idx.numel()
        seg = self.t[idx].long().gather(1, perm[:, :, None].expand(-1, -1, self.lmax)).reshape(bsz, -1)
        valid = seg >= 0
        pos = torch.where(valid, valid.cumsum(1), torch.full_like(seg, T + 1))
        buf = torch.full((bsz, T + 2), g["PAD"], dtype=torch.long, device=self.dev)
        buf.scatter_(1, pos.clamp_max(T + 1), seg.clamp_min(0))
        buf = buf[:, : T + 1]
        buf[:, 0] = self.labid[lab]
        cur, nxt = buf[:, :-1], buf[:, 1:]
        tgt = torch.where(nxt < g["V"], nxt, torch.full_like(nxt, g["END"]))
        tgt = torch.where(cur == g["PAD"], torch.full_like(tgt, -100), tgt)
        tgt[:, 0] = -100
        return cur.contiguous(), tgt.contiguous()


class GPT2CompactBlock(nn.Module):
    def __init__(self, d: int, nh: int, p: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)
        self.nh = nh
        self.p = p
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(self.ln_1(x)).split(dim, dim=2)
        hd = dim // self.nh
        q = q.view(bsz, seq_len, self.nh, hd).transpose(1, 2)
        k = k.view(bsz, seq_len, self.nh, hd).transpose(1, 2)
        v = v.view(bsz, seq_len, self.nh, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0, is_causal=True)
        x = x + self.drop(self.proj(attn.transpose(1, 2).reshape(bsz, seq_len, dim)))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln_2(x)), approximate="tanh")))


class CompactGPT2BaseLM(nn.Module):
    def __init__(self, ntok: int, nout: int, max_t: int, nl: int = 12, nh: int = 12, d: int = 768, p: float = 0.1):
        super().__init__()
        self.wte = nn.Embedding(ntok, d)
        self.wpe = nn.Embedding(max_t, d)
        self.h = nn.ModuleList(GPT2CompactBlock(d, nh, p) for _ in range(nl))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.drop = nn.Dropout(p)
        self.nout = nout

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.wte(x) + self.wpe.weight[: x.shape[1]])
        for blk in self.h:
            h = blk(h)
        return self.ln_f(h)

    def forward(self, x: torch.Tensor, tgt: torch.Tensor | None = None) -> torch.Tensor:
        h = self.hidden(x)
        if tgt is not None:
            valid = tgt.reshape(-1) >= 0
            hv = h.reshape(-1, h.shape[-1])[valid].float()
            tv = tgt.reshape(-1)[valid]
            if x.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    return F.cross_entropy(F.linear(hv, self.wte.weight[: self.nout].float()), tv)
            return F.cross_entropy(F.linear(hv, self.wte.weight[: self.nout].float()), tv)
        hf = h.float()
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                return F.linear(hf, self.wte.weight[: self.nout].float())
        return F.linear(hf, self.wte.weight[: self.nout].float())


def build_empty_gpt2_base(g: dict[str, Any], device: torch.device, smoke: bool = False) -> CompactGPT2BaseLM:
    if smoke:
        return CompactGPT2BaseLM(g["NTOK"], g["V"] + 1, g["T"], nl=2, nh=4, d=64, p=0.1).to(device)
    return CompactGPT2BaseLM(g["NTOK"], g["V"] + 1, g["T"], nl=12, nh=12, d=768, p=0.1).to(device)


def init_from_pretrained_gpt2_base(g: dict[str, Any], device: torch.device, smoke: bool = False) -> CompactGPT2BaseLM:
    if smoke:
        return build_empty_gpt2_base(g, device, smoke=True)
    from transformers import GPT2LMHeadModel

    sd = GPT2LMHeadModel.from_pretrained("gpt2").state_dict()
    m = CompactGPT2BaseLM(g["NTOK"], g["V"] + 1, g["T"], nl=12, nh=12, d=768, p=0.1)
    prefix = "transformer."
    with torch.no_grad():
        for i, blk in enumerate(m.h):
            q = f"{prefix}h.{i}."
            for name, key in (("ln_1", "ln_1"), ("ln_2", "ln_2")):
                getattr(blk, name).weight.copy_(sd[q + key + ".weight"])
                getattr(blk, name).bias.copy_(sd[q + key + ".bias"])
            for name, key in (("qkv", "attn.c_attn"), ("proj", "attn.c_proj"), ("fc", "mlp.c_fc"), ("out", "mlp.c_proj")):
                getattr(blk, name).weight.copy_(sd[q + key + ".weight"].T)
                getattr(blk, name).bias.copy_(sd[q + key + ".bias"])
        m.ln_f.weight.copy_(sd[prefix + "ln_f.weight"])
        m.ln_f.bias.copy_(sd[prefix + "ln_f.bias"])
        w = sd["transformer.wte.weight"]
        m.wpe.weight.copy_(sd["transformer.wpe.weight"][: g["T"]])
        m.wte.weight[: g["V"]] = w[torch.from_numpy(g["vocab"]).long()]
        m.wte.weight[g["END"]] = w[int(g["comma"][0])]
        m.wte.weight[g["BOS"]] = w[50256]
        m.wte.weight[g["PAD"]] = w.mean(0)
        m.wte.weight[g["LAB"] : g["LAB"] + 2] = w[torch.from_numpy(g["lab"]).long()]
        for j, r in enumerate(g["colids"]):
            valid_c = r[r >= 0]
            m.wte.weight[g["COL0"] + j] = w[torch.from_numpy(valid_c).long()].mean(0)
    del sd
    gc.collect()
    return m.to(device)


def train_loop_base(
    m: nn.Module,
    R: RowsGPU,
    y_dev: torch.Tensor,
    rows: np.ndarray,
    epochs: int,
    bs: int,
    lr_max: float,
    lr_min: float,
    name: str,
    seed: int,
    device: torch.device,
    max_wall_sec: float | None = None,
) -> float:
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    per = max(1, len(rows) // bs)
    total = per * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=lr_max, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator(device=device)
    m.train()

    t0, seen, step_idx, run_loss, stopped = time.time(), 0, 0, 0.0, False
    for ep in range(epochs):
        gen.manual_seed(int(seed * 1000 + ep))
        rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
        bt, tb = R.batches(rows, bs, rs)
        for s in range(len(tb)):
            cur_lr = cosine_lr(step_idx, total, lr_max, lr_min, warmup_steps=200)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            idx = bt[s]
            inp, tgt = R.assemble(idx, y_dev[idx], R.perm(idx.numel(), gen), tb[s])
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = m(inp, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss = m(inp, tgt)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            opt.zero_grad(set_to_none=True)
            run_loss += float(loss.detach().item())
            seen += idx.numel()
            step_idx += 1
            if step_idx % 2000 == 0:
                log(
                    f"  [{name}] ep {ep+1}/{epochs} step {step_idx}/{total} lr={cur_lr:.2e} "
                    f"loss={run_loss/2000:.4f} ({seen/max(1e-6,time.time()-t0):.0f} rows/s)"
                )
                run_loss = 0.0
            if max_wall_sec is not None and (time.time() - t0) >= max_wall_sec:
                stopped = True
                break
        if stopped:
            break
        log(f"  [{name}] Epoch {ep+1}/{epochs} done in {(time.time()-t0)/60:.2f}m ({seen/max(1e-6,time.time()-t0):.0f} rows/s)")
    if use_amp:
        torch.cuda.synchronize(device)
    return seen / max(1e-6, time.time() - t0)


@torch.no_grad()
def score_orders_base(
    m: CompactGPT2BaseLM,
    R: RowsGPU,
    rows: np.ndarray,
    k_orders: int,
    seed: int,
    device: torch.device,
    bs: int = 640,
) -> tuple[np.ndarray, float]:
    if k_orders <= 0:
        return np.zeros((len(rows), 0, 2), dtype=np.float32), 0.0
    m.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t0 = time.time()
    srt = np.argsort(R.lens[rows], kind="stable")
    ls = R.lens[rows][srt]
    rows_t = torch.as_tensor(rows[srt], dtype=torch.long, device=device)
    out = torch.zeros((len(rows), k_orders, 2), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    use_amp = device.type == "cuda"
    for k in range(k_orders):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            n = idx.numel()
            perm = R.perm(n, gen)
            t_cur = R.aligned_t(int(ls[s + n - 1]))
            inp, tgt = R.assemble(idx, torch.zeros(n, dtype=torch.long, device=device), perm, t_cur)
            both = torch.cat([inp, inp], dim=0)
            both[n:, 0] = R.labid[1]
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = m(both)
            else:
                lg = m(both)
            nll = (
                F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.repeat(2, 1).reshape(-1), ignore_index=-100, reduction="none")
                .view(2 * n, -1)
                .sum(1)
            )
            out[s : s + n, k, 0] = -nll[:n]
            out[s : s + n, k, 1] = -nll[n:]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    rps = (len(rows) * k_orders) / max(1e-6, time.time() - t0)
    res = np.empty((len(rows), k_orders, 2), dtype=np.float32)
    res[srt] = out.cpu().numpy()
    del out
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res, rps


def compute_log_odds_variants(ll: np.ndarray, prior: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prior_lo = float(np.log(prior / (1.0 - prior)))
    k = ll.shape[1]
    t_lse = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1) - math.log(k)
    f_lse = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1) - math.log(k)
    z_lse = (t_lse - f_lse) + prior_lo
    z_poe = np.mean(ll[:, :, 1].astype(np.float64) - ll[:, :, 0].astype(np.float64), axis=1) + prior_lo
    return 0.5 * z_poe + 0.5 * z_lse, z_poe, z_lse


def _ddp_base_replica_worker(
    rank: int,
    world_size: int,
    cache_path_str: str,
    init_ckpt_str: str,
    out_ckpt_str: str,
    epochs: int,
    per_gpu_bs: int,
    lr_max: float,
    lr_min: float,
    seed: int,
    max_wall_sec: float,
    smoke: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29537"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        g = load_compact_cache(Path(cache_path_str))
        R = RowsGPU(g, device)
        y_dev = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=device)
        m = build_empty_gpt2_base(g, device, smoke=smoke)
        m.load_state_dict(torch.load(init_ckpt_str, map_location=device, weights_only=True))
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[rank])

        og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
        per_total = max(1, len(og_rows) // (per_gpu_bs * world_size))
        total_steps = per_total * epochs
        opt = torch.optim.AdamW(ddp_m.parameters(), lr=lr_max, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        gen = torch.Generator(device=device)

        ddp_m.train()
        t0 = time.time()
        seen_global = 0
        for ep in range(epochs):
            rs = np.random.RandomState(int((seed * 1000 + ep) % (2**31 - 1)))
            perm_all = rs.permutation(og_rows)[: per_total * per_gpu_bs * world_size]
            my_rows = perm_all[rank::world_size]
            gen.manual_seed(int(seed * 10000 + ep * 10 + rank))
            bt, tb = R.batches(my_rows, per_gpu_bs, np.random.RandomState(int((seed * 500 + ep + rank) % (2**31 - 1))))
            for s in range(len(tb)):
                step = ep * per_total + s
                cur_lr = cosine_lr(step, total_steps, lr_max, lr_min, warmup_steps=80)
                for grp in opt.param_groups:
                    grp["lr"] = cur_lr
                idx = bt[s]
                inp, tgt = R.assemble(idx, y_dev[idx], R.perm(idx.numel(), gen), tb[s])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = ddp_m(inp, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(ddp_m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                seen_global += idx.numel() * world_size
            if rank == 0 and ((ep + 1) % 15 == 0 or ep + 1 == epochs):
                log(f"  [GPT2-6ep DDP-Replica] Epoch {ep+1}/{epochs} in {(time.time()-t0)/60:.2f}m ({seen_global/max(1e-6,time.time()-t0):.0f} rows/s)")
            stop_flag = torch.tensor([1 if (time.time() - t0) >= max_wall_sec else 0], device=device)
            dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                break
        if rank == 0:
            save_torch_atomic(m.state_dict(), Path(out_ckpt_str))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _gpt2_6ep_phase_a_worker(
    gpu_idx: int,
    n_gpus: int,
    my_folds: list[int],
    cache_path_str: str,
    replica_ckpt_str: str,
    work_dir_str: str,
    epochs: int,
    train_bs: int,
    score_bs: int,
    lr_max: float,
    lr_min: float,
    k_oof: int,
    k_test: int,
    seed: int,
    smoke: bool,
) -> None:
    device = torch.device(f"cuda:{gpu_idx}") if (torch.cuda.is_available() and n_gpus > 0) else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(gpu_idx)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    work_dir = Path(work_dir_str)
    g = load_compact_cache(Path(cache_path_str))
    R = RowsGPU(g, device)
    y = g["y"]
    y_dev = torch.as_tensor(np.maximum(y, 0), dtype=torch.long, device=device)
    ntr, nte = g["ntr"], g["nte"]
    test_rows = np.arange(ntr, ntr + nte)
    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y[:ntr]))

    for f in my_folds:
        tr_idx, va_idx = folds[f]
        m = build_empty_gpt2_base(g, device, smoke=smoke)
        m.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
        train_loop_base(m, R, y_dev, tr_idx, epochs, train_bs, lr_max, lr_min, f"gpt2_6ep_w{gpu_idx}_f{f}", seed + f, device)

        ll_va, _ = score_orders_base(m, R, va_idx, k_oof, seed + 100 + f, device, bs=score_bs)
        ll_te, _ = score_orders_base(m, R, test_rows, k_test, seed + 200 + f, device, bs=score_bs)
        save_npy_atomic(work_dir / f"ll6_oof_{f}.npy", ll_va)
        save_npy_atomic(work_dir / f"ll6_test_{f}.npy", ll_te)
        zh, zp, zl = compute_log_odds_variants(ll_va, float(y[tr_idx].mean()))
        val_auc_h = float(roc_auc_score(y[va_idx], zh)) if len(np.unique(y[va_idx])) > 1 else 0.5
        val_auc_p = float(roc_auc_score(y[va_idx], zp)) if len(np.unique(y[va_idx])) > 1 else 0.5
        val_auc_l = float(roc_auc_score(y[va_idx], zl)) if len(np.unique(y[va_idx])) > 1 else 0.5
        log(f"[GPT2-6ep Worker {gpu_idx}] Fold {f} DONE: hyb={val_auc_h:.6f} | poe={val_auc_p:.6f} | lse={val_auc_l:.6f}")
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _gpt2_6ep_ddp_fold2_worker(
    rank: int,
    world_size: int,
    cache_path_str: str,
    replica_ckpt_str: str,
    work_dir_str: str,
    epochs: int,
    global_bs: int,
    score_bs: int,
    lr_max: float,
    lr_min: float,
    k_oof: int,
    k_test: int,
    seed: int,
    smoke: bool,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29543"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        work_dir = Path(work_dir_str)
        g = load_compact_cache(Path(cache_path_str))
        R = RowsGPU(g, device)
        y = g["y"]
        y_dev = torch.as_tensor(np.maximum(y, 0), dtype=torch.long, device=device)
        ntr, nte = g["ntr"], g["nte"]
        test_rows = np.arange(ntr, ntr + nte)
        folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y[:ntr]))
        tr2, va2 = folds[2]

        per_gpu_bs = max(8, global_bs // world_size)
        m = build_empty_gpt2_base(g, device, smoke=smoke)
        m.load_state_dict(torch.load(replica_ckpt_str, map_location=device, weights_only=True))
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[rank])

        per_total = max(1, len(tr2) // (per_gpu_bs * world_size))
        total_steps = per_total * epochs
        opt = torch.optim.AdamW(ddp_m.parameters(), lr=lr_max, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        gen = torch.Generator(device=device)

        ddp_m.train()
        t0, step_idx, seen_global = time.time(), 0, 0
        for ep in range(epochs):
            rs = np.random.RandomState(int(((seed + 2) * 1000 + ep) % (2**31 - 1)))
            perm_all = rs.permutation(tr2)[: per_total * per_gpu_bs * world_size]
            my_rows = perm_all[rank::world_size]
            gen.manual_seed(int((seed + 2) * 10000 + ep * 10 + rank))
            bt, tb = R.batches(my_rows, per_gpu_bs, np.random.RandomState(int(((seed + 2) * 500 + ep + rank) % (2**31 - 1))))
            for s in range(len(tb)):
                cur_lr = cosine_lr(step_idx, total_steps, lr_max, lr_min, warmup_steps=200)
                for grp in opt.param_groups:
                    grp["lr"] = cur_lr
                idx = bt[s]
                inp, tgt = R.assemble(idx, y_dev[idx], R.perm(idx.numel(), gen), tb[s])
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = ddp_m(inp, tgt)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(ddp_m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                seen_global += idx.numel() * world_size
                step_idx += 1
            if rank == 0:
                log(f"  [GPT2-6ep DDP-Fold2] Epoch {ep+1}/{epochs} in {(time.time()-t0)/60:.2f}m ({seen_global/max(1e-6,time.time()-t0):.0f} global rows/s)")

        dist.barrier()
        del ddp_m, opt, scaler
        torch.cuda.empty_cache()

        ka_oof, ka_te = (k_oof + 1) // 2, (k_test + 1) // 2
        my_ko = ka_oof if rank == 0 else (k_oof - ka_oof)
        my_kt = ka_te if rank == 0 else (k_test - ka_te)
        ll_va_part, _ = score_orders_base(m, R, va2, my_ko, seed + 102 + rank * 1000, device, bs=score_bs)
        ll_te_part, _ = score_orders_base(m, R, test_rows, my_kt, seed + 202 + rank * 1000, device, bs=score_bs)
        save_npy_atomic(work_dir / f"ll6_oof_2_part{rank}.npy", ll_va_part)
        save_npy_atomic(work_dir / f"ll6_test_2_part{rank}.npy", ll_te_part)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run_part2_gpt2_6ep(
    train_csv: Path,
    test_csv: Path,
    orig_csv: Path | None,
    out_dir: Path,
    work_dir: Path,
    n_gpus: int,
    seed: int,
    smoke: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    t0 = time.time()
    cache_path = work_dir / "compact_cache_6ep.npz"
    g = build_compact_cache(cache_path, train_csv, test_csv, orig_csv, smoke=smoke)
    dev0 = torch.device("cuda:0" if n_gpus > 0 else "cpu")

    init_ckpt = work_dir / "gpt2b_init.pt"
    replica_ckpt = work_dir / "replica_gpt2b.pt"
    m_init = init_from_pretrained_gpt2_base(g, torch.device("cpu"), smoke=smoke)
    save_torch_atomic(m_init.state_dict(), init_ckpt)
    del m_init
    gc.collect()

    rep_epochs = 2 if smoke else 60
    rep_lr_max, rep_lr_min = 1.0e-4, 1.0e-5
    rep_cap_sec = 900.0
    ran_ddp = False
    if n_gpus >= 2 and not smoke:
        try:
            log(f"Part 2 Stage-1: 2-GPU DDP {rep_epochs}-epoch pretrain on {g['nog']:,} original rows...")
            mp.spawn(
                _ddp_base_replica_worker,
                args=(2, str(cache_path), str(init_ckpt), str(replica_ckpt), rep_epochs, 32, rep_lr_max, rep_lr_min, seed, rep_cap_sec, smoke),
                nprocs=2,
                join=True,
            )
            ran_ddp = replica_ckpt.is_file()
        except Exception as exc:
            log(f"[WARN] GPT2-6ep Stage-1 DDP fallback ({exc})")
            ran_ddp = False

    if not ran_ddp:
        rep_bs = 16 if smoke else 64
        m_rep = build_empty_gpt2_base(g, dev0, smoke=smoke)
        m_rep.load_state_dict(torch.load(init_ckpt, map_location=dev0, weights_only=True))
        R0 = RowsGPU(g, dev0)
        y_dev0 = torch.as_tensor(np.maximum(g["y"], 0), dtype=torch.long, device=dev0)
        og_rows = np.arange(g["ntr"] + g["nte"], len(g["y"]))
        train_loop_base(m_rep, R0, y_dev0, og_rows, rep_epochs, rep_bs, rep_lr_max, rep_lr_min, "replica_6ep", seed, dev0, max_wall_sec=rep_cap_sec)
        save_torch_atomic(m_rep.state_dict(), replica_ckpt)
        del m_rep, R0, y_dev0
        gc.collect()
        if dev0.type == "cuda":
            torch.cuda.empty_cache()

    ft_epochs = 1 if smoke else 6
    train_bs = 16 if smoke else 64
    score_bs = 32 if smoke else 640
    ft_lr_max, ft_lr_min = 1.2e-4, 8.0e-6
    k_oof = 2 if smoke else 16
    k_test = 2 if smoke else 10

    if n_gpus >= 2:
        log(f"Part 2 Stage-2A: Spawning Dual-T4 6-Epoch workers (cuda:0 -> [0,1] | cuda:1 -> [3,4], K={k_oof}/{k_test})...")
        ctx = mp.get_context("spawn")
        procs = []
        for gi, flist in [(0, [0, 1]), (1, [3, 4])]:
            p = ctx.Process(
                target=_gpt2_6ep_phase_a_worker,
                args=(gi, 2, flist, str(cache_path), str(replica_ckpt), str(work_dir), ft_epochs, train_bs, score_bs, ft_lr_max, ft_lr_min, k_oof, k_test, seed, smoke),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPT2-6ep worker failed with exitcode={p.exitcode}")

        ran_f2 = False
        try:
            log("Part 2 Stage-2B: 2-GPU DDP Co-Training + Co-Scoring Fold 2...")
            mp.spawn(
                _gpt2_6ep_ddp_fold2_worker,
                args=(2, str(cache_path), str(replica_ckpt), str(work_dir), ft_epochs, train_bs, score_bs, ft_lr_max, ft_lr_min, k_oof, k_test, seed, smoke),
                nprocs=2,
                join=True,
            )
            ran_f2 = (work_dir / "ll6_oof_2_part0.npy").is_file() and (work_dir / "ll6_oof_2_part1.npy").is_file()
        except Exception as exc:
            log(f"[WARN] GPT2-6ep Fold-2 DDP fallback ({exc})")
            ran_f2 = False

        if ran_f2:
            save_npy_atomic(work_dir / "ll6_oof_2.npy", np.concatenate([np.load(work_dir / "ll6_oof_2_part0.npy"), np.load(work_dir / "ll6_oof_2_part1.npy")], axis=1))
            save_npy_atomic(work_dir / "ll6_test_2.npy", np.concatenate([np.load(work_dir / "ll6_test_2_part0.npy"), np.load(work_dir / "ll6_test_2_part1.npy")], axis=1))
        else:
            _gpt2_6ep_phase_a_worker(0, 1, [2], str(cache_path), str(replica_ckpt), str(work_dir), ft_epochs, train_bs, score_bs, ft_lr_max, ft_lr_min, k_oof, k_test, seed, smoke)
    else:
        _gpt2_6ep_phase_a_worker(0, n_gpus, [0, 1, 2, 3, 4], str(cache_path), str(replica_ckpt), str(work_dir), ft_epochs, train_bs, score_bs, ft_lr_max, ft_lr_min, k_oof, k_test, seed, smoke)

    ntr, nte = g["ntr"], g["nte"]
    y_tr = g["y"][:ntr]
    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(ntr), y_tr))

    oof_hyb = np.zeros(ntr, dtype=np.float64)
    oof_poe = np.zeros(ntr, dtype=np.float64)
    oof_lse = np.zeros(ntr, dtype=np.float64)
    test_hyb = np.zeros(nte, dtype=np.float64)
    test_poe = np.zeros(nte, dtype=np.float64)
    test_lse = np.zeros(nte, dtype=np.float64)

    fold_details = []
    for f, (tr_idx, va_idx) in enumerate(folds):
        pr = float(y_tr[tr_idx].mean())
        ll_va = np.load(work_dir / f"ll6_oof_{f}.npy")
        ll_te = np.load(work_dir / f"ll6_test_{f}.npy")
        zh_v, zp_v, zl_v = compute_log_odds_variants(ll_va, pr)
        zh_t, zp_t, zl_t = compute_log_odds_variants(ll_te, pr)
        oof_hyb[va_idx], oof_poe[va_idx], oof_lse[va_idx] = zh_v, zp_v, zl_v
        test_hyb += zh_t / N_OUTER_FOLDS
        test_poe += zp_t / N_OUTER_FOLDS
        test_lse += zl_t / N_OUTER_FOLDS
        fold_details.append(
            {
                "fold": f,
                "k_oof": int(ll_va.shape[1]),
                "k_test": int(ll_te.shape[1]),
                "auc_hyb": float(roc_auc_score(y_tr[va_idx], zh_v)) if len(np.unique(y_tr[va_idx])) > 1 else 0.5,
                "auc_poe": float(roc_auc_score(y_tr[va_idx], zp_v)) if len(np.unique(y_tr[va_idx])) > 1 else 0.5,
                "auc_lse": float(roc_auc_score(y_tr[va_idx], zl_v)) if len(np.unique(y_tr[va_idx])) > 1 else 0.5,
            }
        )

    save_npy_atomic(out_dir / "sov_compact_gpt2_6ep_poe_oof.npy", oof_poe.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_gpt2_6ep_poe_test.npy", test_poe.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_gpt2_6ep_lse_oof.npy", oof_lse.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_gpt2_6ep_lse_test.npy", test_lse.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_gpt2_6ep_hyb_oof.npy", oof_hyb.astype(np.float32))
    save_npy_atomic(out_dir / "sov_compact_gpt2_6ep_hyb_test.npy", test_hyb.astype(np.float32))

    auc_hyb = float(roc_auc_score(y_tr, oof_hyb)) if len(np.unique(y_tr)) > 1 else 0.5
    auc_poe = float(roc_auc_score(y_tr, oof_poe)) if len(np.unique(y_tr)) > 1 else 0.5
    auc_lse = float(roc_auc_score(y_tr, oof_lse)) if len(np.unique(y_tr)) > 1 else 0.5
    dur_sec = time.time() - t0
    info = {
        "seed": seed,
        "epochs": ft_epochs,
        "k_oof": k_oof,
        "k_test": k_test,
        "pooled_auc_hyb": auc_hyb,
        "pooled_auc_poe": auc_poe,
        "pooled_auc_lse": auc_lse,
        "fold_details": fold_details,
        "runtime_min": dur_sec / 60.0,
    }
    log(f"Part 2 [sov_compact_gpt2_6ep] SAVED! Pooled OOF AUC: hyb={auc_hyb:.6f} | poe={auc_poe:.6f} | lse={auc_lse:.6f} in {dur_sec/60:.2f} min.")
    return oof_hyb, test_hyb, oof_poe, test_poe, oof_lse, test_lse, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast sub-100MB local smoke test")
    ap.add_argument("--allow-mock", action="store_true", help="Allow mock TabICL for local CPU smoke check")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    work_dir = out_dir / "_duo_work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_csv, test_csv, orig_csv, folds_pq = discover_data_paths(smoke=args.smoke)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for gi in range(n_gpus):
        prop = torch.cuda.get_device_properties(gi)
        log(f"Detected GPU {gi}: {prop.name} ({prop.total_memory / 2**30:.1f} GB)")

    # --- PART 1: TabICLv2-DigTE 4-Bag (~28 min on Dual T4) ---
    oof_tab, test_tab, y_tab, test_ids, info_tab = run_part1_tabiclv2_digte(
        train_csv=train_csv,
        test_csv=test_csv,
        folds_pq=folds_pq,
        out_dir=out_dir,
        work_dir=work_dir,
        n_gpus=n_gpus,
        smoke=args.smoke,
        allow_mock=args.allow_mock or args.smoke,
    )
    save_json_atomic(
        out_dir / "metrics.json",
        {"kernel": "tuantran7881/s6e11-gpu-lm5ep-tabicl-te-v1", "status": "part1_done", "sov_tabiclv2_digte": info_tab},
    )

    # --- PART 2: 6-Epoch Compact GPT-2 Base (seed=777777, K=16/10, ~60 min on Dual T4) ---
    oof_gh, test_gh, oof_gp, test_gp, oof_gl, test_gl, info_gpt2 = run_part2_gpt2_6ep(
        train_csv=train_csv,
        test_csv=test_csv,
        orig_csv=orig_csv,
        out_dir=out_dir,
        work_dir=work_dir,
        n_gpus=n_gpus,
        seed=GPT2_6EP_SEED,
        smoke=args.smoke,
    )

    shutil.rmtree(work_dir, ignore_errors=True)

    blend_oof = 0.55 * oof_tab + 0.45 * oof_gh
    blend_test = 0.55 * test_tab + 0.45 * test_gh
    blend_auc = float(roc_auc_score(y_tab, blend_oof)) if len(np.unique(y_tab)) > 1 else 0.5

    pd.DataFrame({"id": test_ids, TARGET: logit_to_prob(blend_test)}).to_csv(out_dir / "submission.csv", index=False)

    total_min = (time.time() - t_start) / 60.0
    metrics = {
        "kernel": "tuantran7881/s6e11-gpu-lm5ep-tabicl-te-v1",
        "status": "complete",
        "sov_tabiclv2_digte": info_tab,
        "sov_compact_gpt2_6ep": info_gpt2,
        "duo_blend_55_45_auc": blend_auc,
        "total_runtime_min": total_min,
    }
    save_json_atomic(out_dir / "metrics.json", metrics)
    log(
        f"ALL DONE! TabICLv2-DigTE={info_tab['pooled_auc']:.6f} | GPT2-6ep-hyb={info_gpt2['pooled_auc_hyb']:.6f} | "
        f"DuoBlend={blend_auc:.6f} in {total_min:.2f} min."
    )


if __name__ == "__main__":
    main()
