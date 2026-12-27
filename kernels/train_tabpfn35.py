"""
Sovereign Cloud GPU Kernel: Prior-Fitted In-Context Tabular Foundation Suite (TabICLv2 + TabICLv1.1)
Slug: tanluu/s6e11-gpu-tabpfn35-v1
Competition: Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)

Why TabICLv2 (ICML 2026, INRIA Soda, BSD 3-Clause Open-Source):
- `prior-labsai/tabpfn-3-5` & `tabpfn 10.2.0` are gated behind interactive account
  license acceptance (`TabPFNLicenseError` / `403 Forbidden` on unaccepted accounts).
- `TabICLv2` (`tabicl==2.2.0`, `jingang/TabICL` un-gated BSD-3 open-source weights)
  is a Prior-Data Fitted In-Context Transformer pretrained on synthetic SCM priors
  that outperforms TabPFN-2.5 & GBDTs on TabArena, runs 10x faster, and adds a
  100% novel Prior-Fitted Attention family not even present in external S6E11 OOFs!

Key Sovereign Design:
1. Canonical 5-Fold StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
2. Majority-Downsampled Contexts (`100k` & `140k` rows) keeping **100% of ALL ~9,351
   fold fraud positives** in every single estimator context + exact Bayes prior-shift
   log-odds calibration back to the true 1.670% fold prior:
     `z_cal = logit(p_sub) - log(N_neg_full / M_neg_sub)`
3. 100% Symmetric Dual-T4 Parallelism (`cuda:0` & `cuda:1` each execute 5 of the 10
   `(fold, sub_seed)` jobs per stage — zero GPU idle time!) with automatic VRAM
   self-healing (`kv_cache=True, batch_size=2` -> fallback `kv_cache=False, batch_size=1`).
4. Progressive Multi-Stage Sovereign Ensemble within `<= 75 min` wall-clock guard:
   - Stage 1: `tabiclv2_100k_s0` (Raw 24 features, 100k ctx, 2x4=8 estimators/fold)
   - Stage 2: `tabiclv2_140k_s1` (Raw 24 features, 140k ctx, independent seed=20261125)
   - Stage 3: `tabiclv2_fe_100k` (Raw 24 + Unsupervised String-Len/Digit/KCNT Rarity, zero TE!)
   - Stage 4: `tabiclv11_100k`   (Distinct `TabICLv1.1` prior checkpoint if time permits)
   Saves all individual `(oof.npy, test.npy)` pairs PLUS the combined ensemble under
   `(tabpfn35_350k_oof.npy, tabpfn35_350k_test.npy)` & `(tabiclv2_bag_oof.npy, tabiclv2_bag_test.npy)`.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TARGET = "is_fraud"
N_OUTER_FOLDS = 5
CANONICAL_SPLIT_SEED = 42


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def prob_to_logit(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def logit_to_prob(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def discover_csvs(smoke: bool = False) -> tuple[Path, Path]:
    train_csv: Path | None = None
    test_csv: Path | None = None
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
    if train_csv is None or test_csv is None:
        local_data = Path("data")
        if (local_data / "train.csv").is_file() and (local_data / "test.csv").is_file():
            train_csv = local_data / "train.csv"
            test_csv = local_data / "test.csv"
        elif not smoke:
            raise FileNotFoundError("Could not locate train.csv and test.csv!")
    return train_csv, test_csv  # type: ignore[return-value]


def ensure_tabicl_installed(allow_mock: bool = False):
    """Installs open-source tabicl (BSD-3) cleanly; supports lightweight mock in local smoke test."""
    try:
        from tabicl import TabICLClassifier  # type: ignore
        import tabicl  # type: ignore

        log(f"tabicl already available: version={getattr(tabicl, '__version__', 'unknown')}")
        return TabICLClassifier, False
    except ImportError:
        if allow_mock:
            log("Using lightweight MockTabICLClassifier for local zero-install smoke test.")
            from sklearn.linear_model import LogisticRegression

            class MockTabICLClassifier:
                def __init__(self, n_estimators=4, batch_size=2, kv_cache=True, device=None, random_state=42, **kwargs):
                    self.classes_ = np.array([0, 1])
                    self.random_state = random_state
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
        import tabicl  # type: ignore

        log(f"Successfully installed tabicl version={getattr(tabicl, '__version__', 'unknown')}")
        return TabICLClassifier, False


def sanitize_raw_frames(tr_df: pd.DataFrame, te_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ensures Python 3.13 / Pandas 2-3 string & bool dtypes map cleanly for TabICL OrdinalEncoder."""
    tr = tr_df.copy()
    te = te_df.copy()
    for col in tr.columns:
        dt = tr[col].dtype
        if pd.api.types.is_bool_dtype(dt):
            tr[col] = tr[col].astype(np.int8)
            te[col] = te[col].astype(np.int8)
        elif not pd.api.types.is_numeric_dtype(dt):
            combined = pd.concat([tr[col].astype(str), te[col].astype(str)], ignore_index=True)
            codes, _ = pd.factorize(combined, sort=True)
            # Store as pandas category so TabICL explicitly treats it as categorical
            tr[col] = pd.Categorical.from_codes(codes[: len(tr)], categories=range(int(codes.max()) + 1))
            te[col] = pd.Categorical.from_codes(codes[len(tr) :], categories=range(int(codes.max()) + 1))
    return tr, te


def build_unsupervised_fe_frames(
    train_csv: Path,
    test_csv: Path,
    tr_clean: pd.DataFrame,
    te_clean: pd.DataFrame,
    nrows_tr: int | None,
    nrows_te: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Builds zero-TE unsupervised Generative Rarity + Exact String/Digit features
    so TabICLv2 can attend to string formatting & rarity while staying 100%
    orthogonal (zero target encoding!) to our GLM-Boost GBDT stack.
    """
    tr_s = pd.read_csv(train_csv, dtype=str, keep_default_na=False, nrows=nrows_tr)
    te_s = pd.read_csv(test_csv, dtype=str, keep_default_na=False, nrows=nrows_te)
    feat_cols = [c for c in tr_s.columns if c not in ("id", TARGET)]
    n_tr = len(tr_s)
    all_s = pd.concat([tr_s[feat_cols], te_s[feat_cols]], ignore_index=True)
    del tr_s, te_s

    extra_all: dict[str, np.ndarray] = {}
    kcnt_logs: list[np.ndarray] = []
    rare_cnt = np.zeros(len(all_s), dtype=np.float32)

    for c in feat_cols:
        s_col = all_s[c]
        codes, uniq = pd.factorize(s_col, sort=False)
        counts = np.bincount(codes)[codes].astype(np.float32)
        lk = np.log1p(counts)
        extra_all[f"kcnt_{c}"] = lk
        kcnt_logs.append(lk)
        rare_cnt += (counts <= 3.0).astype(np.float32)

        # String length & decimal structure on numeric-like columns
        if pd.api.types.is_numeric_dtype(tr_clean[c].dtype) and tr_clean[c].dtype != np.int8:
            lens_u = np.array([len(v) for v in uniq], dtype=np.float32)
            extra_all[f"slen_{c}"] = lens_u[codes]
            vals = pd.concat([tr_clean[c], te_clean[c]], ignore_index=True).fillna(-999.0).to_numpy(dtype=np.float64)
            fl = np.floor(vals)
            frac = np.round((vals - fl) * 100.0)
            extra_all[f"cents_{c}"] = frac.astype(np.float32)

    kmat = np.column_stack(kcnt_logs)
    extra_all["row_kcnt_min"] = kmat.min(axis=1).astype(np.float32)
    extra_all["row_kcnt_mean"] = kmat.mean(axis=1).astype(np.float32)
    extra_all["row_kcnt_std"] = kmat.std(axis=1).astype(np.float32)
    extra_all["row_rare_le3"] = rare_cnt

    del all_s, kmat, kcnt_logs
    gc.collect()

    ext_df = pd.DataFrame(extra_all)
    tr_fe = pd.concat([tr_clean.reset_index(drop=True), ext_df.iloc[:n_tr].reset_index(drop=True)], axis=1)
    te_fe = pd.concat([te_clean.reset_index(drop=True), ext_df.iloc[n_tr:].reset_index(drop=True)], axis=1)
    tr_fe.index = tr_clean.index
    te_fe.index = te_clean.index
    del ext_df, extra_all
    gc.collect()
    return tr_fe, te_fe


def prewarm_checkpoint(cls, is_mock: bool, ckpt_version: str) -> None:
    """Downloads checkpoint once in main process before spawning Dual-T4 workers."""
    if is_mock:
        return
    X_tiny = pd.DataFrame({"a": np.linspace(0.0, 1.0, 40), "b": np.arange(40, dtype=np.float32)})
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
    log(f"Pre-warmed checkpoint `{ckpt_version}` cleanly in local cache.")


def majority_downsample_indices(y_tr: np.ndarray, target_rows: int, seed: int) -> tuple[np.ndarray, float]:
    """
    Keeps 100% of ALL fraud positives (y==1) and randomly downsamples y==0 to reach target_rows.
    Returns (shuffled_selected_indices, prior_shift_log_odds_offset).
    """
    pos_idx = np.flatnonzero(y_tr == 1)
    neg_idx = np.flatnonzero(y_tr == 0)
    n_pos = len(pos_idx)
    n_neg_full = len(neg_idx)
    rng = np.random.RandomState(int(seed % (2**31 - 1)))

    if len(y_tr) <= target_rows or n_pos >= target_rows:
        sel = rng.permutation(len(y_tr))
        return sel, 0.0

    m_neg = target_rows - n_pos
    chosen_neg = rng.choice(neg_idx, size=m_neg, replace=False)
    sel = rng.permutation(np.concatenate([pos_idx, chosen_neg]))
    # Exact Bayes prior shift: logit(p_true) = logit(p_sub) - log(N_neg_full / M_neg_sub)
    shift_offset = float(math.log(float(n_neg_full) / float(m_neg)))
    return sel, shift_offset


def build_tabicl_estimator(
    cls,
    device_str: str,
    n_estimators: int,
    batch_size: int,
    kv_cache: bool,
    ckpt_version: str,
    seed: int,
    offload_dir: Path,
):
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


def _gpu_stage_worker(
    gpu_idx: int,
    jobs: list[tuple[int, int, int]],
    data_pkl_path: str,
    work_dir_str: str,
    stage_tag: str,
    ckpt_version: str,
    ctx_rows: int,
    n_est_per_job: int,
    allow_mock: bool,
    use_cuda: bool,
) -> None:
    import torch

    if use_cuda and torch.cuda.is_available():
        torch.cuda.set_device(gpu_idx)
        device_str = f"cuda:{gpu_idx}"
    else:
        device_str = "cpu"

    cls, _ = ensure_tabicl_installed(allow_mock=allow_mock)
    payload = pd.read_pickle(data_pkl_path)
    X_all: pd.DataFrame = payload["X_tr"]
    y_all: np.ndarray = payload["y"]
    X_te: pd.DataFrame = payload["X_te"]
    folds: list[tuple[np.ndarray, np.ndarray]] = payload["folds"]
    work_dir = Path(work_dir_str)
    offload_dir = work_dir / f"offload_g{gpu_idx}"

    for f_idx, sub_idx, job_seed in jobs:
        t0 = time.time()
        tr_idx, va_idx = folds[f_idx]
        y_fold_tr = y_all[tr_idx]
        sel_local, shift_offset = majority_downsample_indices(y_fold_tr, ctx_rows, job_seed)
        ctx_global_idx = tr_idx[sel_local]

        X_ctx = X_all.iloc[ctx_global_idx]
        y_ctx = y_all[ctx_global_idx]
        X_va = X_all.iloc[va_idx]

        # Self-healing VRAM execution ladder
        configs = [
            (True, 2, 40_000, ctx_rows),
            (False, 1, 60_000, ctx_rows),
            (False, 1, 50_000, min(ctx_rows, 80_000)),
        ]
        p_va: np.ndarray | None = None
        p_te: np.ndarray | None = None

        for attempt, (use_kv, bsz, c_sz, c_rows) in enumerate(configs):
            clf = None
            try:
                if c_rows < len(X_ctx) and attempt > 0:
                    sel2, shift_offset = majority_downsample_indices(y_fold_tr, c_rows, job_seed)
                    ctx_global_idx = tr_idx[sel2]
                    X_ctx = X_all.iloc[ctx_global_idx]
                    y_ctx = y_all[ctx_global_idx]
                clf = build_tabicl_estimator(
                    cls=cls,
                    device_str=device_str,
                    n_estimators=n_est_per_job,
                    batch_size=bsz,
                    kv_cache=use_kv,
                    ckpt_version=ckpt_version,
                    seed=job_seed,
                    offload_dir=offload_dir,
                )
                clf.fit(X_ctx, y_ctx)
                p_va = predict_chunked(clf, X_va, chunk_size=c_sz)
                p_te = predict_chunked(clf, X_te, chunk_size=c_sz)
                if not (np.isfinite(p_va).all() and np.isfinite(p_te).all()):
                    raise RuntimeError("Non-finite probability encountered; retrying without KV/offload")
                break
            except Exception as exc:
                log(f"  [WARN][{stage_tag}][{device_str}] f={f_idx} sub={sub_idx} attempt={attempt} ({exc}); retrying safer config...")
                if clf is not None:
                    del clf
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if attempt == len(configs) - 1:
                    raise
            finally:
                if clf is not None:
                    del clf
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        assert p_va is not None and p_te is not None
        z_va = prob_to_logit(p_va) - shift_offset
        z_te = prob_to_logit(p_te) - shift_offset

        save_npy_atomic(work_dir / f"{stage_tag}_f{f_idx}_s{sub_idx}_va.npy", z_va.astype(np.float32))
        save_npy_atomic(work_dir / f"{stage_tag}_f{f_idx}_s{sub_idx}_te.npy", z_te.astype(np.float32))

        auc_sub = float(roc_auc_score(y_all[va_idx], z_va)) if len(np.unique(y_all[va_idx])) > 1 else float("nan")
        log(
            f"  [{stage_tag}][{device_str}] Fold {f_idx} Sub {sub_idx}: AUC={auc_sub:.6f} "
            f"(ctx={len(X_ctx):,}, pos={int(y_ctx.sum()):,}, shift=-{shift_offset:.3f}) in {time.time()-t0:.1f}s"
        )


def execute_balanced_5fold_stage(
    stage_tag: str,
    data_pkl_path: Path,
    y: np.ndarray,
    n_test: int,
    folds: list[tuple[np.ndarray, np.ndarray]],
    work_dir: Path,
    out_dir: Path,
    ckpt_version: str,
    ctx_rows: int,
    n_est_per_job: int,
    base_seed: int,
    n_gpus: int,
    allow_mock: bool,
) -> tuple[np.ndarray, np.ndarray, float, list[float], float]:
    import multiprocessing as mp

    t_s = time.time()
    # 10 symmetric jobs: 5 folds x 2 independent negative-subsample sub-seeds = exact 5 jobs per GPU!
    all_jobs: list[tuple[int, int, int]] = []
    for f_idx in range(N_OUTER_FOLDS):
        for sub_idx in range(2):
            all_jobs.append((f_idx, sub_idx, int(base_seed + f_idx * 1009 + sub_idx * 17)))

    if n_gpus >= 2:
        # Interleave so both GPUs share Fold 2 cleanly and run 5 jobs each
        jobs_g0 = [all_jobs[0], all_jobs[1], all_jobs[2], all_jobs[3], all_jobs[4]]
        jobs_g1 = [all_jobs[6], all_jobs[7], all_jobs[8], all_jobs[9], all_jobs[5]]
        ctx = mp.get_context("spawn")
        procs = []
        for gi, j_list in [(0, jobs_g0), (1, jobs_g1)]:
            p = ctx.Process(
                target=_gpu_stage_worker,
                args=(gi, j_list, str(data_pkl_path), str(work_dir), stage_tag, ckpt_version, ctx_rows, n_est_per_job, allow_mock, True),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker for {stage_tag} exited with code {p.exitcode}")
    else:
        _gpu_stage_worker(
            0,
            all_jobs,
            str(data_pkl_path),
            str(work_dir),
            stage_tag,
            ckpt_version,
            ctx_rows,
            n_est_per_job,
            allow_mock,
            n_gpus == 1,
        )

    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(n_test, dtype=np.float64)
    fold_aucs: list[float] = []
    for f_idx, (_, va_idx) in enumerate(folds):
        z_va0 = np.load(work_dir / f"{stage_tag}_f{f_idx}_s0_va.npy").astype(np.float64)
        z_va1 = np.load(work_dir / f"{stage_tag}_f{f_idx}_s1_va.npy").astype(np.float64)
        z_te0 = np.load(work_dir / f"{stage_tag}_f{f_idx}_s0_te.npy").astype(np.float64)
        z_te1 = np.load(work_dir / f"{stage_tag}_f{f_idx}_s1_te.npy").astype(np.float64)

        zf_va = 0.5 * (z_va0 + z_va1)
        zf_te = 0.5 * (z_te0 + z_te1)
        oof[va_idx] = zf_va
        test += zf_te / N_OUTER_FOLDS
        f_auc = float(roc_auc_score(y[va_idx], zf_va)) if len(np.unique(y[va_idx])) > 1 else 0.5
        fold_aucs.append(f_auc)

        for p_tmp in [
            work_dir / f"{stage_tag}_f{f_idx}_s0_va.npy",
            work_dir / f"{stage_tag}_f{f_idx}_s1_va.npy",
            work_dir / f"{stage_tag}_f{f_idx}_s0_te.npy",
            work_dir / f"{stage_tag}_f{f_idx}_s1_te.npy",
        ]:
            p_tmp.unlink(missing_ok=True)

    pooled_auc = float(roc_auc_score(y, oof)) if len(np.unique(y)) > 1 else 0.5
    dur = time.time() - t_s
    save_npy_atomic(out_dir / f"{stage_tag}_oof.npy", oof.astype(np.float32))
    save_npy_atomic(out_dir / f"{stage_tag}_test.npy", test.astype(np.float32))
    log(
        f"[{stage_tag}] COMPLETE: Pooled OOF AUC={pooled_auc:.6f} | "
        f"Folds={[round(a, 6) for a in fold_aucs]} | {dur/60:.2f} min"
    )
    return oof, test, pooled_auc, fold_aucs, dur


def persist_master_ensemble(
    out_dir: Path,
    test_ids: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    members: list[dict[str, Any]],
    t_start: float,
) -> dict[str, Any]:
    total_w = sum(m["weight"] for m in members)
    oof_ens = sum((m["weight"] / total_w) * m["oof"] for m in members)
    test_ens = sum((m["weight"] / total_w) * m["test"] for m in members)

    # Save both canonical target filename (`tabpfn35_350k_*`) AND explicit `tabiclv2_bag_*`
    save_npy_atomic(out_dir / "tabpfn35_350k_oof.npy", oof_ens.astype(np.float32))
    save_npy_atomic(out_dir / "tabpfn35_350k_test.npy", test_ens.astype(np.float32))
    save_npy_atomic(out_dir / "tabiclv2_bag_oof.npy", oof_ens.astype(np.float32))
    save_npy_atomic(out_dir / "tabiclv2_bag_test.npy", test_ens.astype(np.float32))

    pd.DataFrame({"id": test_ids, TARGET: logit_to_prob(test_ens)}).to_csv(out_dir / "submission.csv", index=False)

    ens_faucs = [
        float(roc_auc_score(y[va_idx], oof_ens[va_idx])) if len(np.unique(y[va_idx])) > 1 else 0.5
        for _, va_idx in folds
    ]
    ens_auc = float(roc_auc_score(y, oof_ens)) if len(np.unique(y)) > 1 else 0.5
    metrics = {
        "kernel": "tanluu/s6e11-gpu-tabpfn35-v1",
        "architecture": "TabICLv2_and_TabICLv1.1_PriorFitted_InContext_Ensemble",
        "prediction_scale": "calibrated_log_odds_float32",
        "pooled_auc": ens_auc,
        "mean_fold_auc": float(np.mean(ens_faucs)),
        "fold_aucs": ens_faucs,
        "oof_mean": float(np.mean(oof_ens)),
        "oof_std": float(np.std(oof_ens)),
        "test_mean": float(np.mean(test_ens)),
        "test_std": float(np.std(test_ens)),
        "stages_completed": [
            {
                "tag": m["tag"],
                "ckpt": m["ckpt"],
                "ctx_rows": m["ctx_rows"],
                "weight": m["weight"],
                "pooled_auc": m["pooled_auc"],
                "fold_aucs": m["fold_aucs"],
                "duration_sec": m["duration_sec"],
            }
            for m in members
        ],
        "total_runtime_sec": time.time() - t_start,
        "total_runtime_min": (time.time() - t_start) / 60.0,
    }
    save_json_atomic(out_dir / "metrics.json", metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast sub-100MB local smoke test")
    ap.add_argument("--allow-mock-tabpfn", action="store_true", help="Allow mock estimator if tabicl not installed locally")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working")
    ap.add_argument("--max-wall-minutes", type=float, default=75.0)
    args = ap.parse_args()

    t_start = time.time()
    budget_sec = args.max_wall_minutes * 60.0
    out_dir = Path(args.out_dir)
    work_dir = out_dir / "_icl_work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    TabICLCls, is_mock = ensure_tabicl_installed(allow_mock=args.allow_mock_tabpfn)
    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for gi in range(n_gpus):
        log(f"Detected GPU {gi}: {torch.cuda.get_device_name(gi)}")

    ckpt_v2 = "tabicl-classifier-v2-20260212.ckpt"
    ckpt_v11 = "tabicl-classifier-v1.1-20250506.ckpt"
    prewarm_checkpoint(TabICLCls, is_mock, ckpt_v2)

    train_csv, test_csv = discover_csvs(smoke=args.smoke)
    nrows_tr = 500 if args.smoke else None
    nrows_te = 160 if args.smoke else None

    log(f"Loading raw frames: train={train_csv} (nrows={nrows_tr}), test={test_csv} (nrows={nrows_te})...")
    raw_tr = pd.read_csv(train_csv, index_col="id", nrows=nrows_tr)
    raw_te = pd.read_csv(test_csv, index_col="id", nrows=nrows_te)
    y = raw_tr.pop(TARGET).to_numpy(dtype=np.int8)
    test_ids = raw_te.index.to_numpy()

    if not args.smoke:
        assert len(raw_tr) == 699_960 and len(raw_te) == 299_984 and int(y.sum()) == 11_689

    tr_clean, te_clean = sanitize_raw_frames(raw_tr, raw_te)
    del raw_tr, raw_te
    gc.collect()

    folds = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=CANONICAL_SPLIT_SEED).split(np.zeros(len(y)), y))
    raw_pkl = work_dir / "raw_payload.pkl"
    pd.to_pickle({"X_tr": tr_clean, "y": y, "X_te": te_clean, "folds": folds}, raw_pkl)

    n_est_job = 2 if args.smoke else 4  # 2 sub-seeds x 4 estimators = 8 estimators/fold per stage!
    ctx_s0 = 320 if args.smoke else 100_000
    ctx_s1 = 360 if args.smoke else 140_000

    members: list[dict[str, Any]] = []

    # --- Stage 1: TabICLv2 Raw 100k (Seed 42, 100% of 9,351 fold frauds kept!) ---
    oof0, te0, auc0, faucs0, dur0 = execute_balanced_5fold_stage(
        stage_tag="tabiclv2_100k_s0",
        data_pkl_path=raw_pkl,
        y=y,
        n_test=len(test_ids),
        folds=folds,
        work_dir=work_dir,
        out_dir=out_dir,
        ckpt_version=ckpt_v2,
        ctx_rows=ctx_s0,
        n_est_per_job=n_est_job,
        base_seed=42,
        n_gpus=n_gpus,
        allow_mock=args.allow_mock_tabpfn,
    )
    members.append(
        {
            "tag": "tabiclv2_100k_s0",
            "ckpt": ckpt_v2,
            "ctx_rows": ctx_s0,
            "weight": 1.0,
            "oof": oof0,
            "test": te0,
            "pooled_auc": auc0,
            "fold_aucs": faucs0,
            "duration_sec": dur0,
        }
    )
    persist_master_ensemble(out_dir, test_ids, y, folds, members, t_start)

    # --- Stage 2: TabICLv2 Raw 140k (Independent Negative Seed 20261125) ---
    if args.smoke or ((time.time() - t_start) + 1.35 * dur0 <= budget_sec):
        oof1, te1, auc1, faucs1, dur1 = execute_balanced_5fold_stage(
            stage_tag="tabiclv2_140k_s1",
            data_pkl_path=raw_pkl,
            y=y,
            n_test=len(test_ids),
            folds=folds,
            work_dir=work_dir,
            out_dir=out_dir,
            ckpt_version=ckpt_v2,
            ctx_rows=ctx_s1,
            n_est_per_job=n_est_job,
            base_seed=20261125,
            n_gpus=n_gpus,
            allow_mock=args.allow_mock_tabpfn,
        )
        # Also save pure-raw 2-seed bagged pair
        save_npy_atomic(out_dir / "tabiclv2_raw_bag_oof.npy", (0.5 * (oof0 + oof1)).astype(np.float32))
        save_npy_atomic(out_dir / "tabiclv2_raw_bag_test.npy", (0.5 * (te0 + te1)).astype(np.float32))
        members.append(
            {
                "tag": "tabiclv2_140k_s1",
                "ckpt": ckpt_v2,
                "ctx_rows": ctx_s1,
                "weight": 1.0,
                "oof": oof1,
                "test": te1,
                "pooled_auc": auc1,
                "fold_aucs": faucs1,
                "duration_sec": dur1,
            }
        )
        persist_master_ensemble(out_dir, test_ids, y, folds, members, t_start)

    # --- Stage 3: TabICLv2 Unsupervised FE (Zero-TE String-Len + Cents + KCNT Rarity, 100k ctx) ---
    if args.smoke or ((time.time() - t_start) + 1.25 * dur0 <= budget_sec):
        log("Building zero-TE unsupervised String/Digit/KCNT-Rarity frame for Stage 3...")
        tr_fe, te_fe = build_unsupervised_fe_frames(train_csv, test_csv, tr_clean, te_clean, nrows_tr, nrows_te)
        fe_pkl = work_dir / "fe_payload.pkl"
        pd.to_pickle({"X_tr": tr_fe, "y": y, "X_te": te_fe, "folds": folds}, fe_pkl)
        del tr_fe, te_fe
        gc.collect()

        oof2, te2, auc2, faucs2, dur2 = execute_balanced_5fold_stage(
            stage_tag="tabiclv2_fe_100k",
            data_pkl_path=fe_pkl,
            y=y,
            n_test=len(test_ids),
            folds=folds,
            work_dir=work_dir,
            out_dir=out_dir,
            ckpt_version=ckpt_v2,
            ctx_rows=ctx_s0,
            n_est_per_job=n_est_job,
            base_seed=77777,
            n_gpus=n_gpus,
            allow_mock=args.allow_mock_tabpfn,
        )
        fe_pkl.unlink(missing_ok=True)
        members.append(
            {
                "tag": "tabiclv2_fe_100k",
                "ckpt": ckpt_v2,
                "ctx_rows": ctx_s0,
                "weight": 1.0,
                "oof": oof2,
                "test": te2,
                "pooled_auc": auc2,
                "fold_aucs": faucs2,
                "duration_sec": dur2,
            }
        )
        persist_master_ensemble(out_dir, test_ids, y, folds, members, t_start)

    # --- Stage 4: TabICLv1.1 Distinct Prior Checkpoint (100k ctx, if budget permits) ---
    if not args.smoke and ((time.time() - t_start) + 1.15 * dur0 <= budget_sec):
        try:
            prewarm_checkpoint(TabICLCls, is_mock, ckpt_v11)
            oof3, te3, auc3, faucs3, dur3 = execute_balanced_5fold_stage(
                stage_tag="tabiclv11_100k",
                data_pkl_path=raw_pkl,
                y=y,
                n_test=len(test_ids),
                folds=folds,
                work_dir=work_dir,
                out_dir=out_dir,
                ckpt_version=ckpt_v11,
                ctx_rows=ctx_s0,
                n_est_per_job=n_est_job,
                base_seed=99991,
                n_gpus=n_gpus,
                allow_mock=args.allow_mock_tabpfn,
            )
            members.append(
                {
                    "tag": "tabiclv11_100k",
                    "ckpt": ckpt_v11,
                    "ctx_rows": ctx_s0,
                    "weight": 0.6,
                    "oof": oof3,
                    "test": te3,
                    "pooled_auc": auc3,
                    "fold_aucs": faucs3,
                    "duration_sec": dur3,
                }
            )
        except Exception as exc:
            log(f"[WARN] Optional Stage 4 TabICLv1.1 skipped cleanly: {exc}")

    raw_pkl.unlink(missing_ok=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    final_metrics = persist_master_ensemble(out_dir, test_ids, y, folds, members, t_start)
    log(
        f"ALL DONE! Final Ensemble Pooled OOF AUC = {final_metrics['pooled_auc']:.6f} "
        f"({len(members)} stages) in {final_metrics['total_runtime_min']:.2f} min."
    )


if __name__ == "__main__":
    main()
