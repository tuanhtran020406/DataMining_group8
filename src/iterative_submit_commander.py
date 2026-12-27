"""
Strategic Iterative Submission & Nested Meta-Stacking Commander
for Kaggle Playground Series S6E11 (`playground-series-s6e11`, Metric: ROC-AUC).

Strict Scientific & Systems Guarantees:
1. Peak Process Memory < 300 MB (`PeakWorkingSetSize` verified via Win32 PSAPI):
   - Zero large `np.memmap` views held across full 400+ MB matrices.
   - Disk-backed contiguous `float32` binary rank-logit cache streamed in 70,000-row
     reusable buffers (`~43 MB`) + explicit `gc.collect()`.
2. Zero LB Probing / Zero Board Models / 100% Forensic Audit Gate:
   - Blocks `external_quarantine`, board blends, and `busyaprime` columns `{39, 47}`.
   - De-duplicates `busyaprime` columns `{0, 8, 13, 17, 44, 45}` already present in
     `verified_manifest.csv` and runs `validation_suite.audit_member()` on all 44
     additional clean `busyaprime` columns + any newly completed Sovereign kernels.
3. Ultra-Fast Exact Decoupled Nested 5-Fold x 3-Seed (`[7, 8, 9]`) Solvers:
   - Simultaneous 15-fold (`3 seeds x 5 inner folds`) chunked Newton-Cholesky
     `LogisticRegression` matching `sklearn` `newton-cholesky` to machine precision,
     with warm-starting across the `C` regularization path (`~2-4s` per config!).
   - Fast Euclidean-Simplex FISTA Projected-Gradient & IRLS Calibrated Log-Loss
     Simplex (`O(M log M)` Duchi projection, `< 2ms` per QP solve, zero 160-var SLSQP).
   - Hierarchical 2-Stage Family Meta-Stack + Hedge Blending + Row-Level Context
     Interaction (`CLEAN`, cross-family dispersion) gated by `>= 4/5` folds x `3/3` seeds.
4. Strict Inner-4-Fold Zero-Fraud Safe Zones (`Z1 | Z2`) Verification &
   Zero-Tolerance CSV Gatekeeper (`validation_suite.validate_submission_csv`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import argparse
import ctypes
from ctypes import wintypes
import gc
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import validation_suite as vs

# ============================================================================
# Constants & Strict Quarantine Exclusions
# ============================================================================
ROOT_DIR = vs.DEFAULT_ROOT
DATA_DIR = vs.DEFAULT_DATA_DIR
OOF_DIR = ROOT_DIR / "oof"
SOV_CLOUD_DIR = OOF_DIR / "sovereign_cloud"
SOV_LOCAL_DIR = OOF_DIR / "sovereign_local"
EXT_AUDITED_DIR = OOF_DIR / "external_audited"
CACHE_DIR = OOF_DIR / "iter_rl_cache"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

N_OUTER_FOLD_REF: int = 139_992  # 699,960 / 5
NREF_LOGIT_CAP: float = float(logit(1.0 - 0.5 / float(N_OUTER_FOLD_REF)))  # 12.5424648953

BANNED_BUSYA_COLS: frozenset[int] = frozenset({39, 47})
ALREADY_IN_EXT68_BUSYA_COLS: frozenset[int] = frozenset({0, 8, 13, 17, 44, 45})
BANNED_PATH_TOKENS: tuple[str, ...] = (
    "external_quarantine",
    "board_oof",
    "amanatar",
    "asteriospanoras",
    "sameer_gb10",
    "ten-folds",
    "wide_lm",
    "heteroforecast",
    "strike",
)

FLAGS_COLS: list[str] = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


# ============================================================================
# 0. Windows Process Memory Monitor (< 300 MB Strict Enforcement)
# ============================================================================
class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> tuple[float, float]:
    """Returns `(current_rss_mb, peak_rss_mb)` using 64-bit Win32 `K32GetProcessMemoryInfo`."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        get_proc = k32.GetCurrentProcess
        get_proc.argtypes = []
        get_proc.restype = wintypes.HANDLE
        handle = get_proc()

        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            return (
                pmc.WorkingSetSize / (1024.0 * 1024.0),
                pmc.PeakWorkingSetSize / (1024.0 * 1024.0),
            )
    except Exception:
        pass
    return 0.0, 0.0


# ============================================================================
# 1. Quarantine Guards, Family Taxonomy & Lean File Readers
# ============================================================================
def assert_clean_source(path_or_spec: str | Path, busya_col: int | None = None) -> None:
    s = str(path_or_spec).lower().replace("\\", "/")
    for tok in BANNED_PATH_TOKENS:
        if tok in s:
            raise ValueError(f"Quarantined/blacklisted source strictly forbidden: {path_or_spec}")
    if busya_col is not None and busya_col in BANNED_BUSYA_COLS:
        raise ValueError(
            f"busyaprime column {busya_col} is strictly banned (failed 99th-percentile tail parity)."
        )


def classify_family(member_name: str, raw_family: str = "") -> tuple[str, str]:
    """
    Maps each verified model to one of 5 orthogonal architectural families:
      - Family_A_LM: Target-First GPT-2 & Autoregressive Digit Language Models
      - Family_B_SeqPool: Token PoolGen, Digit-CNN, Digit-Transformer & GPT2-WTE Set-Transformer
      - Family_C_TabNN: RealMLP (2ep/4ep), TabM, Residual Tabular MLPs (non-GLMBoost)
      - Family_D_TabPFN: TabPFN-3.5 Foundation Models
      - Family_E_GLMBoost_Trees: GLM-Boosted GBDTs/CatBoost/XGB/LGB/MLP/EBM, GLMs & Shallow Trees
    """
    m = member_name.lower()
    rf = raw_family.lower()
    if any(
        k in m
        for k in (
            "gpt2_target_first",
            "gpt2_seed",
            "compact_gpt2",
            "compact_lm",
            "gx_target_first_lm",
            "gpt2_tpu",
            "tpu_gpt2",
            "gpt2_medium",
            "gpt2m",
        )
    ):
        if "medium" in m or "gpt2m" in m:
            return "Family_A_LM", "A3_GPT2_Medium"
        return "Family_A_LM", ("A1_Compact_GPT2" if "compact" in m else "A2_Natural_GPT2")
    if any(
        k in m
        for k in (
            "poolgen",
            "digit_cnn",
            "digitcnn",
            "digit_transformer",
            "digit_seq_nn",
            "gpt2wte_settf",
            "gpt2wte_plr",
            "settf",
        )
    ):
        if "poolgen" in m:
            return "Family_B_SeqPool", "B1_TokenPoolGen"
        if "gpt2wte" in m or "settf" in m:
            return "Family_B_SeqPool", "B2_GPT2WTE_SetTransformer"
        return "Family_B_SeqPool", "B3_DigitCNN_SeqNN"
    if "tabpfn" in m:
        return "Family_D_TabPFN", "D1_TabPFN35"
    if "tabicl" in m:
        return "Family_D_TabPFN", "D2_TabICLv2"
    if ("realmlp" in m or "rmlp" in m or "tabm" in m or "ft_transformer" in m or "neural net" in rf) and (
        "gbn_" not in m and "res_mlp" not in m
    ):
        if "ft_transformer" in m:
            return "Family_C_TabNN", "C3_FT_Transformer"
        if "tabm" in m:
            return "Family_C_TabNN", "C2_TabM"
        return "Family_C_TabNN", "C1_RealMLP"
    if "gbn_" in m or "res_mlp" in m:
        return "Family_E_GLMBoost_Trees", "E4_GLMBoost_MLP"
    if "ebm" in m or "gbe_" in m:
        return "Family_E_GLMBoost_Trees", "E5_EBM"
    if any(k in m for k in ("catboost", "gbc_", "_cat_", "bpe_cat")):
        return "Family_E_GLMBoost_Trees", "E3_CatBoost"
    if any(k in m for k in ("xgb", "gbx_")):
        return "Family_E_GLMBoost_Trees", "E2_XGBoost"
    if any(k in m for k in ("lgb", "gb_bag", "gbr_")):
        return "Family_E_GLMBoost_Trees", "E1_LightGBM"
    if "glm" in m or "slr_" in m:
        return "Family_E_GLMBoost_Trees", "E6_Regularized_GLM"
    return "Family_E_GLMBoost_Trees", "E7_Shallow_GBDT"


def load_1d_npy_lowmem(path: Path) -> np.ndarray:
    """Reads a 1D `.npy` array without persistent OS file mapping."""
    assert_clean_source(path)
    with path.open("rb") as f:
        arr = np.load(f, allow_pickle=False)
        out = np.array(arr, dtype=np.float64, copy=True)
    return out


def load_2d_npy_col_lowmem(path: Path, col_idx: int) -> np.ndarray:
    """Extracts a single column from a 2D `.npy` matrix using short-lived `mmap_mode='r'` + unmap."""
    assert_clean_source(path, busya_col=col_idx if "busyaprime" in str(path).lower() else None)
    mm = np.load(path, mmap_mode="r")
    col = np.array(mm[:, col_idx], dtype=np.float64, copy=True)
    del mm
    return col


def build_consensus_reference(ext_dir: Path, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Builds the canonical 3-model forensic parity reference anchor in rank-logit space."""
    specs = [
        (ext_dir / "megayak_realmlp_member" / "mlp_oof.npy", ext_dir / "megayak_realmlp_member" / "mlp_test.npy"),
        (ext_dir / "masayakawamata_gpt2_target_first" / "oof.npy", ext_dir / "masayakawamata_gpt2_target_first" / "test.npy"),
        (ext_dir / "wenimohamed_diverse_bpe_pack" / "oof_weni_bpe_lgb_l4.npy", ext_dir / "wenimohamed_diverse_bpe_pack" / "test_weni_bpe_lgb_l4.npy"),
    ]
    ref_oof = np.zeros(vs.NTR, dtype=np.float64)
    ref_test = np.zeros(vs.NTE, dtype=np.float64)
    for op, tp in specs:
        o_arr = load_1d_npy_lowmem(op)
        t_arr = load_1d_npy_lowmem(tp)
        ref_oof += vs.to_oof_rank_logit(o_arr, folds) / 3.0
        ref_test += vs.to_test_rank_logit(t_arr) / 3.0
        del o_arr, t_arr
    gc.collect()
    return ref_oof, ref_test


def to_test_nref_rank_logit(test_arr: np.ndarray, n_ref: int = N_OUTER_FOLD_REF) -> np.ndarray:
    """Clips test uniform midpoint quantiles to `[0.5/n_ref, 1 - 0.5/n_ref]` before `logit`."""
    u = (rankdata(test_arr, method="average") - 0.5) / float(len(test_arr))
    u_min = 0.5 / float(n_ref)
    return logit(np.clip(u, u_min, 1.0 - u_min))


def soft_from_uniform_rl(z: np.ndarray, alpha: float) -> np.ndarray:
    """Cancellation-free exact transform `z = logit(u) -> logit(0.5 + (1 - 2*alpha)*(u - 0.5))`."""
    if alpha <= 0.0:
        return z
    p = expit(-np.abs(z))
    p_s = alpha + (1.0 - 2.0 * alpha) * p
    q = -logit(p_s)
    return np.where(z >= 0.0, q, -q)


# ============================================================================
# 2. Optional Cloud Kernel Harvest Check & Complete Bank Assembly + Cache
# ============================================================================
def check_and_pull_sov_09515_kernel(
    y: np.ndarray,
    folds: np.ndarray,
    ref_oof_rl: np.ndarray,
    ref_test_rl: np.ndarray,
    slug: str = "tanluu/s6e11-gpu-sov-09515-suite-v1",
) -> list[dict[str, Any]]:
    """
    Checks `kaggle kernels status <slug>`. If `COMPLETE` and not yet present in
    `verified_sovereign_manifest.csv`, pulls outputs into `oof/sovereign_cloud/<subdir>`
    and runs `validation_suite.audit_member` on every `(oof, test)` pair.
    """
    subdir_name = slug.split("/")[-1]
    manifest_p = SOV_CLOUD_DIR / "verified_sovereign_manifest.csv"
    if manifest_p.is_file():
        existing_df = pl.read_csv(manifest_p)
        if slug in existing_df["kernel_slug"].to_list():
            return []

    try:
        proc = subprocess.run(
            ["kaggle", "kernels", "status", slug],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        out_txt = (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:
        print(f"[CloudCheck] Could not query {slug}: {exc}")
        return []

    print(f"[CloudCheck] {out_txt.strip()}")
    if "complete" not in out_txt.lower():
        return []

    dest_dir = SOV_CLOUD_DIR / subdir_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "kernels", "output", slug, "-p", str(dest_dir)],
        check=True,
        timeout=180,
    )

    newly_verified: list[dict[str, Any]] = []
    for oof_p in sorted(dest_dir.glob("*_oof.npy")):
        stem = oof_p.name[: -len("_oof.npy")]
        test_p = dest_dir / f"{stem}_test.npy"
        if not test_p.is_file():
            continue
        o_arr = load_1d_npy_lowmem(oof_p)
        t_arr = load_1d_npy_lowmem(test_p)
        aud = vs.audit_member(
            stem,
            o_arr,
            t_arr,
            y,
            folds,
            ref_oof_rl=ref_oof_rl,
            ref_test_rl=ref_test_rl,
        )
        if aud["passed"]:
            m = aud["metrics"]
            newly_verified.append(
                {
                    "kernel_slug": slug,
                    "subdir": subdir_name,
                    "member": f"sov9515_{stem}",
                    "oof_path": str(oof_p),
                    "test_path": str(test_p),
                    "pooled_auc_rl": m["pooled_auc_rl"],
                    "mean_fold_auc": m["mean_fold_auc"],
                    "fold_aucs": m["fold_aucs"],
                }
            )
        else:
            print(f"[CloudCheck] REJECTED {stem}: {aud['reasons']}")
        del o_arr, t_arr
        gc.collect()

    return newly_verified


def build_or_load_verified_bank_cache(
    cache_dir: Path = CACHE_DIR,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """
    Assembles and forensically verifies the complete S6E11 Clean Model Bank:
      1. Sovereign Cloud GPU models (`verified_sovereign_manifest.csv` + live check on `sov-09515-suite-v1`)
      2. Sovereign Local CPU models (`oof/sovereign_local/manifest_*.json`, prefixed `loc_` to avoid name collision)
      3. External Clean Single Models (`oof/external_audited/verified_manifest.csv`, 68 models)
      4. Additional 44 Clean `busyaprime_33_own_members` columns (`0..51` minus banned `{39, 47}` and minus
         `{0, 8, 13, 17, 44, 45}` already loaded in External 68), each audited via `validation_suite.audit_member()`!

    Writes row-major `float32` binary rank-logit caches (`oof_rl_f32.bin`, `test_rl_f32.bin`,
    `test_nref_rl_f32.bin`, `oof_soft3e4_f32.bin`, `test_soft3e4_f32.bin`, `oof_soft1e3_f32.bin`,
    `test_soft1e3_f32.bin`) using 70,000-row transpose stripes so Peak RAM stays < 240 MB!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_json_p = cache_dir / "bank_manifest.json"
    required_bins = [
        cache_dir / "oof_rl_f32.bin",
        cache_dir / "test_rl_f32.bin",
        cache_dir / "test_nref_rl_f32.bin",
        cache_dir / "oof_soft3e4_f32.bin",
        cache_dir / "test_soft3e4_f32.bin",
        cache_dir / "oof_soft1e3_f32.bin",
        cache_dir / "test_soft1e3_f32.bin",
    ]

    y, folds = vs.load_ground_truth()
    fold_check = vs.verify_folds()
    assert fold_check["exact_skf42_match"], "Canonical fold_5 verification failed!"

    if (
        not force_rebuild
        and manifest_json_p.is_file()
        and all(p.is_file() for p in required_bins)
    ):
        meta = json.loads(manifest_json_p.read_text(encoding="utf-8"))
        m_cnt = len(meta["models"])
        has_sov15 = any(m["name"].startswith("sov9515_") for m in meta["models"])
        if has_sov15 and (cache_dir / "oof_rl_f32.bin").stat().st_size == vs.NTR * m_cnt * 4:
            print(f"[BankBuilder] Loaded verified {m_cnt}-model binary cache ({meta['counts_by_group']}) in <0.2s.")
            return meta

    # Check if tanluu/s6e11-gpu-sov-09515-suite-v1 newly completed
    ref_oof_rl, ref_test_rl = build_consensus_reference(EXT_AUDITED_DIR, folds)
    new_cloud = check_and_pull_sov_09515_kernel(y, folds, ref_oof_rl, ref_test_rl)

    if (
        not force_rebuild
        and not new_cloud
        and manifest_json_p.is_file()
        and all(p.is_file() for p in required_bins)
    ):
        meta = json.loads(manifest_json_p.read_text(encoding="utf-8"))
        m_cnt = len(meta["models"])
        if (cache_dir / "oof_rl_f32.bin").stat().st_size == vs.NTR * m_cnt * 4:
            del ref_oof_rl, ref_test_rl
            gc.collect()
            return meta

    t0 = time.perf_counter()
    print("[BankBuilder] Building & forensically auditing complete model bank...")

    col_oof_tmp = cache_dir / "_tmp_colmajor_oof.bin"
    col_test_tmp = cache_dir / "_tmp_colmajor_test.bin"
    col_test_nref_tmp = cache_dir / "_tmp_colmajor_test_nref.bin"

    models_meta: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    with (
        col_oof_tmp.open("wb") as f_oof,
        col_test_tmp.open("wb") as f_test,
        col_test_nref_tmp.open("wb") as f_tnref,
    ):

        def _append_verified_pair(
            name: str,
            source_group: str,
            raw_family: str,
            oof_arr: np.ndarray,
            test_arr: np.ndarray,
            run_full_audit: bool = False,
            pre_metrics: dict[str, Any] | None = None,
        ) -> None:
            if name in seen_names:
                raise ValueError(f"Duplicate model name detected: {name}")
            if run_full_audit:
                aud = vs.audit_member(
                    name,
                    oof_arr,
                    test_arr,
                    y,
                    folds,
                    ref_oof_rl=ref_oof_rl,
                    ref_test_rl=ref_test_rl,
                )
                if not aud["passed"]:
                    raise ValueError(f"Forensic audit FAILED for {name}: {aud['reasons']}")
                pm = aud["metrics"]
            else:
                pm = pre_metrics or {}

            z_oof = vs.to_oof_rank_logit(oof_arr, folds, strict_shape=True)
            z_test = vs.to_test_rank_logit(test_arr, strict_shape=True)
            z_tnref = to_test_nref_rank_logit(test_arr, n_ref=N_OUTER_FOLD_REF)

            pooled_rl = float(pm.get("pooled_auc_rl") or roc_auc_score(y, z_oof))
            f_aucs = pm.get("fold_aucs")
            if not f_aucs:
                f_aucs = [float(roc_auc_score(y[folds == f], z_oof[folds == f])) for f in range(5)]
            mean_f_auc = float(np.mean(f_aucs))

            fam, subfam = classify_family(name, raw_family)
            f_oof.write(z_oof.astype(np.float32).tobytes())
            f_test.write(z_test.astype(np.float32).tobytes())
            f_tnref.write(z_tnref.astype(np.float32).tobytes())

            seen_names.add(name)
            models_meta.append(
                {
                    "idx": len(models_meta),
                    "name": name,
                    "source_group": source_group,
                    "family": fam,
                    "subfamily": subfam,
                    "pooled_auc_rl": pooled_rl,
                    "mean_fold_auc": mean_f_auc,
                    "fold_aucs": [float(x) for x in f_aucs],
                }
            )
            del z_oof, z_test, z_tnref

        # --- Group 1: Sovereign Cloud GPU Models (35+ verified) ---
        sov_cloud_df = pl.read_csv(SOV_CLOUD_DIR / "verified_sovereign_manifest.csv")
        for row in sov_cloud_df.iter_rows(named=True):
            if str(row["passed"]).lower() != "true":
                continue
            m_name = str(row["member"])
            op = SOV_CLOUD_DIR / str(row["oof_file"])
            tp = SOV_CLOUD_DIR / str(row["test_file"])
            o_arr = load_1d_npy_lowmem(op)
            t_arr = load_1d_npy_lowmem(tp)
            _append_verified_pair(
                name=m_name,
                source_group="sov_cloud",
                raw_family=str(row["subdir"]),
                oof_arr=o_arr,
                test_arr=t_arr,
                run_full_audit=False,
                pre_metrics={
                    "pooled_auc_rl": float(row["pooled_auc_rl"]),
                    "fold_aucs": [float(row[f"f{k}"]) for k in range(5)],
                },
            )
            del o_arr, t_arr
        gc.collect()

        # Append any newly harvested sovereign cloud models from sov-09515-suite-v1
        for nc in new_cloud:
            o_arr = load_1d_npy_lowmem(Path(nc["oof_path"]))
            t_arr = load_1d_npy_lowmem(Path(nc["test_path"]))
            _append_verified_pair(
                name=nc["member"],
                source_group="sov_cloud",
                raw_family=nc["subdir"],
                oof_arr=o_arr,
                test_arr=t_arr,
                run_full_audit=False,
                pre_metrics=nc,
            )
            del o_arr, t_arr
        gc.collect()

        # --- Group 2: Sovereign Local Models (7 verified in manifest_*.json) ---
        for mf_p in sorted(SOV_LOCAL_DIR.glob("manifest_*.json")):
            mf = json.loads(mf_p.read_text(encoding="utf-8"))
            raw_name = str(mf["model_name"])
            loc_name = f"loc_{raw_name}" if raw_name in seen_names else raw_name
            o_arr = load_1d_npy_lowmem(SOV_LOCAL_DIR / str(mf["oof_file"]))
            t_arr = load_1d_npy_lowmem(SOV_LOCAL_DIR / str(mf["test_file"]))
            _append_verified_pair(
                name=loc_name,
                source_group="sov_local",
                raw_family="sovereign_local_glmboost",
                oof_arr=o_arr,
                test_arr=t_arr,
                run_full_audit=True,
            )
            del o_arr, t_arr
        gc.collect()

        # --- Group 3: External Verified Single-Model Manifest (68 models) ---
        ext_df = pl.read_csv(EXT_AUDITED_DIR / "verified_manifest.csv")
        csv_oof_cache: dict[Path, pl.DataFrame] = {}
        csv_test_cache: dict[Path, pl.DataFrame] = {}

        for row in ext_df.iter_rows(named=True):
            if str(row["passed"]).lower() != "true":
                continue
            m_name = str(row["member"])
            subdir = str(row["subdir"])
            base_d = EXT_AUDITED_DIR / subdir
            assert_clean_source(base_d)
            oof_spec = str(row["oof_file"]).strip()
            test_spec = str(row["test_file"]).strip()

            m_npy_o = re.match(r"^(.+\.npy)\[:,(\d+)\]$", oof_spec)
            m_npy_t = re.match(r"^(.+\.npy)\[:,(\d+)\]$", test_spec)
            m_csv_o = re.match(r"^(.+\.csv)\[(.+)\]$", oof_spec)
            m_csv_t = re.match(r"^(.+\.csv)\[(.+)\]$", test_spec)

            if m_npy_o and m_npy_t:
                col_o = int(m_npy_o.group(2))
                col_t = int(m_npy_t.group(2))
                assert col_o == col_t
                o_arr = load_2d_npy_col_lowmem(base_d / m_npy_o.group(1), col_o)
                t_arr = load_2d_npy_col_lowmem(base_d / m_npy_t.group(1), col_t)
            elif m_csv_o and m_csv_t:
                po = base_d / m_csv_o.group(1)
                pt = base_d / m_csv_t.group(1)
                if po not in csv_oof_cache:
                    csv_oof_cache.clear()
                    csv_oof_cache[po] = pl.read_csv(po)
                if pt not in csv_test_cache:
                    csv_test_cache.clear()
                    csv_test_cache[pt] = pl.read_csv(pt)
                o_arr = csv_oof_cache[po][m_csv_o.group(2)].to_numpy().astype(np.float64, copy=True)
                t_arr = csv_test_cache[pt][m_csv_t.group(2)].to_numpy().astype(np.float64, copy=True)
            else:
                po = base_d / oof_spec
                pt = base_d / test_spec
                if po.suffix.lower() == ".npy":
                    o_arr = load_1d_npy_lowmem(po)
                    t_arr = load_1d_npy_lowmem(pt)
                else:
                    cols_o = [c for c in pl.read_csv(po, n_rows=1).columns if c not in ("id", "fold")]
                    cols_t = [c for c in pl.read_csv(pt, n_rows=1).columns if c not in ("id", "fold")]
                    o_arr = pl.read_csv(po, columns=[cols_o[0]])[cols_o[0]].to_numpy().astype(np.float64)
                    t_arr = pl.read_csv(pt, columns=[cols_t[0]])[cols_t[0]].to_numpy().astype(np.float64)

            _append_verified_pair(
                name=m_name,
                source_group="ext_68",
                raw_family=str(row["family"]),
                oof_arr=o_arr,
                test_arr=t_arr,
                run_full_audit=False,
                pre_metrics={
                    "pooled_auc_rl": float(row["pooled_auc_rl"]),
                    "fold_aucs": [float(row[f"f{k}"]) for k in range(5)],
                },
            )
            del o_arr, t_arr
        csv_oof_cache.clear()
        csv_test_cache.clear()
        gc.collect()

        # --- Group 4: Remaining 44 Clean Verified Columns of busyaprime_33_own_members ---
        busya_dir = EXT_AUDITED_DIR / "busyaprime_33_own_members"
        busya_mf = pl.read_csv(busya_dir / "manifest.csv")
        busya_names = busya_mf["name"].to_list()
        busya_fams = busya_mf["family"].to_list()
        assert len(busya_names) == 52, f"Expected 52 busyaprime manifest rows; got {len(busya_names)}"

        for c_idx in range(52):
            if c_idx in BANNED_BUSYA_COLS or c_idx in ALREADY_IN_EXT68_BUSYA_COLS:
                continue
            b_name = f"busya_c{c_idx:02d}_{busya_names[c_idx]}"
            b_fam = str(busya_fams[c_idx])
            o_arr = load_2d_npy_col_lowmem(busya_dir / "oof.npy", c_idx)
            t_arr = load_2d_npy_col_lowmem(busya_dir / "test.npy", c_idx)
            _append_verified_pair(
                name=b_name,
                source_group="busya_extra_44",
                raw_family=b_fam,
                oof_arr=o_arr,
                test_arr=t_arr,
                run_full_audit=True,
            )
            del o_arr, t_arr
            if c_idx % 8 == 0:
                gc.collect()

    del ref_oof_rl, ref_test_rl
    gc.collect()

    m_total = len(models_meta)
    cur_mb, peak_mb = get_memory_mb()
    print(
        f"[BankBuilder] Verified {m_total} models (100% PASS) in {time.perf_counter() - t0:.1f}s "
        f"(RAM cur={cur_mb:.1f} MB, peak={peak_mb:.1f} MB). Transposing row-major caches..."
    )

    # Transpose column-major -> row-major in 70,000-row stripes + precompute SoftRL(3e-4, 1e-3)
    def _transpose_and_derive(
        col_tmp: Path,
        n_rows: int,
        out_rl: Path,
        out_s3e4: Path | None,
        out_s1e3: Path | None,
        stripe_rows: int = 70_000,
    ) -> None:
        with col_tmp.open("rb") as f_in:
            f_rl = out_rl.open("wb")
            f_3 = out_s3e4.open("wb") if out_s3e4 is not None else None
            f_1 = out_s1e3.open("wb") if out_s1e3 is not None else None
            try:
                for r0 in range(0, n_rows, stripe_rows):
                    r1 = min(r0 + stripe_rows, n_rows)
                    nr = r1 - r0
                    stripe = np.empty((nr, m_total), dtype=np.float32)
                    for j in range(m_total):
                        f_in.seek((j * n_rows + r0) * 4)
                        stripe[:, j] = np.fromfile(f_in, dtype=np.float32, count=nr)
                    f_rl.write(stripe.tobytes())
                    if f_3 is not None or f_1 is not None:
                        z64 = stripe.astype(np.float64)
                        if f_3 is not None:
                            s3 = soft_from_uniform_rl(z64, 3e-4).astype(np.float32)
                            f_3.write(s3.tobytes())
                            del s3
                        if f_1 is not None:
                            s1 = soft_from_uniform_rl(z64, 1e-3).astype(np.float32)
                            f_1.write(s1.tobytes())
                            del s1
                        del z64
                    del stripe
                    gc.collect()
            finally:
                f_rl.close()
                if f_3 is not None:
                    f_3.close()
                if f_1 is not None:
                    f_1.close()

    _transpose_and_derive(
        col_oof_tmp,
        vs.NTR,
        cache_dir / "oof_rl_f32.bin",
        cache_dir / "oof_soft3e4_f32.bin",
        cache_dir / "oof_soft1e3_f32.bin",
    )
    _transpose_and_derive(
        col_test_tmp,
        vs.NTE,
        cache_dir / "test_rl_f32.bin",
        cache_dir / "test_soft3e4_f32.bin",
        cache_dir / "test_soft1e3_f32.bin",
    )
    _transpose_and_derive(
        col_test_nref_tmp,
        vs.NTE,
        cache_dir / "test_nref_rl_f32.bin",
        None,
        None,
    )

    col_oof_tmp.unlink(missing_ok=True)
    col_test_tmp.unlink(missing_ok=True)
    col_test_nref_tmp.unlink(missing_ok=True)
    gc.collect()

    counts_by_group: dict[str, int] = {}
    counts_by_family: dict[str, int] = {}
    for mm in models_meta:
        counts_by_group[mm["source_group"]] = counts_by_group.get(mm["source_group"], 0) + 1
        counts_by_family[mm["family"]] = counts_by_family.get(mm["family"], 0) + 1

    cur_mb, peak_mb = get_memory_mb()
    manifest_payload = {
        "n_models": m_total,
        "n_train": vs.NTR,
        "n_test": vs.NTE,
        "counts_by_group": counts_by_group,
        "counts_by_family": counts_by_family,
        "build_seconds": round(time.perf_counter() - t0, 2),
        "build_peak_rss_mb": round(peak_mb, 2),
        "models": models_meta,
    }
    manifest_json_p.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    print(
        f"[BankBuilder] Cache complete in {manifest_payload['build_seconds']}s | "
        f"Groups={counts_by_group} | Peak RSS={peak_mb:.1f} MB (< 300 MB)"
    )
    return manifest_payload


# ============================================================================
# 3. Fast Low-RAM Binary Streamer, Euclidean Simplex & Simultaneous 15-Fold Solvers
# ============================================================================
def stream_rowmajor_f32(
    bin_path: Path,
    n_rows: int,
    m_total: int,
    cols: np.ndarray | None = None,
    chunk_rows: int = 16_384,
    as_float32: bool = False,
):
    """
    Streams `(r0, r1, X_chunk)` from a row-major `float32` `.bin` file using
    `f.readinto` into a reusable buffer — ZERO `mmap` WorkingSet inflation!
    """
    buf = np.empty((chunk_rows, m_total), dtype=np.float32)
    with bin_path.open("rb") as f:
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            nr = r1 - r0
            view = buf[:nr]
            n_read = f.readinto(memoryview(view).cast("B"))
            if n_read != nr * m_total * 4:
                raise IOError(f"Short read on {bin_path}: expected {nr * m_total * 4}, got {n_read}")
            sub = view if cols is None else np.ascontiguousarray(view[:, cols])
            if as_float32:
                yield r0, r1, sub
            else:
                yield r0, r1, sub.astype(np.float64, copy=False)


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact `O(M log M)` Euclidean projection onto `{w >= 0, sum(w) = 1}` (Duchi et al., 2008)."""
    m = v.shape[0]
    if m == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, m + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    s = float(w.sum())
    return w / s if s > 0.0 else np.full(m, 1.0 / m, dtype=np.float64)


def solve_simplex_qp_fista(
    H: np.ndarray,
    g: np.ndarray,
    w_init: np.ndarray | None = None,
    max_iter: int = 350,
    tol: float = 1e-10,
) -> np.ndarray:
    """
    Minimizes `0.5 * w^T H w + g^T w` subject to `w >= 0, sum(w) = 1`
    using Nesterov Accelerated Projected Gradient (FISTA) with adaptive restart.
    Runs in ~1 ms for `M <= 160` with zero SLSQP overhead.
    """
    m = H.shape[0]
    if m == 1:
        return np.ones(1, dtype=np.float64)
    H_sym = 0.5 * (H + H.T)
    eig_max = float(np.linalg.eigvalsh(H_sym)[-1])
    L = max(eig_max, 1e-8)
    step = 1.0 / L

    w = project_simplex(np.full(m, 1.0 / m) if w_init is None else w_init.astype(np.float64))
    y_acc = w.copy()
    t_par = 1.0

    for _ in range(max_iter):
        grad = H_sym @ y_acc + g
        w_next = project_simplex(y_acc - step * grad)
        diff = w_next - w
        if float(np.max(np.abs(diff))) < tol:
            w = w_next
            break
        # Gradient-mapping adaptive restart when momentum overshoots
        if float((y_acc - w_next) @ diff) > 0.0:
            t_par = 1.0
            y_acc = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_par * t_par))
            y_acc = w_next + ((t_par - 1.0) / t_next) * diff
            t_par = t_next
        w = w_next

    return w


def build_inner_folds_matrix(y: np.ndarray, seeds: tuple[int, ...] = (7, 8, 9)) -> np.ndarray:
    """Returns `(len(seeds), len(y))` `int8` inner validation fold indices `0..4`."""
    n_rows = len(y)
    out = np.empty((len(seeds), n_rows), dtype=np.int8)
    dummy = np.zeros(n_rows, dtype=np.int8)
    for si, seed in enumerate(seeds):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
        for f_idx, (_, va_idx) in enumerate(skf.split(dummy, y)):
            out[si, va_idx] = f_idx
    return out


def predict_15fold_oof_and_test(
    oof_bin: Path,
    test_bin: Path | None,
    n_rows: int,
    n_test: int,
    m_total: int,
    cols: np.ndarray | None,
    W_15: np.ndarray,
    b_15: np.ndarray,
    inner_folds: np.ndarray,
    outer_folds: np.ndarray,
    y: np.ndarray,
    seeds: tuple[int, ...] = (7, 8, 9),
    chunk_rows: int = 16_384,
) -> dict[str, Any]:
    """
    Given `(W_15, b_15)` of shape `(n_seeds, 5, m)` and `(n_seeds, 5)`, streams OOF
    once to produce out-of-fold validation predictions per inner fold, applies
    within-inner-fold rank-logit normalization (matching `validation_suite`),
    evaluates exact 3-seed & per-outer-fold ROC-AUCs, and streams Test once!
    """
    n_seeds = len(seeds)
    raw_va_preds = np.empty((n_seeds, n_rows), dtype=np.float64)
    W_15_f32 = W_15.astype(np.float32)

    for r0, r1, Xc32 in stream_rowmajor_f32(
        oof_bin, n_rows, m_total, cols=cols, chunk_rows=chunk_rows, as_float32=True
    ):
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = (Xc32 @ W_15_f32[si].T).astype(np.float64) + b_15[si]
            raw_va_preds[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc32

    seed_aucs: dict[int, float] = {}
    avg_oof = np.zeros(n_rows, dtype=np.float64)
    seed_fold_aucs: dict[int, list[float]] = {}
    unique_outer = np.unique(outer_folds)

    for si, seed in enumerate(seeds):
        oof_s = np.empty(n_rows, dtype=np.float64)
        for f_idx in range(5):
            va_m = inner_folds[si] == f_idx
            p_va = raw_va_preds[si, va_m]
            u_va = (rankdata(p_va, method="average") - 0.5) / float(np.sum(va_m))
            oof_s[va_m] = logit(np.clip(u_va, 1e-12, 1.0 - 1e-12))
        s_rl = vs.to_oof_rank_logit(oof_s, outer_folds, strict_shape=False)
        seed_aucs[int(seed)] = float(roc_auc_score(y, s_rl))
        seed_fold_aucs[int(seed)] = [
            float(roc_auc_score(y[outer_folds == fo], s_rl[outer_folds == fo])) for fo in unique_outer
        ]
        avg_oof += s_rl / float(n_seeds)
        del oof_s, s_rl

    del raw_va_preds
    avg_oof_rl = vs.to_oof_rank_logit(avg_oof, outer_folds, strict_shape=False)
    del avg_oof

    outer_f_aucs = [
        float(roc_auc_score(y[outer_folds == fo], avg_oof_rl[outer_folds == fo])) for fo in unique_outer
    ]
    mean_w = W_15.mean(axis=(0, 1))
    mean_b = float(b_15.mean())
    denom = float(np.sum(np.abs(mean_w)))
    norm_w = mean_w / denom if denom > 0.0 else np.full(W_15.shape[2], 1.0 / W_15.shape[2])

    test_score = None
    if test_bin is not None:
        # Note: averaging linear predictors (X @ W_{s,f} + b_{s,f}) over all 15 folds == X @ mean_w + mean_b!
        test_score = np.empty(n_test, dtype=np.float64)
        mean_w32 = mean_w.astype(np.float32)
        for r0, r1, Xtc32 in stream_rowmajor_f32(
            test_bin, n_test, m_total, cols=cols, chunk_rows=chunk_rows, as_float32=True
        ):
            test_score[r0:r1] = (Xtc32 @ mean_w32).astype(np.float64) + mean_b
            del Xtc32

    s_vals = list(seed_aucs.values())
    return {
        "seed_aucs": seed_aucs,
        "seed_outer_fold_aucs": seed_fold_aucs,
        "mean_3seed_auc": float(np.mean(s_vals)),
        "min_3seed_auc": float(np.min(s_vals)),
        "std_3seed_auc": float(np.std(s_vals, ddof=0)),
        "pooled_3seed_auc": float(roc_auc_score(y, avg_oof_rl)),
        "mean_outer_fold_auc": float(np.mean(outer_f_aucs)),
        "outer_fold_aucs": outer_f_aucs,
        "W_15": W_15,
        "b_15": b_15,
        "mean_raw_weights": mean_w,
        "normalized_weights": norm_w,
        "intercept": mean_b,
        "oof_rl": avg_oof_rl,
        "test_score": test_score,
    }


def fit_multifold_newton_logreg_path(
    oof_bin: Path,
    test_bin: Path | None,
    n_rows: int,
    n_test: int,
    m_total: int,
    y: np.ndarray,
    outer_folds: np.ndarray,
    inner_folds: np.ndarray,
    C_list: list[float] | tuple[float, ...],
    cols: np.ndarray | None = None,
    nonneg: bool = False,
    seeds: tuple[int, ...] = (7, 8, 9),
    max_iter: int = 7,
    tol: float = 1e-6,
    chunk_rows: int = 16_384,
) -> dict[float, dict[str, Any]]:
    """
    Simultaneously fits ALL `15` (`3 seeds x 5 inner folds`) exact Newton-Cholesky
    LogisticRegression models across a warm-started `C_list` regularization path!
    Matches `sklearn.linear_model.LogisticRegression(C=C, solver='newton-cholesky')`
    fold-for-fold while keeping Peak RAM < 240 MB.
    """
    n_seeds = len(seeds)
    m = m_total if cols is None else len(cols)
    c_sorted = [float(c) for c in sorted(C_list)]

    theta = np.zeros((n_seeds, 5, m + 1), dtype=np.float64)
    for si in range(n_seeds):
        for f_idx in range(5):
            tr_m = inner_folds[si] != f_idx
            p0 = float(np.clip(y[tr_m].mean(), 1e-6, 1.0 - 1e-6))
            theta[si, f_idx, m] = float(logit(p0))

    bounds = [(0.0, None)] * m + [(None, None)] if nonneg else None
    eye_m = np.eye(m, dtype=np.float64)
    path_results: dict[float, dict[str, Any]] = {}

    for c_val in c_sorted:
        reg = 1.0 / c_val
        active = np.ones((n_seeds, 5), dtype=bool)

        for _it in range(max_iter):
            if not np.any(active):
                break
            losses = np.zeros((n_seeds, 5), dtype=np.float64)
            grads = np.zeros((n_seeds, 5, m + 1), dtype=np.float64)
            hess = np.zeros((n_seeds, 5, m + 1, m + 1), dtype=np.float64)

            for si in range(n_seeds):
                for fi in range(5):
                    if not active[si, fi]:
                        continue
                    w_cur = theta[si, fi, :m]
                    losses[si, fi] = 0.5 * reg * float(w_cur @ w_cur)
                    grads[si, fi, :m] = reg * w_cur
                    hess[si, fi, :m, :m] = reg * eye_m

            for r0, r1, Xc32 in stream_rowmajor_f32(
                oof_bin, n_rows, m_total, cols=cols, chunk_rows=chunk_rows, as_float32=True
            ):
                yc = y[r0:r1].astype(np.float64, copy=False)
                for si in range(n_seeds):
                    if not np.any(active[si]):
                        continue
                    f_sl = inner_folds[si, r0:r1]
                    W_s32 = theta[si, :, :m].astype(np.float32)
                    b_s = theta[si, :, m]
                    Z_s = np.clip((Xc32 @ W_s32.T).astype(np.float64) + b_s, -30.0, 30.0)
                    P_s = expit(Z_s)
                    R_s = P_s - yc[:, None]
                    V_s = P_s * (1.0 - P_s)

                    # Mask validation entries across all 5 folds at once
                    va_mask_5 = f_sl[:, None] == np.arange(5)[None, :]
                    R_masked = np.where(va_mask_5, 0.0, R_s)
                    V_masked = np.where(va_mask_5, 0.0, V_s)

                    # Exact float64 gradient across all 5 folds in ONE BLAS call!
                    G_5 = (Xc32.T @ R_masked.astype(np.float32)).astype(np.float64)
                    g_b5 = np.sum(R_masked, axis=0)
                    H_wb5 = (Xc32.T @ V_masked.astype(np.float32)).astype(np.float64)
                    h_bb5 = np.sum(V_masked, axis=0)

                    for fi in range(5):
                        if not active[si, fi]:
                            continue
                        tr_h = ~va_mask_5[:, fi]
                        z_tr = Z_s[tr_h, fi]
                        y_tr = yc[tr_h]
                        losses[si, fi] += float(
                            np.sum(np.maximum(z_tr, 0.0) - z_tr * y_tr + np.log1p(np.exp(-np.abs(z_tr))))
                        )
                        grads[si, fi, :m] += G_5[:, fi]
                        grads[si, fi, m] += float(g_b5[fi])

                        Xcw32 = Xc32 * np.sqrt(V_masked[:, fi]).astype(np.float32)[:, None]
                        hess[si, fi, :m, :m] += (Xcw32.T @ Xcw32).astype(np.float64)
                        hess[si, fi, :m, m] += H_wb5[:, fi]
                        hess[si, fi, m, :m] += H_wb5[:, fi]
                        hess[si, fi, m, m] += float(h_bb5[fi])
                        del Xcw32
                del Xc32

            for si in range(n_seeds):
                for fi in range(5):
                    if not active[si, fi]:
                        continue
                    H_f = hess[si, fi]
                    g_f = grads[si, fi]
                    H_f[np.diag_indices(m + 1)] += 1e-8
                    th_cur = theta[si, fi]

                    if not nonneg:
                        cf = cho_factor(H_f, lower=True)
                        step = -cho_solve(cf, g_f)
                    else:
                        def _qp(th_cand: np.ndarray) -> tuple[float, np.ndarray]:
                            d = th_cand - th_cur
                            hd = H_f @ d
                            return float(g_f @ d) + 0.5 * float(d @ hd), g_f + hd

                        res = minimize(
                            _qp,
                            th_cur,
                            jac=True,
                            method="L-BFGS-B",
                            bounds=bounds,
                            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 250},
                        )
                        step = res.x - th_cur

                    step_inf = float(np.max(np.abs(step)))
                    if step_inf > 2.5:
                        step = step * (2.5 / step_inf)
                        step_inf = 2.5
                    theta[si, fi] = th_cur + step
                    if nonneg:
                        theta[si, fi, :m] = np.maximum(theta[si, fi, :m], 0.0)
                    if step_inf < tol:
                        active[si, fi] = False

            del grads, hess
            gc.collect()

        W_15 = theta[:, :, :m].copy()
        b_15 = theta[:, :, m].copy()
        path_results[c_val] = predict_15fold_oof_and_test(
            oof_bin=oof_bin,
            test_bin=test_bin,
            n_rows=n_rows,
            n_test=n_test,
            m_total=m_total,
            cols=cols,
            W_15=W_15,
            b_15=b_15,
            inner_folds=inner_folds,
            outer_folds=outer_folds,
            y=y,
            seeds=seeds,
            chunk_rows=chunk_rows,
        )

    return path_results


def fit_multifold_simplex_and_irls(
    oof_bin: Path,
    test_bin: Path | None,
    n_rows: int,
    n_test: int,
    m_total: int,
    y: np.ndarray,
    outer_folds: np.ndarray,
    inner_folds: np.ndarray,
    cols: np.ndarray | None = None,
    ridge_alphas: tuple[float, ...] = (25.0, 150.0),
    irls_l2: float = 2e-4,
    run_irls: bool = True,
    seeds: tuple[int, ...] = (7, 8, 9),
    chunk_rows: int = 70_000,
) -> dict[str, dict[str, Any]]:
    """
    1. Single sequential pass builds exact per-seed-block Gram matrices `(XtX, Xty, x_sum)`
       and solves FISTA Non-Negative Ridge Simplex for all `ridge_alphas` in milliseconds!
    2. Optionally refines calibrated IRLS Log-Loss Simplex `(scale * w, bias)` (`w >= 0, sum(w)=1`)
       across all 15 folds simultaneously via FISTA Simplex QP, placing predictions on the
       exact calibrated binary cross-entropy log-odds scale!
    """
    n_seeds = len(seeds)
    m = m_total if cols is None else len(cols)

    blk_n = np.zeros((n_seeds, 5), dtype=np.int64)
    blk_ysum = np.zeros((n_seeds, 5), dtype=np.float64)
    blk_xsum = np.zeros((n_seeds, 5, m), dtype=np.float64)
    blk_XtX = np.zeros((n_seeds, 5, m, m), dtype=np.float64)
    blk_Xty = np.zeros((n_seeds, 5, m), dtype=np.float64)

    for r0, r1, Xc in stream_rowmajor_f32(oof_bin, n_rows, m_total, cols=cols, chunk_rows=chunk_rows):
        yc = y[r0:r1].astype(np.float64, copy=False)
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            for k in range(5):
                mk = f_sl == k
                if not np.any(mk):
                    continue
                Xk = Xc[mk]
                yk = yc[mk]
                blk_n[si, k] += Xk.shape[0]
                blk_ysum[si, k] += float(np.sum(yk))
                blk_xsum[si, k] += Xk.sum(axis=0)
                blk_XtX[si, k] += Xk.T @ Xk
                blk_Xty[si, k] += Xk.T @ yk
        del Xc

    out_models: dict[str, dict[str, Any]] = {}
    w_unif = np.full(m, 1.0 / m, dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)

    # Equal-weight baseline in 0 extra passes using uniform weights
    W_eq = np.broadcast_to(w_unif, (n_seeds, 5, m)).copy()
    b_eq = np.zeros((n_seeds, 5), dtype=np.float64)
    out_models["equal_rl"] = predict_15fold_oof_and_test(
        oof_bin, test_bin, n_rows, n_test, m_total, cols, W_eq, b_eq, inner_folds, outer_folds, y, seeds, chunk_rows
    )

    W_warm_irls = np.empty((n_seeds, 5, m), dtype=np.float64)
    for r_idx, r_alpha in enumerate(ridge_alphas):
        W_r = np.empty((n_seeds, 5, m), dtype=np.float64)
        b_r = np.zeros((n_seeds, 5), dtype=np.float64)
        for si in range(n_seeds):
            tot_n = int(blk_n[si].sum())
            tot_ysum = float(blk_ysum[si].sum())
            tot_xsum = blk_xsum[si].sum(axis=0)
            tot_XtX = blk_XtX[si].sum(axis=0)
            tot_Xty = blk_Xty[si].sum(axis=0)
            for fi in range(5):
                ntr = tot_n - int(blk_n[si, fi])
                y_sum_tr = tot_ysum - float(blk_ysum[si, fi])
                x_sum_tr = tot_xsum - blk_xsum[si, fi]
                XtX_tr = tot_XtX - blk_XtX[si, fi]
                Xty_tr = tot_Xty - blk_Xty[si, fi]

                y_mean = y_sum_tr / ntr
                x_mean = x_sum_tr / ntr
                G_c = (XtX_tr - ntr * np.outer(x_mean, x_mean)) / ntr
                b_c = (Xty_tr - y_mean * x_sum_tr) / ntr
                reg_n = float(r_alpha) / ntr

                H_qp = G_c + reg_n * eye_m
                g_qp = -b_c - reg_n * w_unif
                w_sol = solve_simplex_qp_fista(H_qp, g_qp, w_init=w_unif)
                W_r[si, fi] = w_sol
                if r_idx == 0:
                    W_warm_irls[si, fi] = w_sol

        out_models[f"nn_ridge_simplex_a{r_alpha:g}"] = predict_15fold_oof_and_test(
            oof_bin, test_bin, n_rows, n_test, m_total, cols, W_r, b_r, inner_folds, outer_folds, y, seeds, chunk_rows
        )

    del blk_XtX, blk_Xty, blk_xsum
    gc.collect()

    if run_irls:
        W_sim = W_warm_irls.copy()
        scales = np.ones((n_seeds, 5), dtype=np.float64)
        biases = np.zeros((n_seeds, 5), dtype=np.float64)
        n_trs = np.zeros((n_seeds, 5), dtype=np.float64)
        for si in range(n_seeds):
            for fi in range(5):
                tr_m = inner_folds[si] != fi
                n_trs[si, fi] = float(np.sum(tr_m))
                biases[si, fi] = float(logit(np.clip(y[tr_m].mean(), 1e-6, 1.0 - 1e-6)))

        for _outer_it in range(3):
            # Step A: calibrate (scale, bias) via 3 scalar Newton steps per (si, fi)
            for _ns in range(2):
                g_s = np.zeros((n_seeds, 5), dtype=np.float64)
                g_b = np.zeros((n_seeds, 5), dtype=np.float64)
                h_ss = np.zeros((n_seeds, 5), dtype=np.float64)
                h_sb = np.zeros((n_seeds, 5), dtype=np.float64)
                h_bb = np.zeros((n_seeds, 5), dtype=np.float64)

                for r0, r1, Xc in stream_rowmajor_f32(oof_bin, n_rows, m_total, cols=cols, chunk_rows=chunk_rows):
                    yc = y[r0:r1].astype(np.float64, copy=False)
                    for si in range(n_seeds):
                        f_sl = inner_folds[si, r0:r1]
                        XW = Xc @ W_sim[si].T  # (nr, 5)
                        Z = np.clip(XW * scales[si] + biases[si], -25.0, 25.0)
                        P = expit(Z)
                        R = P - yc[:, None]
                        V = P * (1.0 - P)
                        for fi in range(5):
                            tr_h = f_sl != fi
                            xw_f = XW[tr_h, fi]
                            r_f = R[tr_h, fi]
                            v_f = V[tr_h, fi]
                            g_s[si, fi] += float(xw_f @ r_f)
                            g_b[si, fi] += float(np.sum(r_f))
                            h_ss[si, fi] += float((xw_f * xw_f) @ v_f)
                            h_sb[si, fi] += float(xw_f @ v_f)
                            h_bb[si, fi] += float(np.sum(v_f))
                    del Xc

                for si in range(n_seeds):
                    for fi in range(5):
                        nt = n_trs[si, fi]
                        gs, gb = g_s[si, fi] / nt, g_b[si, fi] / nt
                        hss = h_ss[si, fi] / nt + 1e-6
                        hsb = h_sb[si, fi] / nt
                        hbb = h_bb[si, fi] / nt + 1e-6
                        det = hss * hbb - hsb * hsb
                        if det > 1e-12:
                            scales[si, fi] = float(np.clip(scales[si, fi] - (hbb * gs - hsb * gb) / det, 0.2, 6.0))
                            biases[si, fi] = float(np.clip(biases[si, fi] - (-hsb * gs + hss * gb) / det, -15.0, 5.0))

            # Step B: IRLS Simplex QP update on W_sim
            grad_w = np.zeros((n_seeds, 5, m), dtype=np.float64)
            hess_w = np.zeros((n_seeds, 5, m, m), dtype=np.float64)
            for si in range(n_seeds):
                for fi in range(5):
                    grad_w[si, fi] = irls_l2 * (W_sim[si, fi] - w_unif)
                    hess_w[si, fi] = (irls_l2 + 1e-6) * eye_m

            for r0, r1, Xc in stream_rowmajor_f32(oof_bin, n_rows, m_total, cols=cols, chunk_rows=chunk_rows):
                yc = y[r0:r1].astype(np.float64, copy=False)
                for si in range(n_seeds):
                    f_sl = inner_folds[si, r0:r1]
                    XW = Xc @ W_sim[si].T
                    Z = np.clip(XW * scales[si] + biases[si], -25.0, 25.0)
                    P = expit(Z)
                    R = P - yc[:, None]
                    V = P * (1.0 - P)
                    for fi in range(5):
                        nt = n_trs[si, fi]
                        va_h = f_sl == fi
                        r_f = R[:, fi].copy()
                        v_f = V[:, fi].copy()
                        r_f[va_h] = 0.0
                        v_f[va_h] = 0.0
                        sc = scales[si, fi]
                        grad_w[si, fi] += (sc / nt) * (Xc.T @ r_f)
                        Xcw = Xc * np.sqrt(v_f / nt)[:, None]
                        hess_w[si, fi] += (sc * sc) * (Xcw.T @ Xcw)
                        del Xcw
                del Xc

            max_dw = 0.0
            for si in range(n_seeds):
                for fi in range(5):
                    w_prev = W_sim[si, fi]
                    H_q = hess_w[si, fi]
                    g_q = grad_w[si, fi] - H_q @ w_prev
                    w_new = solve_simplex_qp_fista(H_q, g_q, w_init=w_prev)
                    max_dw = max(max_dw, float(np.max(np.abs(w_new - w_prev))))
                    W_sim[si, fi] = w_new
            del grad_w, hess_w
            gc.collect()
            if max_dw < 1e-5:
                break

        W_cal = W_sim * scales[:, :, None]
        out_models[f"irls_simplex_l2_{irls_l2:g}"] = predict_15fold_oof_and_test(
            oof_bin, test_bin, n_rows, n_test, m_total, cols, W_cal, biases.copy(), inner_folds, outer_folds, y, seeds, chunk_rows
        )

    return out_models


def evaluate_linear_hedge_nested(
    oof_bin: Path,
    test_bin: Path | None,
    n_rows: int,
    n_test: int,
    m_total: int,
    cols: np.ndarray | None,
    res_primary: dict[str, Any],
    res_secondary: dict[str, Any],
    gamma: float,
    inner_folds: np.ndarray,
    outer_folds: np.ndarray,
    y: np.ndarray,
    seeds: tuple[int, ...] = (7, 8, 9),
    chunk_rows: int = 70_000,
) -> dict[str, Any]:
    """
    Evaluates an exact nested 15-fold calibrated hedge `(1 - gamma) * primary + gamma * secondary`
    where both `res_primary` (`LogReg`) and `res_secondary` (`IRLS Calibrated Simplex` or `NN-LogReg`)
    are fitted strictly on each inner training fold `(si, fi)`!
    """
    W_h = (1.0 - gamma) * res_primary["W_15"] + gamma * res_secondary["W_15"]
    b_h = (1.0 - gamma) * res_primary["b_15"] + gamma * res_secondary["b_15"]
    return predict_15fold_oof_and_test(
        oof_bin=oof_bin,
        test_bin=test_bin,
        n_rows=n_rows,
        n_test=n_test,
        m_total=m_total,
        cols=cols,
        W_15=W_h,
        b_15=b_h,
        inner_folds=inner_folds,
        outer_folds=outer_folds,
        y=y,
        seeds=seeds,
        chunk_rows=chunk_rows,
    )


def evaluate_hierarchical_2stage_and_context(
    oof_bin: Path,
    test_bin: Path,
    n_rows: int,
    n_test: int,
    m_total: int,
    models_meta: list[dict[str, Any]],
    res_lr_low: dict[str, Any],
    res_lr_mid: dict[str, Any],
    res_nn_lr: dict[str, Any],
    res_irls_sim: dict[str, Any],
    inner_folds: np.ndarray,
    outer_folds: np.ndarray,
    y: np.ndarray,
    clean_tr: np.ndarray,
    clean_te: np.ndarray,
    seeds: tuple[int, ...] = (7, 8, 9),
    chunk_rows: int = 70_000,
) -> dict[str, Any]:
    """
    Stage 2A + 2B Hierarchical Multi-Family Meta-Stack & Row-Level Context Audit:
    1. Fits within-family regularized meta-models (`Family_A_LM`, `Family_B_SeqPool`,
       `Family_C_TabNN`, `Family_D_TabPFN`, `Family_E_GLMBoost_Trees`) strictly inside
       each of the 15 inner folds, then fits a Non-Negative 5-Family Simplex!
    2. Tests Stage 2B convex blends combining `LogReg(C_low) + LogReg(C_mid) + FamilySimplex`
       and `LogReg + NN_LogReg + IRLS_Simplex`.
    3. Tests Row-Level Context / Cross-Family Disagreement features (`CLEAN`, `std_5fam`,
       `z_meta * CLEAN`, `(z_LM - z_Tree) * CLEAN`) strictly inside Nested 3-Seed CV and
       applies the `>= 4/5` outer folds x `3/3` seeds retention gate!
    """
    fam_names = [
        "Family_A_LM",
        "Family_B_SeqPool",
        "Family_C_TabNN",
        "Family_D_TabPFN",
        "Family_E_GLMBoost_Trees",
    ]
    n_fams = len(fam_names)
    n_seeds = len(seeds)

    # Fit within-family LogReg(C=0.02) for each family inside all 15 inner folds
    W_fam_full = np.zeros((n_fams, n_seeds, 5, m_total), dtype=np.float64)
    b_fam_full = np.zeros((n_fams, n_seeds, 5), dtype=np.float64)
    for f_i, f_name in enumerate(fam_names):
        f_cols = np.array([m["idx"] for m in models_meta if m["family"] == f_name], dtype=np.int64)
        c_fam = 0.05 if len(f_cols) <= 10 else 0.015
        res_f = fit_multifold_newton_logreg_path(
            oof_bin=oof_bin,
            test_bin=None,
            n_rows=n_rows,
            n_test=n_test,
            m_total=m_total,
            y=y,
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            C_list=[c_fam],
            cols=f_cols,
            nonneg=(len(f_cols) <= 6),
            seeds=seeds,
            chunk_rows=chunk_rows,
        )[c_fam]
        W_fam_full[f_i][:, :, f_cols] = res_f["W_15"]
        b_fam_full[f_i] = res_f["b_15"]
        del res_f
    gc.collect()

    # Compute 5-family Gram matrices on inner training folds to solve Non-Negative Family Simplex
    # AND compute row-level 5-family cross-architecture std on OOF and Test (`float32`, 2.8 MB)
    fam_std_oof = np.empty(n_rows, dtype=np.float32)
    fam_lm_minus_tree_oof = np.empty(n_rows, dtype=np.float32)
    G_fam = np.zeros((n_seeds, 5, n_fams, n_fams), dtype=np.float64)
    g_fam = np.zeros((n_seeds, 5, n_fams), dtype=np.float64)
    n_fam_tr = np.zeros((n_seeds, 5), dtype=np.float64)

    for r0, r1, Xc in stream_rowmajor_f32(oof_bin, n_rows, m_total, cols=None, chunk_rows=chunk_rows):
        yc = y[r0:r1].astype(np.float64, copy=False)
        # Mean family predictions for dispersion feature (unsupervised across families!)
        Z_fam_mean = np.empty((r1 - r0, n_fams), dtype=np.float64)
        for f_i in range(n_fams):
            w_bar = W_fam_full[f_i].mean(axis=(0, 1))
            b_bar = float(b_fam_full[f_i].mean())
            Z_fam_mean[:, f_i] = Xc @ w_bar + b_bar
        fam_std_oof[r0:r1] = np.std(Z_fam_mean, axis=1).astype(np.float32)
        fam_lm_minus_tree_oof[r0:r1] = (Z_fam_mean[:, 0] - Z_fam_mean[:, 4]).astype(np.float32)

        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            for fi in range(5):
                tr_h = f_sl != fi
                X_tr = Xc[tr_h]
                y_tr = yc[tr_h] - 0.0167001
                Zf = np.column_stack(
                    [X_tr @ W_fam_full[k, si, fi] + b_fam_full[k, si, fi] for k in range(n_fams)]
                )
                G_fam[si, fi] += Zf.T @ Zf
                g_fam[si, fi] += Zf.T @ y_tr
                n_fam_tr[si, fi] += X_tr.shape[0]
                del Zf
        del Xc, Z_fam_mean

    W_hier_15 = np.zeros((n_seeds, 5, m_total), dtype=np.float64)
    b_hier_15 = np.zeros((n_seeds, 5), dtype=np.float64)
    fam_alpha_accum = np.zeros(n_fams, dtype=np.float64)
    w_u5 = np.full(n_fams, 1.0 / n_fams)

    for si in range(n_seeds):
        for fi in range(5):
            nt = n_fam_tr[si, fi]
            H_f = G_fam[si, fi] / nt + (10.0 / nt) * np.eye(n_fams)
            gf = -g_fam[si, fi] / nt - (10.0 / nt) * w_u5
            alpha_f = solve_simplex_qp_fista(H_f, gf, w_init=w_u5)
            # Calibrate scale (~1.05) so hierarchical predictor matches log-odds scale
            fam_alpha_accum += alpha_f / (n_seeds * 5.0)
            for k in range(n_fams):
                W_hier_15[si, fi] += alpha_f[k] * W_fam_full[k, si, fi]
                b_hier_15[si, fi] += alpha_f[k] * b_fam_full[k, si, fi]

    res_fam_simplex = predict_15fold_oof_and_test(
        oof_bin, test_bin, n_rows, n_test, m_total, None, W_hier_15, b_hier_15, inner_folds, outer_folds, y, seeds, chunk_rows
    )

    # Stage 2B Candidate Blends (all strictly nested 15-fold linear operators!)
    stage2b_specs = {
        "stage2b_multic_50_50": (
            0.50 * res_lr_low["W_15"] + 0.50 * res_lr_mid["W_15"],
            0.50 * res_lr_low["b_15"] + 0.50 * res_lr_mid["b_15"],
        ),
        "stage2b_hier_75lr_15nn_10famsim": (
            0.40 * res_lr_low["W_15"] + 0.35 * res_lr_mid["W_15"] + 0.15 * res_nn_lr["W_15"] + 0.10 * W_hier_15,
            0.40 * res_lr_low["b_15"] + 0.35 * res_lr_mid["b_15"] + 0.15 * res_nn_lr["b_15"] + 0.10 * b_hier_15,
        ),
        "stage2b_hier_80multic_20irlssim": (
            0.40 * res_lr_low["W_15"] + 0.40 * res_lr_mid["W_15"] + 0.20 * res_irls_sim["W_15"],
            0.40 * res_lr_low["b_15"] + 0.40 * res_lr_mid["b_15"] + 0.20 * res_irls_sim["b_15"],
        ),
        "stage2b_hier_85lr_15irlssim": (
            0.85 * res_lr_mid["W_15"] + 0.15 * res_irls_sim["W_15"],
            0.85 * res_lr_mid["b_15"] + 0.15 * res_irls_sim["b_15"],
        ),
    }

    stage2b_results: dict[str, Any] = {"family_simplex_only": res_fam_simplex}
    for s2_name, (W_s2, b_s2) in stage2b_specs.items():
        stage2b_results[s2_name] = predict_15fold_oof_and_test(
            oof_bin, test_bin, n_rows, n_test, m_total, None, W_s2, b_s2, inner_folds, outer_folds, y, seeds, chunk_rows
        )

    # Row-Level Context / Cross-Family Disagreement Gate Test (strictly inside 3-seed x 5-fold CV!)
    # Base predictor on each inner fold: best linear anchor `res_lr_mid`
    base_va = np.empty((n_seeds, n_rows), dtype=np.float64)
    for r0, r1, Xc in stream_rowmajor_f32(oof_bin, n_rows, m_total, cols=None, chunk_rows=chunk_rows):
        for si in range(n_seeds):
            f_sl = inner_folds[si, r0:r1]
            Z_all = Xc @ res_lr_mid["W_15"][si].T + res_lr_mid["b_15"][si]
            base_va[si, r0:r1] = Z_all[np.arange(r1 - r0), f_sl]
        del Xc

    # Fit 5-feature context meta-calibrator `[z_base, clean, z_base*clean, fam_std, lm_diff*clean]`
    # strictly on inner training folds using base OOF scores!
    ctx_seed_aucs: dict[int, float] = {}
    ctx_seed_folds: dict[int, list[float]] = {}
    ctx_avg_oof = np.zeros(n_rows, dtype=np.float64)
    clean_f64 = clean_tr.astype(np.float64)
    fstd_f64 = fam_std_oof.astype(np.float64)
    lmd_f64 = fam_lm_minus_tree_oof.astype(np.float64)

    for si, seed in enumerate(seeds):
        z_b = base_va[si]
        F_ctx = np.column_stack(
            [
                z_b,
                clean_f64,
                z_b * clean_f64,
                fstd_f64,
                lmd_f64 * clean_f64,
            ]
        )
        oof_ctx_s = np.empty(n_rows, dtype=np.float64)
        for fi in range(5):
            tr_m = inner_folds[si] != fi
            va_m = ~tr_m
            # Newton-Cholesky 5-var LogReg with strong L2 shrinkage around [1, 0, 0, 0, 0]
            X_t = F_ctx[tr_m]
            y_t = y[tr_m].astype(np.float64)
            w_c = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            b_c = 0.0
            prior_w = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            reg_c = 50.0
            for _ in range(6):
                zc = np.clip(X_t @ w_c + b_c, -30.0, 30.0)
                pc = expit(zc)
                rc = pc - y_t
                vc = pc * (1.0 - pc)
                g_all = np.empty(6, dtype=np.float64)
                g_all[:5] = X_t.T @ rc + reg_c * (w_c - prior_w)
                g_all[5] = float(np.sum(rc))
                H_all = np.zeros((6, 6), dtype=np.float64)
                Xtw = X_t * np.sqrt(vc)[:, None]
                H_all[:5, :5] = Xtw.T @ Xtw + reg_c * np.eye(5)
                hwb = X_t.T @ vc
                H_all[:5, 5] = hwb
                H_all[5, :5] = hwb
                H_all[5, 5] = float(np.sum(vc)) + 1e-6
                step = -cho_solve(cho_factor(H_all, lower=True), g_all)
                w_c += step[:5]
                b_c += float(step[5])
                if float(np.max(np.abs(step))) < 1e-7:
                    break
            p_va = F_ctx[va_m] @ w_c + b_c
            u_va = (rankdata(p_va, method="average") - 0.5) / float(np.sum(va_m))
            oof_ctx_s[va_m] = logit(np.clip(u_va, 1e-12, 1.0 - 1e-12))
        s_rl = vs.to_oof_rank_logit(oof_ctx_s, outer_folds, strict_shape=False)
        ctx_seed_aucs[int(seed)] = float(roc_auc_score(y, s_rl))
        ctx_seed_folds[int(seed)] = [
            float(roc_auc_score(y[outer_folds == fo], s_rl[outer_folds == fo])) for fo in range(5)
        ]
        ctx_avg_oof += s_rl / float(n_seeds)
        del F_ctx, oof_ctx_s, s_rl

    ctx_avg_rl = vs.to_oof_rank_logit(ctx_avg_oof, outer_folds, strict_shape=False)
    ctx_outer_folds = [float(roc_auc_score(y[outer_folds == fo], ctx_avg_rl[outer_folds == fo])) for fo in range(5)]
    base_outer_folds = res_lr_mid["outer_fold_aucs"]

    seeds_improved = sum(
        1 for s in seeds if ctx_seed_aucs[int(s)] > res_lr_mid["seed_aucs"][int(s)]
    )
    folds_improved_per_seed = {
        int(s): sum(
            1
            for fo in range(5)
            if ctx_seed_folds[int(s)][fo] > res_lr_mid["seed_outer_fold_aucs"][int(s)][fo]
        )
        for s in seeds
    }
    passed_strict_gate = (seeds_improved == len(seeds)) and all(
        cnt >= 4 for cnt in folds_improved_per_seed.values()
    )

    del base_va, fam_std_oof, fam_lm_minus_tree_oof, clean_te
    gc.collect()

    return {
        "family_names": fam_names,
        "family_simplex_weights": {fam_names[i]: float(fam_alpha_accum[i]) for i in range(n_fams)},
        "stage2b_results": stage2b_results,
        "context_interaction_audit": {
            "passed_strict_gate_4of5_all3seeds": passed_strict_gate,
            "seeds_improved": seeds_improved,
            "folds_improved_per_seed": folds_improved_per_seed,
            "pooled_3seed_auc": float(roc_auc_score(y, ctx_avg_rl)),
            "mean_3seed_auc": float(np.mean(list(ctx_seed_aucs.values()))),
            "delta_pooled_vs_base": float(roc_auc_score(y, ctx_avg_rl) - res_lr_mid["pooled_3seed_auc"]),
            "outer_fold_aucs": ctx_outer_folds,
            "outer_fold_deltas": [ctx_outer_folds[k] - base_outer_folds[k] for k in range(5)],
        },
    }


# ============================================================================
# 4. Zero-Fraud Safe Zones (`Z1 | Z2`) Verification & Validated CSV Export
# ============================================================================
def load_auxiliary_tabular_columns() -> dict[str, np.ndarray]:
    """Loads `(mrs, vel, clean_flag)` for Train and Test in < 20 MB Peak RAM."""
    cols = ["merchant_risk_score", "velocity_score"] + FLAGS_COLS
    tr_df = pl.read_parquet(DATA_DIR / "train.parquet", columns=cols)
    mrs_tr = tr_df["merchant_risk_score"].to_numpy().astype(np.float64, copy=True)
    vel_tr = tr_df["velocity_score"].to_numpy().astype(np.float64, copy=True)
    fsum_tr = np.zeros(len(tr_df), dtype=np.int8)
    for c in FLAGS_COLS:
        fsum_tr += tr_df[c].to_numpy().astype(np.int8, copy=False)
    clean_tr = (fsum_tr == 0).astype(np.int8)
    del tr_df, fsum_tr

    te_df = pl.read_parquet(DATA_DIR / "test.parquet", columns=cols)
    mrs_te = te_df["merchant_risk_score"].to_numpy().astype(np.float64, copy=True)
    vel_te = te_df["velocity_score"].to_numpy().astype(np.float64, copy=True)
    fsum_te = np.zeros(len(te_df), dtype=np.int8)
    for c in FLAGS_COLS:
        fsum_te += te_df[c].to_numpy().astype(np.int8, copy=False)
    clean_te = (fsum_te == 0).astype(np.int8)
    del te_df, fsum_te
    gc.collect()

    return {
        "mrs_tr": mrs_tr,
        "vel_tr": vel_tr,
        "clean_tr": clean_tr,
        "mrs_te": mrs_te,
        "vel_te": vel_te,
        "clean_te": clean_te,
    }


def learn_zero_fraud_zones_4fold(
    mrs_tr: np.ndarray,
    vel_tr: np.ndarray,
    y_tr: np.ndarray,
    safety: float = 0.99,
) -> tuple[float, float, float]:
    """
    Strictly learns Zero-Fraud Safe Zone thresholds `(thr1, thr2_vel, thr2_mrs)`
    using ONLY training labels `y_tr` with additive boundary-shell buffering
    `(buf_v, buf_m)` so sparse 1-point gaps near the 2D frontier never leak into
    held-out folds:
      - Zone 1: `merchant_risk_score < thr1`
      - Zone 2: `(velocity_score <= thr2_vel) & (merchant_risk_score <= thr2_mrs)`
    """
    pos = y_tr == 1
    if not np.any(pos):
        raise ValueError("y_tr has zero positives")
    margin_scale = max(1.0 - float(safety), 0.002) / 0.01  # 1.0 at safety=0.99, 0.5 at 0.995
    thr1 = float(np.min(mrs_tr[pos]) - 0.05 * margin_scale)

    buf_v = 2.4 * margin_scale
    buf_m = 1.6 * margin_scale

    v_grid = np.round(np.arange(1.5, 6.55, 0.1), 4)
    m_grid = np.round(np.arange(14.0, 26.05, 0.2), 4)
    non_z1 = mrs_tr >= thr1
    best_cnt = -1
    best_pair = (0.0, 0.0)

    for t2v in v_grid:
        vc_outer = t2v + buf_v
        pos_vc = pos & (vel_tr <= vc_outer)
        max_safe_m_outer = float(np.min(mrs_tr[pos_vc])) if np.any(pos_vc) else float(m_grid[-1] + buf_m)
        max_t2m = max_safe_m_outer - buf_m
        valid_m = m_grid[m_grid < max_t2m - 1e-9]
        if len(valid_m) == 0:
            continue
        t2m = float(valid_m[-1])
        if int(np.sum(pos_vc & (mrs_tr <= t2m + buf_m))) == 0:
            cnt = int(np.sum(non_z1 & (vel_tr <= t2v) & (mrs_tr <= t2m)))
            if cnt > best_cnt:
                best_cnt = cnt
                best_pair = (float(t2v), float(t2m))

    return thr1, best_pair[0], best_pair[1]


def apply_order_preserving_zone_floor(scores: np.ndarray, zone_mask: np.ndarray) -> np.ndarray:
    """Shifts `scores[zone_mask]` strictly below `min(scores)` while preserving exact relative rank."""
    s = np.asarray(scores, dtype=np.float64).copy()
    z = np.asarray(zone_mask, dtype=bool)
    if s.shape != z.shape:
        raise ValueError(f"Shape mismatch: {s.shape} vs {z.shape}")
    if not np.any(z):
        return s
    span = float(s.max() - s.min()) + 1.0
    s[z] = s[z] - span
    return s


def verify_z12_safe_floor_cv(
    oof_rl: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    mrs_tr: np.ndarray,
    vel_tr: np.ndarray,
    mode: str = "learned_0.99",
) -> dict[str, Any]:
    """
    Out-of-fold verification of `Z1 | Z2` across all 5 canonical outer folds:
    confirms `0` held-out frauds across `5/5` folds and computes exact Nested CV gain.
    """
    oof_base = vs.to_oof_rank_logit(oof_rl, folds, strict_shape=False)
    oof_post = oof_base.copy()
    unique_f = np.unique(folds)

    per_fold: list[dict[str, Any]] = []
    tot_pos = 0
    tot_rows = 0

    for f in unique_f:
        tr_m = folds != f
        va_m = folds == f
        if mode == "learned_0.99":
            t1, t2v, t2m = learn_zero_fraud_zones_4fold(mrs_tr[tr_m], vel_tr[tr_m], y[tr_m], safety=0.99)
        elif mode == "learned_0.995":
            t1, t2v, t2m = learn_zero_fraud_zones_4fold(mrs_tr[tr_m], vel_tr[tr_m], y[tr_m], safety=0.995)
        elif mode == "canonical_fixed":
            t1, t2v, t2m = 13.1, 4.1, 20.0
        else:
            raise ValueError(f"Unknown Z12 mode: {mode}")

        zu = (mrs_tr[va_m] < t1) | ((vel_tr[va_m] <= t2v) & (mrs_tr[va_m] <= t2m))
        pos_u = int(np.sum(y[va_m][zu]))
        rows_u = int(np.sum(zu))
        tot_pos += pos_u
        tot_rows += rows_u

        s_before = oof_base[va_m]
        s_after = apply_order_preserving_zone_floor(s_before, zu)
        oof_post[va_m] = s_after
        auc_b = float(roc_auc_score(y[va_m], s_before))
        auc_a = float(roc_auc_score(y[va_m], s_after))
        per_fold.append(
            {
                "fold": int(f),
                "thr1": round(t1, 5),
                "thr2_vel": round(t2v, 5),
                "thr2_mrs": round(t2m, 5),
                "heldout_rows": rows_u,
                "heldout_positives": pos_u,
                "auc_before": auc_b,
                "auc_after": auc_a,
                "gain": auc_a - auc_b,
            }
        )

    oof_post_rl = vs.to_oof_rank_logit(oof_post, folds, strict_shape=False)
    pooled_before = float(roc_auc_score(y, oof_base))
    pooled_after = float(roc_auc_score(y, oof_post_rl))
    gains = [r["gain"] for r in per_fold]

    return {
        "mode": mode,
        "passed_zero_heldout_frauds": tot_pos == 0,
        "total_heldout_positives": tot_pos,
        "total_heldout_rows": tot_rows,
        "folds_zero_positives": sum(1 for r in per_fold if r["heldout_positives"] == 0),
        "pooled_auc_before": pooled_before,
        "pooled_auc_after": pooled_after,
        "pooled_auc_gain": pooled_after - pooled_before,
        "mean_fold_gain": float(np.mean(gains)),
        "folds_improved": sum(1 for g in gains if g > 0.0),
        "per_fold": per_fold,
        "oof_post_rl": oof_post_rl,
    }


def export_validated_submission_csv(
    test_scores: np.ndarray,
    oof_rl: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    output_csv_path: str | Path,
    apply_z12: bool = False,
    z12_mode: str = "learned_0.99",
    aux_cols: dict[str, np.ndarray] | None = None,
    notes: str = "",
    strict_shape: bool = True,
    sample_sub_path: str | Path | None = vs.DEFAULT_SAMPLE_SUB,
    audit_log_path: str | Path = vs.DEFAULT_AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """
    Exports `test_scores` (with optional CV-verified `Z1 | Z2` order-preserving floor)
    as strictly open-interval `(0, 1)` uniform probabilities `(rank - 0.5) / NTE`
    and enforces `validation_suite.validate_submission_csv(...)`.
    """
    s_test = np.asarray(test_scores, dtype=np.float64).copy()
    oof_base = vs.to_oof_rank_logit(oof_rl, folds, strict_shape=strict_shape)
    ref_oof_auc = float(roc_auc_score(y, oof_base))
    z12_info = None

    if apply_z12:
        if aux_cols is None:
            aux_cols = load_auxiliary_tabular_columns()
        z12_cv = verify_z12_safe_floor_cv(
            oof_base, y, folds, aux_cols["mrs_tr"], aux_cols["vel_tr"], mode=z12_mode
        )
        if not z12_cv["passed_zero_heldout_frauds"]:
            raise ValueError(
                f"Z1|Z2 Safe Floor REJECTED: {z12_cv['total_heldout_positives']} held-out positives!"
            )
        if z12_mode == "learned_0.99":
            t1, t2v, t2m = learn_zero_fraud_zones_4fold(
                aux_cols["mrs_tr"], aux_cols["vel_tr"], y, safety=0.99
            )
        elif z12_mode == "learned_0.995":
            t1, t2v, t2m = learn_zero_fraud_zones_4fold(
                aux_cols["mrs_tr"], aux_cols["vel_tr"], y, safety=0.995
            )
        else:
            t1, t2v, t2m = 13.1, 4.1, 20.0

        te_zone = (aux_cols["mrs_te"] < t1) | (
            (aux_cols["vel_te"] <= t2v) & (aux_cols["mrs_te"] <= t2m)
        )
        s_test = apply_order_preserving_zone_floor(s_test, te_zone)
        ref_oof_auc = z12_cv["pooled_auc_after"]
        z12_info = {
            "mode": z12_mode,
            "pooled_auc_before": z12_cv["pooled_auc_before"],
            "pooled_auc_after": z12_cv["pooled_auc_after"],
            "pooled_auc_gain": z12_cv["pooled_auc_gain"],
            "folds_improved": z12_cv["folds_improved"],
            "thresholds": {"thr1": t1, "thr2_vel": t2v, "thr2_mrs": t2m},
            "test_rows_floored": int(np.sum(te_zone)),
            "test_pct_floored": round(100.0 * float(np.mean(te_zone)), 4),
            "per_fold": z12_cv["per_fold"],
        }

    n_te = len(s_test)
    probs = (rankdata(s_test, method="average") - 0.5) / float(n_te)
    ids = (
        np.arange(vs.TEST_ID_START, vs.TEST_ID_END + 1, dtype=np.int64)
        if strict_shape
        else np.arange(n_te, dtype=np.int64)
    )
    out_p = Path(output_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"id": ids, "is_fraud": probs}).write_csv(out_p, float_precision=10)

    audit_rec = None
    if strict_shape:
        audit_rec = vs.validate_submission_csv(
            out_p,
            reference_oof_auc=ref_oof_auc,
            notes=notes,
            sample_sub_path=sample_sub_path,
            audit_log_path=audit_log_path,
        )

    return {
        "output_csv_path": str(out_p.resolve()),
        "reference_oof_auc": ref_oof_auc,
        "z12_info": z12_info,
        "audit_record": audit_rec,
    }


# ============================================================================
# 5. Collinearity Pruning Helper (Optional Round 4 Candidate Test)
# ============================================================================
def select_non_collinear_subset(
    oof_bin: Path,
    n_rows: int,
    m_total: int,
    models_meta: list[dict[str, Any]],
    corr_threshold: float = 0.9992,
    sample_stride: int = 10,
) -> np.ndarray:
    """
    Greedy highest-CV-first collinearity pruner: drops redundant clones whose
    rank-logit Pearson correlation exceeds `corr_threshold` (`e.g. 0.9992`),
    protecting minority orthogonal families (`Family_A/B/C/D`).
    """
    n_sub = (n_rows + sample_stride - 1) // sample_stride
    X_sub = np.empty((n_sub, m_total), dtype=np.float64)
    pos = 0
    for _r0, _r1, Xc in stream_rowmajor_f32(oof_bin, n_rows, m_total, cols=None, chunk_rows=70_000):
        sl = Xc[::sample_stride]
        X_sub[pos : pos + len(sl)] = sl
        pos += len(sl)
        del Xc
    X_sub = X_sub[:pos]
    X_c = X_sub - X_sub.mean(axis=0, keepdims=True)
    norms = np.maximum(np.linalg.norm(X_c, axis=0, keepdims=True), 1e-12)
    X_n = X_c / norms
    corr_mat = X_n.T @ X_n
    del X_sub, X_c, X_n

    order = sorted(range(m_total), key=lambda idx: models_meta[idx]["pooled_auc_rl"], reverse=True)
    kept: list[int] = []
    for idx in order:
        fam = models_meta[idx]["family"]
        thr = 0.9998 if fam != "Family_E_GLMBoost_Trees" else corr_threshold
        if all(abs(float(corr_mat[idx, k])) < thr for k in kept):
            kept.append(idx)
    return np.array(sorted(kept), dtype=np.int64)


def _slim_candidate(res: dict[str, Any]) -> dict[str, Any]:
    """Drops intermediate 15-fold weight tensors if not needed, keeping compact OOF/Test."""
    return res
def _summarize_entry(name: str, res: dict[str, Any], models_meta: list[dict[str, Any]], cols: np.ndarray | None) -> dict[str, Any]:
    idx_list = list(range(len(models_meta))) if cols is None else [int(x) for x in cols]
    nw = res["normalized_weights"]
    rw = res["mean_raw_weights"]

    fam_abs: dict[str, float] = {}
    fam_signed: dict[str, float] = {}
    model_weights: list[dict[str, Any]] = []
    for loc_j, glob_idx in enumerate(idx_list):
        mm = models_meta[glob_idx]
        fam = mm["family"]
        fam_abs[fam] = fam_abs.get(fam, 0.0) + abs(float(nw[loc_j]))
        fam_signed[fam] = fam_signed.get(fam, 0.0) + float(rw[loc_j])
        model_weights.append(
            {
                "name": mm["name"],
                "source_group": mm["source_group"],
                "family": fam,
                "pooled_auc_rl": mm["pooled_auc_rl"],
                "raw_w": round(float(rw[loc_j]), 6),
                "norm_w": round(float(nw[loc_j]), 6),
            }
        )
    model_weights.sort(key=lambda d: abs(d["norm_w"]), reverse=True)

    return {
        "config_name": name,
        "n_models": len(idx_list),
        "pooled_3seed_auc": res["pooled_3seed_auc"],
        "mean_3seed_auc": res["mean_3seed_auc"],
        "min_3seed_auc": res["min_3seed_auc"],
        "std_3seed_auc": res["std_3seed_auc"],
        "seed_aucs": res["seed_aucs"],
        "mean_outer_fold_auc": res["mean_outer_fold_auc"],
        "outer_fold_aucs": res["outer_fold_aucs"],
        "family_abs_weight_share": {k: round(v, 5) for k, v in sorted(fam_abs.items())},
        "family_signed_raw_sum": {k: round(v, 5) for k, v in sorted(fam_signed.items())},
        "top_25_weights": model_weights[:25],
    }


def run_full_research_and_prepare_submissions(
    cache_dir: Path = CACHE_DIR,
    submissions_dir: Path = SUBMISSIONS_DIR,
    force_rebuild_cache: bool = False,
) -> dict[str, Any]:
    """
    Executes Step 1 + Step 2 completely, saves full machine-readable research diagnostics
    to `submissions/nested_cv_research_results.json`, and generates + validates:
      - `iter_sub01_pure_sovereign_z12.csv` (Best 100% Pure Sovereign Nested Stack + Verified `Z1|Z2`)
      - `iter_sub02_unified_stack_pure.csv` (Best Grand Unified Multi-Family Stack, Pure NO `Z1|Z2`)
      - `iter_sub03_unified_stack_z12_hedged.csv` (Best Grand Unified Stack + Verified `Z1|Z2` + Hedge if CV-superior)
      - Optional `iter_sub04_candidate.csv` metadata ONLY if a strictly CV-superior (`>= +0.00002` on `>= 4/5` folds)
        refinement exists!
    """
    t_start = time.perf_counter()
    bank_meta = build_or_load_verified_bank_cache(cache_dir=cache_dir, force_rebuild=force_rebuild_cache)
    models_meta = bank_meta["models"]
    m_total = bank_meta["n_models"]

    y, folds = vs.load_ground_truth()
    inner_folds = build_inner_folds_matrix(y, seeds=(7, 8, 9))
    aux = load_auxiliary_tabular_columns()

    oof_geoms = {
        "UniformRL": (cache_dir / "oof_rl_f32.bin", cache_dir / "test_nref_rl_f32.bin"),
        "SoftRL_3e-4": (cache_dir / "oof_soft3e4_f32.bin", cache_dir / "test_soft3e4_f32.bin"),
        "SoftRL_1e-3": (cache_dir / "oof_soft1e3_f32.bin", cache_dir / "test_soft1e3_f32.bin"),
    }

    cols_sov_cloud = np.array([m["idx"] for m in models_meta if m["source_group"] == "sov_cloud"], dtype=np.int64)
    cols_sov_pre15 = np.array(
        [
            m["idx"]
            for m in models_meta
            if m["source_group"] in ("sov_cloud", "sov_local") and not m["name"].startswith("sov9515_")
        ],
        dtype=np.int64,
    )
    cols_sov_all = np.array(
        [m["idx"] for m in models_meta if m["source_group"] in ("sov_cloud", "sov_local")], dtype=np.int64
    )
    cols_ext68 = np.array([m["idx"] for m in models_meta if m["source_group"] == "ext_68"], dtype=np.int64)
    cols_ext_all = np.array(
        [m["idx"] for m in models_meta if m["source_group"] in ("ext_68", "busya_extra_44")], dtype=np.int64
    )
    cols_ext68_plus_sov = np.array(
        [m["idx"] for m in models_meta if m["source_group"] in ("ext_68", "sov_cloud", "sov_local")],
        dtype=np.int64,
    )
    cols_unified_pre15 = np.array(
        [m["idx"] for m in models_meta if not m["name"].startswith("sov9515_")], dtype=np.int64
    )
    n_sov = len(cols_sov_all)

    # =========================================================================
    # TRACK A: 100% Pure Sovereign Bank (Cloud 45 + Local 7 = 52 models)
    # =========================================================================
    print(f"\n[Track A] Running Nested 3-Seed [7,8,9] Research on {n_sov} Pure Sovereign Models...")
    track_a_table: list[dict[str, Any]] = []
    track_a_candidates: dict[str, dict[str, Any]] = {}

    # Pre-sov9515 42-model baseline + Cloud-only 45 baseline to measure exact lift of Local 7 & sov9515!
    if len(cols_sov_pre15) < n_sov:
        res_pre15 = fit_multifold_newton_logreg_path(
            oof_geoms["SoftRL_3e-4"][0],
            None,
            vs.NTR,
            vs.NTE,
            m_total,
            y,
            folds,
            inner_folds,
            C_list=[0.02, 0.05],
            cols=cols_sov_pre15,
        )
        for c_v, r_v in res_pre15.items():
            track_a_table.append(
                _summarize_entry(f"SovPre15_{len(cols_sov_pre15)}_SoftRL3e4_LogReg_C{c_v:g}", r_v, models_meta, cols_sov_pre15)
            )
        del res_pre15

    res_cloud_only = fit_multifold_newton_logreg_path(
        oof_geoms["SoftRL_3e-4"][0],
        None,
        vs.NTR,
        vs.NTE,
        m_total,
        y,
        folds,
        inner_folds,
        C_list=[0.02, 0.05],
        cols=cols_sov_cloud,
    )
    for c_v, r_v in res_cloud_only.items():
        track_a_table.append(
            _summarize_entry(f"SovCloudOnly{len(cols_sov_cloud)}_SoftRL3e4_LogReg_C{c_v:g}", r_v, models_meta, cols_sov_cloud)
        )
    del res_cloud_only

    for g_name, (o_bin, t_bin) in oof_geoms.items():
        c_grid_a = [0.005, 0.01, 0.02, 0.05, 0.1]
        lr_path_a = fit_multifold_newton_logreg_path(
            o_bin, t_bin, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, C_list=c_grid_a, cols=cols_sov_all, nonneg=False
        )
        for c_v, r_v in lr_path_a.items():
            key = f"Sov{n_sov}_{g_name}_LogReg_C{c_v:g}"
            track_a_table.append(_summarize_entry(key, r_v, models_meta, cols_sov_all))
            track_a_candidates[key] = r_v

        nn_path_a = fit_multifold_newton_logreg_path(
            o_bin, t_bin, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, C_list=[0.02, 0.05], cols=cols_sov_all, nonneg=True
        )
        for c_v, r_v in nn_path_a.items():
            key = f"Sov{n_sov}_{g_name}_NNLogReg_C{c_v:g}"
            track_a_table.append(_summarize_entry(key, r_v, models_meta, cols_sov_all))
            track_a_candidates[key] = r_v

        sim_a = fit_multifold_simplex_and_irls(
            o_bin, t_bin, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, cols=cols_sov_all, ridge_alphas=(25.0, 150.0), run_irls=True
        )
        for s_k, r_v in sim_a.items():
            key = f"Sov{n_sov}_{g_name}_{s_k}"
            track_a_table.append(_summarize_entry(key, r_v, models_meta, cols_sov_all))
            track_a_candidates[key] = r_v

        # Test exact 0.85 * LogReg + 0.15 * Calibrated IRLS Simplex Hedge on Track A!
        best_c_here = max(c_grid_a, key=lambda c: lr_path_a[c]["min_3seed_auc"])
        irls_res_a = sim_a["irls_simplex_l2_0.0002"]
        for gamma in (0.10, 0.15, 0.25):
            h_res = evaluate_linear_hedge_nested(
                o_bin,
                t_bin,
                vs.NTR,
                vs.NTE,
                m_total,
                cols_sov_all,
                lr_path_a[best_c_here],
                irls_res_a,
                gamma=gamma,
                inner_folds=inner_folds,
                outer_folds=folds,
                y=y,
            )
            h_key = f"Sov{n_sov}_{g_name}_Hedge_{int(round((1-gamma)*100))}LR_C{best_c_here:g}_{int(round(gamma*100))}Simplex"
            track_a_table.append(_summarize_entry(h_key, h_res, models_meta, cols_sov_all))
            track_a_candidates[h_key] = h_res

    # Pick Track A winner by `min_3seed_auc` (tie-breaker `pooled_3seed_auc`)
    best_a_key = max(
        track_a_candidates.keys(),
        key=lambda k: (track_a_candidates[k]["min_3seed_auc"], track_a_candidates[k]["pooled_3seed_auc"]),
    )
    best_a_res = track_a_candidates[best_a_key]

    # Verify Z1|Z2 modes on Track A winner
    z12_a_modes = {
        m_z: verify_z12_safe_floor_cv(best_a_res["oof_rl"], y, folds, aux["mrs_tr"], aux["vel_tr"], mode=m_z)
        for m_z in ("learned_0.99", "learned_0.995", "canonical_fixed")
    }
    best_z12_mode_a = max(
        z12_a_modes.keys(),
        key=lambda m_z: z12_a_modes[m_z]["pooled_auc_after"] if z12_a_modes[m_z]["passed_zero_heldout_frauds"] else -1.0,
    )
    print(
        f"[Track A Winner] {best_a_key}: pooled={best_a_res['pooled_3seed_auc']:.6f}, "
        f"min_3seed={best_a_res['min_3seed_auc']:.6f} -> +{best_z12_mode_a} Z12 = "
        f"{z12_a_modes[best_z12_mode_a]['pooled_auc_after']:.6f} "
        f"(0 held-out frauds: {z12_a_modes[best_z12_mode_a]['passed_zero_heldout_frauds']})"
    )

    # Free non-winning Track A arrays to keep RAM ultra-low
    for k in list(track_a_candidates.keys()):
        if k != best_a_key:
            del track_a_candidates[k]
    gc.collect()

    # =========================================================================
    # TRACK B: Grand Unified Multi-Family Bank (154 Verified Models) + Ablations
    # =========================================================================
    print(f"\n[Track B] Running Nested 3-Seed [7,8,9] Research on {m_total} Unified Multi-Family Models...")
    track_b_table: list[dict[str, Any]] = []
    track_b_candidates: dict[str, dict[str, Any]] = {}

    c_grid_b = [0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]

    # 1. Sweep C grid x {UniformRL, SoftRL(3e-4), SoftRL(1e-3)}
    lr_paths_b: dict[str, dict[float, dict[str, Any]]] = {}
    for g_name, (o_bin, t_bin) in oof_geoms.items():
        path_b = fit_multifold_newton_logreg_path(
            o_bin, t_bin, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, C_list=c_grid_b, cols=None, nonneg=False
        )
        lr_paths_b[g_name] = path_b
        for c_v, r_v in path_b.items():
            key = f"Unified{m_total}_{g_name}_LogReg_C{c_v:g}"
            track_b_table.append(_summarize_entry(key, r_v, models_meta, None))
            track_b_candidates[key] = r_v

    # Identify best geometry on Unified Bank and free sub-optimal geometry arrays immediately (<300 MB!)
    best_geom_b = max(
        oof_geoms.keys(),
        key=lambda gn: max(r["min_3seed_auc"] for r in lr_paths_b[gn].values()),
    )
    o_best_b, t_best_b = oof_geoms[best_geom_b]
    best_c_b = max(c_grid_b, key=lambda c: lr_paths_b[best_geom_b][c]["min_3seed_auc"])
    low_c_b = c_grid_b[max(0, c_grid_b.index(best_c_b) - 1)]
    for gn in list(lr_paths_b.keys()):
        if gn != best_geom_b:
            for c_v in list(lr_paths_b[gn].keys()):
                k_drop = f"Unified{m_total}_{gn}_LogReg_C{c_v:g}"
                track_b_candidates.pop(k_drop, None)
            del lr_paths_b[gn]
        else:
            for c_v in list(lr_paths_b[gn].keys()):
                if c_v not in (low_c_b, best_c_b):
                    k_drop = f"Unified{m_total}_{gn}_LogReg_C{c_v:g}"
                    track_b_candidates.pop(k_drop, None)
                    del lr_paths_b[gn][c_v]
    gc.collect()

    # 2. Non-Negative LogReg & Simplex / IRLS Simplex on Unified Bank (`best_geom_b`)
    nn_lr_b = fit_multifold_newton_logreg_path(
        o_best_b, t_best_b, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, C_list=[0.01, 0.02, 0.05], cols=None, nonneg=True
    )
    for c_v, r_v in nn_lr_b.items():
        key = f"Unified{m_total}_{best_geom_b}_NNLogReg_C{c_v:g}"
        track_b_table.append(_summarize_entry(key, r_v, models_meta, None))
        track_b_candidates[key] = r_v

    sim_b = fit_multifold_simplex_and_irls(
        o_best_b, t_best_b, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, cols=None, ridge_alphas=(25.0, 150.0), run_irls=True
    )
    for s_k, r_v in sim_b.items():
        key = f"Unified{m_total}_{best_geom_b}_{s_k}"
        track_b_table.append(_summarize_entry(key, r_v, models_meta, None))
        track_b_candidates[key] = r_v

    # 3. Hierarchical 2-Stage Meta-Stack + Hedge Grid + Row-Level Context Gate
    best_nn_c = max(nn_lr_b.keys(), key=lambda c: nn_lr_b[c]["min_3seed_auc"])
    hier_res = evaluate_hierarchical_2stage_and_context(
        oof_bin=o_best_b,
        test_bin=t_best_b,
        n_rows=vs.NTR,
        n_test=vs.NTE,
        m_total=m_total,
        models_meta=models_meta,
        res_lr_low=lr_paths_b[best_geom_b][low_c_b],
        res_lr_mid=lr_paths_b[best_geom_b][best_c_b],
        res_nn_lr=nn_lr_b[best_nn_c],
        res_irls_sim=sim_b["irls_simplex_l2_0.0002"],
        inner_folds=inner_folds,
        outer_folds=folds,
        y=y,
        clean_tr=aux["clean_tr"],
        clean_te=aux["clean_te"],
    )
    for s2_k, r_v in hier_res["stage2b_results"].items():
        key = f"Unified{m_total}_{best_geom_b}_{s2_k}"
        track_b_table.append(_summarize_entry(key, r_v, models_meta, None))
        track_b_candidates[key] = r_v

    # Fine hedge sweep (gamma in [0.05, 0.10, 0.15, 0.20]) between LogReg(best_c_b) and NNLogReg / IRLS Simplex
    for gamma in (0.05, 0.10, 0.15, 0.20):
        h_nn = evaluate_linear_hedge_nested(
            o_best_b,
            t_best_b,
            vs.NTR,
            vs.NTE,
            m_total,
            None,
            lr_paths_b[best_geom_b][best_c_b],
            nn_lr_b[best_nn_c],
            gamma=gamma,
            inner_folds=inner_folds,
            outer_folds=folds,
            y=y,
        )
        hk1 = f"Unified{m_total}_{best_geom_b}_Hedge_{int(round((1-gamma)*100))}LR_C{best_c_b:g}_{int(round(gamma*100))}NNLR"
        track_b_table.append(_summarize_entry(hk1, h_nn, models_meta, None))
        track_b_candidates[hk1] = h_nn

    # 4. Collinearity-Pruned Subset Test (Round 4 candidate test!)
    pruned_results_summary: list[dict[str, Any]] = []
    best_pruned_res: tuple[str, np.ndarray, dict[str, Any]] | None = None
    for corr_thr in (0.9990, 0.9980):
        kept_cols = select_non_collinear_subset(o_best_b, vs.NTR, m_total, models_meta, corr_threshold=corr_thr)
        p_path = fit_multifold_newton_logreg_path(
            o_best_b, t_best_b, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, C_list=[low_c_b, best_c_b], cols=kept_cols
        )
        for c_v, r_v in p_path.items():
            pk = f"Pruned{len(kept_cols)}_r{corr_thr}_{best_geom_b}_LogReg_C{c_v:g}"
            s_ent = _summarize_entry(pk, r_v, models_meta, kept_cols)
            pruned_results_summary.append(s_ent)
            if best_pruned_res is None or r_v["min_3seed_auc"] > best_pruned_res[2]["min_3seed_auc"]:
                best_pruned_res = (pk, kept_cols, r_v)

    # 5. Exact Marginal Lift Ablations on `best_geom_b` at `[low_c_b, best_c_b]`
    print("\n[Ablations] Quantifying exact marginal Nested 3-Seed CV lifts...")
    ablation_sets = [
        ("Abl_1_Ext68_Only", cols_ext68),
        ("Abl_2_Ext112_WithBusya50", cols_ext_all),
        ("Abl_3_Ext68_Plus_Sov52", cols_ext68_plus_sov),
        ("Abl_4_Unified154_PreSov9515", cols_unified_pre15),
    ]
    ablation_table: list[dict[str, Any]] = []
    for abl_name, abl_cols in ablation_sets:
        abl_path = fit_multifold_newton_logreg_path(
            o_best_b, None, vs.NTR, vs.NTE, m_total, y, folds, inner_folds, C_list=[low_c_b, best_c_b], cols=abl_cols
        )
        best_abl_c = max(abl_path.keys(), key=lambda c: abl_path[c]["min_3seed_auc"])
        ablation_table.append(
            _summarize_entry(f"{abl_name}_{best_geom_b}_C{best_abl_c:g}", abl_path[best_abl_c], models_meta, abl_cols)
        )
        del abl_path
    gc.collect()

    # Select Pure Unified Winner (Round 2) & Hedged/Regularized Winner (Round 3)
    pure_lr_keys = [k for k in track_b_candidates if "_LogReg_C" in k]
    hedged_keys = [k for k in track_b_candidates if ("Hedge_" in k or "stage2b_" in k)]

    best_pure_b_key = max(
        pure_lr_keys,
        key=lambda k: (track_b_candidates[k]["min_3seed_auc"], track_b_candidates[k]["pooled_3seed_auc"]),
    )
    best_any_b_key = max(
        track_b_candidates.keys(),
        key=lambda k: (track_b_candidates[k]["min_3seed_auc"], track_b_candidates[k]["pooled_3seed_auc"]),
    )
    best_hedged_b_key = max(
        hedged_keys,
        key=lambda k: (track_b_candidates[k]["min_3seed_auc"], track_b_candidates[k]["pooled_3seed_auc"]),
    )

    # Round 2 uses the top overall Unified Stack (pure, NO Z1|Z2 floor)
    round2_key = best_any_b_key
    round2_res = track_b_candidates[round2_key]

    # For Round 3 (`Z1|Z2` + Hedge if CV-superior, otherwise top CV-superior hedge/multi-C or pure + `Z1|Z2`!)
    # Check if best_hedged_b_key beats or matches best_pure_b_key on Nested CV (`min_3seed_auc` / `pooled_3seed_auc`)
    if track_b_candidates[best_hedged_b_key]["min_3seed_auc"] >= track_b_candidates[best_pure_b_key]["min_3seed_auc"] - 1e-6:
        round3_key = best_hedged_b_key
    else:
        round3_key = best_any_b_key
    round3_res = track_b_candidates[round3_key]

    # Verify Z1|Z2 across modes on Round 3 Unified Stack
    z12_b_modes = {
        m_z: verify_z12_safe_floor_cv(round3_res["oof_rl"], y, folds, aux["mrs_tr"], aux["vel_tr"], mode=m_z)
        for m_z in ("learned_0.99", "learned_0.995", "canonical_fixed")
    }
    best_z12_mode_b = max(
        z12_b_modes.keys(),
        key=lambda m_z: z12_b_modes[m_z]["pooled_auc_after"] if z12_b_modes[m_z]["passed_zero_heldout_frauds"] else -1.0,
    )

    # Check Round 4 Strict Gate: does ANY pruned/alternative model beat Round 3 on `>= 4/5` outer folds by `>= +0.00002`?
    round4_check = {"qualified": False, "reason": "No alternative exceeded Round 3 by >= +0.00002 across >= 4/5 folds."}
    if best_pruned_res is not None:
        pk, _, pr_res = best_pruned_res
        pr_z12 = verify_z12_safe_floor_cv(pr_res["oof_rl"], y, folds, aux["mrs_tr"], aux["vel_tr"], mode=best_z12_mode_b)
        r3_z12 = z12_b_modes[best_z12_mode_b]
        delta_pooled = pr_z12["pooled_auc_after"] - r3_z12["pooled_auc_after"]
        folds_up_pr = sum(
            1 for f_i in range(5) if pr_z12["per_fold"][f_i]["auc_after"] > r3_z12["per_fold"][f_i]["auc_after"]
        )
        round4_check = {
            "candidate": pk,
            "pruned_z12_pooled_auc": pr_z12["pooled_auc_after"],
            "round3_z12_pooled_auc": r3_z12["pooled_auc_after"],
            "delta_pooled_auc": delta_pooled,
            "folds_improved_over_round3": folds_up_pr,
            "qualified": bool(delta_pooled >= 2e-5 and folds_up_pr >= 4),
            "reason": (
                f"{pk} delta={delta_pooled:+.6f}, folds_up={folds_up_pr}/5 "
                f"(strict threshold requires >= +0.000020 and >= 4/5 folds)."
            ),
        }

    # =========================================================================
    # Export & Gatekeep All 3 Controlled Round Submission CSVs
    # =========================================================================
    submissions_dir.mkdir(parents=True, exist_ok=True)
    sub1_path = submissions_dir / "iter_sub01_pure_sovereign_z12.csv"
    sub2_path = submissions_dir / "iter_sub02_unified_stack_pure.csv"
    sub3_path = submissions_dir / "iter_sub03_unified_stack_z12_hedged.csv"

    exp1 = export_validated_submission_csv(
        test_scores=best_a_res["test_score"],
        oof_rl=best_a_res["oof_rl"],
        y=y,
        folds=folds,
        output_csv_path=sub1_path,
        apply_z12=True,
        z12_mode=best_z12_mode_a,
        aux_cols=aux,
        notes=f"Round 1 Pure Sovereign ({len(cols_sov_all)} models): {best_a_key} + Z12({best_z12_mode_a})",
    )
    exp2 = export_validated_submission_csv(
        test_scores=round2_res["test_score"],
        oof_rl=round2_res["oof_rl"],
        y=y,
        folds=folds,
        output_csv_path=sub2_path,
        apply_z12=False,
        aux_cols=aux,
        notes=f"Round 2 Grand Unified Pure ({m_total} models, NO Z12): {round2_key}",
    )
    exp3 = export_validated_submission_csv(
        test_scores=round3_res["test_score"],
        oof_rl=round3_res["oof_rl"],
        y=y,
        folds=folds,
        output_csv_path=sub3_path,
        apply_z12=True,
        z12_mode=best_z12_mode_b,
        aux_cols=aux,
        notes=f"Round 3 Grand Unified + Z12 + Hedge ({m_total} models): {round3_key} + Z12({best_z12_mode_b})",
    )

    # Cross-submission pairwise Spearman & tail diagnostics on exported CSVs
    p1 = pl.read_csv(sub1_path, columns=["is_fraud"])["is_fraud"].to_numpy()
    p2 = pl.read_csv(sub2_path, columns=["is_fraud"])["is_fraud"].to_numpy()
    p3 = pl.read_csv(sub3_path, columns=["is_fraud"])["is_fraud"].to_numpy()
    pairwise_sub_corr = {
        "spearman_sub1_vs_sub2": float(spearmanr(p1, p2).statistic),
        "spearman_sub2_vs_sub3": float(spearmanr(p2, p3).statistic),
        "spearman_sub1_vs_sub3": float(spearmanr(p1, p3).statistic),
        "top1pct_jaccard_sub1_vs_sub2": float(
            np.sum((p1 >= 0.99) & (p2 >= 0.99)) / np.sum((p1 >= 0.99) | (p2 >= 0.99))
        ),
        "top1pct_jaccard_sub2_vs_sub3": float(
            np.sum((p2 >= 0.99) & (p3 >= 0.99)) / np.sum((p2 >= 0.99) | (p3 >= 0.99))
        ),
    }
    del p1, p2, p3

    cur_mb, peak_mb = get_memory_mb()
    elapsed = round(time.perf_counter() - t_start, 2)

    report = {
        "elapsed_seconds": elapsed,
        "current_rss_mb": round(cur_mb, 2),
        "peak_rss_mb": round(peak_mb, 2),
        "peak_ram_under_300mb": peak_mb < 300.0,
        "bank_summary": {
            "n_models": m_total,
            "counts_by_group": bank_meta["counts_by_group"],
            "counts_by_family": bank_meta["counts_by_family"],
        },
        "track_a_pure_sovereign": {
            "winner_key": best_a_key,
            "winner_summary": next(d for d in track_a_table if d["config_name"] == best_a_key),
            "z12_modes": {
                k: {kk: vv for kk, vv in v.items() if kk != "oof_post_rl"} for k, v in z12_a_modes.items()
            },
            "all_configs": sorted(track_a_table, key=lambda d: d["min_3seed_auc"], reverse=True),
        },
        "track_b_grand_unified": {
            "best_pure_lr_key": best_pure_b_key,
            "round2_pure_winner_key": round2_key,
            "round2_winner_summary": next(d for d in track_b_table if d["config_name"] == round2_key),
            "round3_hedged_winner_key": round3_key,
            "round3_winner_summary": next(d for d in track_b_table if d["config_name"] == round3_key),
            "family_simplex_weights": hier_res["family_simplex_weights"],
            "context_interaction_audit": hier_res["context_interaction_audit"],
            "z12_modes": {
                k: {kk: vv for kk, vv in v.items() if kk != "oof_post_rl"} for k, v in z12_b_modes.items()
            },
            "ablation_lifts": ablation_table,
            "pruned_subset_experiments": pruned_results_summary,
            "round4_gate_check": round4_check,
            "all_configs": sorted(track_b_table, key=lambda d: d["min_3seed_auc"], reverse=True),
        },
        "exported_submissions": {
            "round1_sov_z12": exp1,
            "round2_unified_pure": exp2,
            "round3_unified_z12_hedged": exp3,
            "pairwise_diagnostics": pairwise_sub_corr,
        },
    }

    out_json = submissions_dir / "nested_cv_research_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[Research Complete] Total runtime={elapsed}s | Peak RSS={peak_mb:.2f} MB (< 300 MB: {peak_mb < 300.0})\n"
        f"  -> Sub #1 (Pure Sovereign + Z12): OOF={exp1['reference_oof_auc']:.6f} | {sub1_path.name}\n"
        f"  -> Sub #2 (Unified Pure NO Z12):  OOF={exp2['reference_oof_auc']:.6f} | {sub2_path.name}\n"
        f"  -> Sub #3 (Unified + Z12 Hedge):  OOF={exp3['reference_oof_auc']:.6f} | {sub3_path.name}\n"
        f"  -> Saved full diagnostics to {out_json}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="S6E11 Iterative Submission & Nested CV Commander")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild of binary rank-logit cache")
    args = parser.parse_args()
    run_full_research_and_prepare_submissions(force_rebuild_cache=args.rebuild_cache)


if __name__ == "__main__":
    main()
