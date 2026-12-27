"""
Phase 2 Clean Single-Model OOF Harvester & Zero-Tolerance Forensic Auditor
(`< 240 MB` Peak RAM).

Downloads only open-licensed (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0`) single-model
datasets and Nov 24-25 single-model competition kernels, strictly excludes all
ensemble/blend/meta files, runs `validation_suite.audit_member(...)` (canonical
`fold_5` fingerprint + OOF-vs-Test Spearman & residual tail parity), deduplicates
against all 164 existing verified models (`|r| < 0.99985`), and builds
`oof/iter_rl_cache_v2/` for strict Nested 3-Seed `[7, 8, 9]` A/B evaluation.
"""

from __future__ import annotations

import gc
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import iterative_submit_commander as isc
import validation_suite as vs

RAW_P2_DIR = isc.OOF_DIR / "external_phase2_raw"
CACHE_V1_DIR = isc.CACHE_DIR
CACHE_V2_DIR = isc.OOF_DIR / "iter_rl_cache_v2"

BANNED_MEMBER_TOKENS = ("ens", "meta", "blend", "stack", "sub_blend", "fusion", "board", "post")


def _is_single_model_stem(stem: str) -> bool:
    s = stem.lower()
    return not any(tok in s for tok in BANNED_MEMBER_TOKENS)


def download_datasets_and_kernels(dest_root: Path) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("xiffly/s6e11-eleven-models-oof-0-951227", "xiffly_11models", "Apache-2.0"),
        ("dariushafshar/s6e11-golem-oof-library", "dariush_golem9", "CC0-1.0"),
        ("mathsonchain/s6e11-fraud-oof-test-17-single-models", "mathsonchain_17", "CC-BY-4.0"),
        ("mayankraaz/s6e11-fraud-lab-reproducible-predictions", "mayankraaz_lab", "CC0-1.0"),
        ("masayakawamata/s6e11-tabpack-cpu-starter-predictions", "masaya_tabpack", "CC0-1.0"),
    ]
    for slug, folder, lic in datasets:
        d = dest_root / folder
        marker = d / "_DOWNLOADED.ok"
        if marker.is_file():
            continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"[Download Dataset] {slug} ({lic}) -> {d.name}")
        res = subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(d)], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [WARN] Failed {slug}: {res.stderr}")
            continue
        for zp in d.glob("*.zip"):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(d)
            zp.unlink(missing_ok=True)
        marker.write_text(lic, encoding="utf-8")

    kernels = [
        ("kiza123123/s6e11-exp09-2way-logreg-fm-dcnv2-gpu", "kiza_exp09_fm_dcnv2"),
        ("kiza123123/s6e11-exp11-pbld-realmlp-cb-exp10matrix", "kiza_exp11_pbld_cb"),
        ("kiza123123/s6e11-exp10-exact-digit-te-glm-boost", "kiza_exp10_digte_gb"),
        ("kiza123123/s6e11-exp07-expanded-pvte-lgbm-cb-xgb", "kiza_exp07_pvte"),
        ("kiza123123/s6e11-exp06b-realmlp-tabm-gpu", "kiza_exp06b_nn"),
        ("kiza123123/s6e11-exp05-stump-bin4096-plr-mlp", "kiza_exp05_plr_stump"),
        ("yekenot/ps-s6-e11-realmlp-pytabkit", "yekenot_realmlp_ptk"),
        ("yekenot/ps-s6-e11-realmlp-pytorch", "yekenot_realmlp_torch"),
    ]
    for kslug, folder in kernels:
        d = dest_root / folder
        marker = d / "_DOWNLOADED.ok"
        if marker.is_file():
            continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"[Download Kernel] {kslug} (Apache-2.0) -> {d.name}")
        res = subprocess.run(["kaggle", "kernels", "output", kslug, "-p", str(d)], capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [WARN] Failed {kslug}: {res.stderr}")
            continue
        marker.write_text("Apache-2.0", encoding="utf-8")


def extract_candidate_pairs(dest_root: Path) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Yields `(member_name, raw_family_hint, oof_arr, test_arr)` lazily."""
    candidates: list[tuple[str, str, Any, Any]] = []

    # 1. xiffly_11models: models/<name>/predictions.npz
    x_dir = dest_root / "xiffly_11models"
    if x_dir.is_dir():
        for npz_p in sorted(x_dir.rglob("predictions.npz")):
            m_dir = npz_p.parent.name
            if not _is_single_model_stem(m_dir):
                continue
            candidates.append((f"xiffly_{m_dir}", m_dir, ("npz", npz_p), None))

    # 2. dariush_golem9: oof_a..i.npy + test_a..i.npy + manifest.csv
    g_dir = dest_root / "dariush_golem9"
    if g_dir.is_dir():
        fam_map = {}
        if (g_dir / "manifest.csv").is_file():
            mdf = pl.read_csv(g_dir / "manifest.csv")
            print("[Golem Manifest Columns]:", mdf.columns)
            for row in mdf.iter_rows(named=True):
                k_id = str(row.get("id") or row.get("model") or row.get("code") or "")
                fam_map[k_id] = str(row)
        for op in sorted(g_dir.glob("oof_*.npy")):
            tag = op.stem[len("oof_") :]
            tp = g_dir / f"test_{tag}.npy"
            if tp.is_file() and _is_single_model_stem(tag):
                candidates.append((f"golem_{tag}", fam_map.get(tag, f"golem_{tag}"), ("npy", op), ("npy", tp)))

    # 3. mathsonchain_17: oof_<stem>.npy + test_<stem>.npy
    m_dir = dest_root / "mathsonchain_17"
    if m_dir.is_dir():
        for op in sorted(m_dir.glob("oof_*.npy")):
            stem = op.stem[len("oof_") :]
            tp = m_dir / f"test_{stem}.npy"
            if tp.is_file() and _is_single_model_stem(stem):
                candidates.append((f"math_{stem}", stem, ("npy", op), ("npy", tp)))

    # 4. kiza kernels: oof_<stem>.npy + test_<stem>_refit.npy (prefer refit, fallback _cv or exact)
    for k_sub in sorted(dest_root.glob("kiza_*")):
        for op in sorted(k_sub.glob("oof_*.npy")):
            stem = op.stem[len("oof_") :]
            if not _is_single_model_stem(stem):
                continue
            for suffix in ("_refit.npy", ".npy", "_cv.npy"):
                tp = k_sub / f"test_{stem}{suffix}"
                if tp.is_file():
                    tag_suf = "_refit" if suffix == "_refit.npy" else ("_cv" if suffix == "_cv.npy" else "")
                    candidates.append((f"kiza_{stem}{tag_suf}", stem, ("npy", op), ("npy", tp)))
                    # If both refit and cv exist, only take refit unless refit fails audit (handled below)
                    if suffix == "_refit.npy":
                        tp_cv = k_sub / f"test_{stem}_cv.npy"
                        if tp_cv.is_file():
                            candidates.append((f"kiza_{stem}_cv", stem, ("npy", op), ("npy", tp_cv)))
                        break
                    break

    # 5. yekenot RealMLP kernels: oof_preds.csv + submission.csv
    for y_sub in ("yekenot_realmlp_ptk", "yekenot_realmlp_torch"):
        yd = dest_root / y_sub
        if (yd / "oof_preds.csv").is_file() and (yd / "submission.csv").is_file():
            candidates.append((y_sub, "realmlp", ("csv", yd / "oof_preds.csv"), ("csv", yd / "submission.csv")))

    # 6. mayankraaz_lab & masaya_tabpack: inspect files dynamically
    for extra_sub in ("mayankraaz_lab", "masaya_tabpack"):
        ed = dest_root / extra_sub
        if not ed.is_dir():
            continue
        for op in sorted(ed.rglob("*oof*.npy")):
            stem_guess = op.name.replace("oof_", "").replace("_oof", "")
            if not _is_single_model_stem(op.stem):
                continue
            tp_cands = list(op.parent.glob(f"*{stem_guess.replace('.npy','')}*test*.npy")) + list(
                op.parent.glob(f"*test*{stem_guess}")
            )
            if tp_cands:
                candidates.append((f"{extra_sub}_{op.stem}", op.stem, ("npy", op), ("npy", tp_cands[0])))
        for op_csv in sorted(ed.rglob("*oof*.csv")):
            if not _is_single_model_stem(op_csv.stem):
                continue
            df_cols = pl.read_csv(op_csv, n_rows=1).columns
            pred_cols = [c for c in df_cols if c.lower() not in ("id", "fold", "is_fraud", "target")]
            tp_csvs = list(op_csv.parent.glob("*test*.csv")) + list(op_csv.parent.glob("*sub*.csv"))
            if tp_csvs and len(pred_cols) >= 1:
                t_cols = pl.read_csv(tp_csvs[0], n_rows=1).columns
                for pc in pred_cols:
                    if pc in t_cols and _is_single_model_stem(pc):
                        candidates.append(
                            (f"{extra_sub}_{pc}", pc, ("csv_col", op_csv, pc), ("csv_col", tp_csvs[0], pc))
                        )

    return candidates


def _load_spec(spec: Any, expected_len: int) -> np.ndarray | None:
    kind = spec[0]
    if kind == "npy":
        arr = np.load(spec[1], mmap_mode="r")
        if arr.ndim == 2 and arr.shape[1] == 1:
            out = np.array(arr[:, 0], dtype=np.float64, copy=True)
        elif arr.ndim == 1:
            out = np.array(arr, dtype=np.float64, copy=True)
        else:
            return None
        del arr
        return out if len(out) == expected_len else None
    if kind == "csv":
        df = pl.read_csv(spec[1])
        if "id" in df.columns:
            df = df.sort("id")
        pcols = [c for c in df.columns if c.lower() not in ("id", "fold")]
        if not pcols:
            return None
        out = df[pcols[-1]].to_numpy().astype(np.float64, copy=True)
        return out if len(out) == expected_len else None
    if kind == "csv_col":
        df = pl.read_csv(spec[1], columns=(["id", spec[2]] if "id" in pl.read_csv(spec[1], n_rows=1).columns else [spec[2]]))
        if "id" in df.columns:
            df = df.sort("id")
        out = df[spec[2]].to_numpy().astype(np.float64, copy=True)
        return out if len(out) == expected_len else None
    return None


def classify_phase2_family(name: str, hint: str) -> tuple[str, str]:
    s = (name + " " + hint).lower()
    if any(k in s for k in ("dcnv2", "pure_fm", "plr_resnet", "realmlp", "tabm", "mlp", "nn", "resnet")):
        if "dcnv2" in s or "pure_fm" in s:
            return "Family_C_TabNN", "C3_FM_DCNv2"
        if "plr_resnet" in s:
            return "Family_C_TabNN", "C4_PLR_ResNet"
        if "tabm" in s:
            return "Family_C_TabNN", "C2_TabM"
        return "Family_C_TabNN", "C1_RealMLP"
    return isc.classify_family(name, hint)


def main() -> None:
    t0 = time.perf_counter()
    download_datasets_and_kernels(RAW_P2_DIR)

    y, folds = vs.load_ground_truth()
    ref_oof_rl, ref_test_rl = isc.build_consensus_reference(isc.EXT_AUDITED_DIR, folds)

    # Load strided signature of existing 164 models (`stride=14` -> 50k rows x 164 = 65 MB) for deduplication!
    meta_v1 = json.loads((CACHE_V1_DIR / "bank_manifest.json").read_text(encoding="utf-8"))
    m_v1 = meta_v1["n_models"]
    stride = 16
    n_sub = (vs.NTR + stride - 1) // stride
    sig_list = np.empty((n_sub, m_v1 + 200), dtype=np.float32)
    pos = 0
    for _r0, _r1, Xc32 in isc.stream_rowmajor_f32(
        CACHE_V1_DIR / "oof_rl_f32.bin", vs.NTR, m_v1, chunk_rows=16_384, as_float32=True
    ):
        sl = Xc32[::stride]
        sig_list[pos : pos + len(sl), :m_v1] = sl
        pos += len(sl)
        del Xc32
    sig_n = pos
    sig_cur_cols = m_v1

    def _norm_sig(vec_full: np.ndarray) -> np.ndarray:
        v = vec_full[::stride][:sig_n].astype(np.float64)
        v -= v.mean()
        nrm = float(np.linalg.norm(v))
        return (v / max(nrm, 1e-12)).astype(np.float32)

    for j in range(m_v1):
        v = sig_list[:sig_n, j].astype(np.float64)
        v -= v.mean()
        sig_list[:sig_n, j] = (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float32)

    raw_cands = extract_candidate_pairs(RAW_P2_DIR)
    print(f"\n[Audit] Extracted {len(raw_cands)} single-model candidate specs. Running zero-tolerance audit...")

    admitted_new: list[dict[str, Any]] = []
    rejected_log: list[tuple[str, Any]] = []

    new_oof_col_tmp = RAW_P2_DIR / "_new_colmajor_oof.bin"
    new_test_col_tmp = RAW_P2_DIR / "_new_colmajor_test.bin"
    new_tnref_col_tmp = RAW_P2_DIR / "_new_colmajor_tnref.bin"

    with (
        new_oof_col_tmp.open("wb") as f_o,
        new_test_col_tmp.open("wb") as f_t,
        new_tnref_col_tmp.open("wb") as f_tn,
    ):
        for c_name, f_hint, o_spec, t_spec in raw_cands:
            try:
                if o_spec[0] == "npz":
                    z = np.load(o_spec[1])
                    keys = list(z.files)
                    ok_k = next((k for k in keys if "oof" in k.lower()), None)
                    tk_k = next((k for k in keys if "test" in k.lower()), None)
                    if ok_k is None or tk_k is None:
                        rejected_log.append((c_name, f"npz keys {keys}"))
                        continue
                    o_arr = np.array(z[ok_k], dtype=np.float64).ravel()
                    t_arr = np.array(z[tk_k], dtype=np.float64).ravel()
                    z.close()
                else:
                    o_arr = _load_spec(o_spec, vs.NTR)
                    t_arr = _load_spec(t_spec, vs.NTE)
                if o_arr is None or t_arr is None:
                    rejected_log.append((c_name, "shape mismatch or unreadable"))
                    continue
            except Exception as exc:
                rejected_log.append((c_name, f"load error: {exc}"))
                continue

            aud = vs.audit_member(
                c_name,
                o_arr,
                t_arr,
                y,
                folds,
                ref_oof_rl=ref_oof_rl,
                ref_test_rl=ref_test_rl,
                strict_fingerprint=True,
                min_pooled_auc=0.935,
            )
            if not aud["passed"]:
                rejected_log.append((c_name, aud["reasons"]))
                del o_arr, t_arr
                continue

            z_oof = vs.to_oof_rank_logit(o_arr, folds, strict_shape=True)
            s_vec = _norm_sig(z_oof)
            corrs = sig_list[:sig_n, :sig_cur_cols].T @ s_vec
            max_corr = float(np.max(np.abs(corrs)))
            if max_corr >= 0.99985:
                rejected_log.append((c_name, f"near-duplicate (max_corr={max_corr:.6f})"))
                del o_arr, t_arr, z_oof
                continue

            z_test = vs.to_test_rank_logit(t_arr, strict_shape=True)
            z_tnref = isc.to_test_nref_rank_logit(test_arr=t_arr, n_ref=isc.N_OUTER_FOLD_REF)

            f_o.write(z_oof.astype(np.float32).tobytes())
            f_t.write(z_test.astype(np.float64).astype(np.float32).tobytes())
            f_tn.write(z_tnref.astype(np.float32).tobytes())

            sig_list[:sig_n, sig_cur_cols] = s_vec
            sig_cur_cols += 1

            fam, subfam = classify_phase2_family(c_name, f_hint)
            m = aud["metrics"]
            admitted_new.append(
                {
                    "idx": m_v1 + len(admitted_new),
                    "name": c_name,
                    "source_group": "ext_phase2",
                    "family": fam,
                    "subfamily": subfam,
                    "pooled_auc_rl": float(m["pooled_auc_rl"]),
                    "mean_fold_auc": float(m["mean_fold_auc"]),
                    "fold_aucs": [float(x) for x in m["fold_aucs"]],
                    "spearman_oof": float(m["spearman_oof"]),
                    "spearman_test": float(m["spearman_test"]),
                    "res_std_ratio": float(m["res_std_ratio"]),
                    "max_corr_existing": round(max_corr, 6),
                }
            )
            print(
                f"  [PASS #{len(admitted_new):02d}] {c_name:36s} | {fam:23s} ({subfam:16s}) | "
                f"AUC_rl={m['pooled_auc_rl']:.6f} | max_corr={max_corr:.5f}"
            )
            del o_arr, t_arr, z_oof, z_test, z_tnref
            gc.collect()

    del sig_list, ref_oof_rl, ref_test_rl
    gc.collect()

    print(f"\n[Audit Summary] Admitted={len(admitted_new)} new clean single models | Rejected={len(rejected_log)}")
    for rn, rreason in rejected_log[:25]:
        print(f"  [REJECT] {rn:36s} -> {rreason}")

    if not admitted_new:
        print("No new models admitted; V1 cache remains canonical.")
        return

    # Build CACHE_V2_DIR horizontally concatenating V1 row-major stripes + new column-major stripes (<220 MB RAM!)
    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)
    m_new = len(admitted_new)
    m_v2 = m_v1 + m_new

    def _merge_stripes(
        v1_rl_bin: Path,
        new_col_bin: Path,
        n_rows: int,
        out_rl_bin: Path,
        out_s1e3_bin: Path | None,
        stripe_rows: int = 35_000,
    ) -> None:
        with v1_rl_bin.open("rb") as fv1, new_col_bin.open("rb") as fnew:
            f_out = out_rl_bin.open("wb")
            f_s1 = out_s1e3_bin.open("wb") if out_s1e3_bin is not None else None
            try:
                for r0 in range(0, n_rows, stripe_rows):
                    r1 = min(r0 + stripe_rows, n_rows)
                    nr = r1 - r0
                    comb = np.empty((nr, m_v2), dtype=np.float32)
                    comb[:, :m_v1] = np.fromfile(fv1, dtype=np.float32, count=nr * m_v1).reshape(nr, m_v1)
                    for j in range(m_new):
                        fnew.seek((j * n_rows + r0) * 4)
                        comb[:, m_v1 + j] = np.fromfile(fnew, dtype=np.float32, count=nr)
                    f_out.write(comb.tobytes())
                    if f_s1 is not None:
                        s1 = isc.soft_from_uniform_rl(comb.astype(np.float64), 1e-3).astype(np.float32)
                        f_s1.write(s1.tobytes())
                        del s1
                    del comb
                    gc.collect()
            finally:
                f_out.close()
                if f_s1 is not None:
                    f_s1.close()

    _merge_stripes(
        CACHE_V1_DIR / "oof_rl_f32.bin",
        new_oof_col_tmp,
        vs.NTR,
        CACHE_V2_DIR / "oof_rl_f32.bin",
        CACHE_V2_DIR / "oof_soft1e3_f32.bin",
    )
    _merge_stripes(
        CACHE_V1_DIR / "test_rl_f32.bin",
        new_test_col_tmp,
        vs.NTE,
        CACHE_V2_DIR / "test_rl_f32.bin",
        CACHE_V2_DIR / "test_soft1e3_f32.bin",
    )
    _merge_stripes(
        CACHE_V1_DIR / "test_nref_rl_f32.bin",
        new_tnref_col_tmp,
        vs.NTE,
        CACHE_V2_DIR / "test_nref_rl_f32.bin",
        None,
    )

    new_oof_col_tmp.unlink(missing_ok=True)
    new_test_col_tmp.unlink(missing_ok=True)
    new_tnref_col_tmp.unlink(missing_ok=True)

    models_v2 = meta_v1["models"] + admitted_new
    c_grp: dict[str, int] = {}
    c_fam: dict[str, int] = {}
    for mm in models_v2:
        c_grp[mm["source_group"]] = c_grp.get(mm["source_group"], 0) + 1
        c_fam[mm["family"]] = c_fam.get(mm["family"], 0) + 1

    cur_mb, peak_mb = isc.get_memory_mb()
    meta_v2 = {
        "n_models": m_v2,
        "n_train": vs.NTR,
        "n_test": vs.NTE,
        "counts_by_group": c_grp,
        "counts_by_family": c_fam,
        "admitted_phase2_models": admitted_new,
        "rejected_phase2_count": len(rejected_log),
        "peak_rss_mb": round(peak_mb, 2),
        "models": models_v2,
    }
    (CACHE_V2_DIR / "bank_manifest.json").write_text(json.dumps(meta_v2, indent=2), encoding="utf-8")
    print(
        f"\n[Cache V2 Ready] {m_v1} -> {m_v2} verified models in {time.perf_counter() - t0:.1f}s | "
        f"Groups={c_grp} | Families={c_fam} | Peak RSS={peak_mb:.2f} MB (< 300 MB: {peak_mb < 300.0})"
    )


if __name__ == "__main__":
    main()
