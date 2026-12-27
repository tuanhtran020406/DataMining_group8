"""
Deep Data Mining & Generative Forensic EDA Statistics Engine
Competition: Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)
Strict Constraint: Peak RSS < 150 MB via single-thread Polars columnar reads (memory_map=False),
chunked CSV string streaming, pure NumPy/Math, and gc.collect().
"""

from __future__ import annotations

import os

# Must restrict Polars thread pool & mimalloc arena retention BEFORE importing polars
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["MIMALLOC_PURGE_DELAY"] = "0"

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import psutil

PROC = psutil.Process(os.getpid())
PEAK_RSS_MB = 0.0


def release_working_set() -> None:
    """Trigger Python GC; with MIMALLOC_PURGE_DELAY=0 Polars releases freed pages natively."""
    gc.collect()


def track_ram(tag: str = "") -> float:
    global PEAK_RSS_MB
    rss_mb = PROC.memory_info().rss / (1024.0 * 1024.0)
    if rss_mb > PEAK_RSS_MB:
        PEAK_RSS_MB = rss_mb
    if tag:
        print(f"[RAM] {tag:44s}: current={rss_mb:6.2f} MB | peak={PEAK_RSS_MB:6.2f} MB")
    return rss_mb


def gammaincc_reg(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) for exact chi-square p-values without scipy."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        del_s = s
        for _ in range(300):
            ap += 1.0
            del_s *= x / ap
            s += del_s
            if abs(del_s) < abs(s) * 1e-15:
                break
        p = s * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    else:
        b = x + 1.0 - a
        c = 1.0 / 1e-30
        d = 1.0 / b
        h = d
        for i in range(1, 300):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            del_h = d * c
            h *= del_h
            if abs(del_h - 1.0) < 1e-15:
                break
        q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
        return max(0.0, min(1.0, q))


def chi2_sf(chi2_val: float, df: int) -> float:
    if chi2_val <= 0.0 or df <= 0:
        return 1.0
    return gammaincc_reg(0.5 * df, 0.5 * chi2_val)


def chi2_from_contingency(ct: np.ndarray) -> tuple[float, float, int]:
    """Exact Pearson Chi-square & p-value on R x C contingency table."""
    row_sums = ct.sum(axis=1, keepdims=True).astype(np.float64)
    col_sums = ct.sum(axis=0, keepdims=True).astype(np.float64)
    total = float(ct.sum())
    expected = (row_sums @ col_sums) / max(total, 1.0)
    mask = expected > 0
    chi2_val = float(np.sum(((ct[mask] - expected[mask]) ** 2) / expected[mask]))
    df = (int((row_sums.ravel() > 0).sum()) - 1) * (int((col_sums.ravel() > 0).sum()) - 1)
    pval = chi2_sf(chi2_val, max(df, 1))
    return chi2_val, pval, df


def exact_roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with exact half-tie handling in low memory."""
    order = np.argsort(score, kind="mergesort")
    s_sorted = score[order]
    y_sorted = y[order]
    diff = np.empty(len(s_sorted), dtype=np.bool_)
    diff[0] = True
    diff[1:] = s_sorted[1:] != s_sorted[:-1]
    idx = np.flatnonzero(diff)
    counts = np.diff(np.append(idx, len(s_sorted))).astype(np.float64)
    pos = np.add.reduceat(y_sorted.astype(np.float64), idx)
    neg = counts - pos
    cum_neg_before = np.cumsum(neg) - neg
    u_stat = float(np.sum(pos * (cum_neg_before + 0.5 * neg)))
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    del order, s_sorted, y_sorted, diff, idx
    return u_stat / (n_pos * n_neg)


def exact_auc_from_grouped_df(gdf: pl.DataFrame, col: str) -> float:
    """Compute exact ROC-AUC directly from Polars grouped (val, n, pos) sorted by val."""
    gdf = gdf.sort(col)
    n_arr = gdf["n"].to_numpy().astype(np.float64)
    pos = gdf["pos"].to_numpy().astype(np.float64)
    neg = n_arr - pos
    cum_neg_before = np.cumsum(neg) - neg
    u_stat = float(np.sum(pos * (cum_neg_before + 0.5 * neg)))
    return u_stat / (float(pos.sum()) * float(neg.sum()))


def iv_mi_cramers_from_counts(n_arr: np.ndarray, pos_arr: np.ndarray) -> dict[str, float]:
    """Compute Information Value (IV), Mutual Information (nats & bits), Chi2, p-value, Cramer's V."""
    neg_arr = n_arr - pos_arr
    N = float(n_arr.sum())
    P = float(pos_arr.sum())
    M = float(neg_arr.sum())
    B = len(n_arr)
    d1 = (pos_arr + 0.5) / (P + 0.5 * B)
    d0 = (neg_arr + 0.5) / (M + 0.5 * B)
    iv = float(np.sum((d1 - d0) * np.log(d1 / d0)))

    mi_nats = 0.0
    py1 = P / N
    py0 = M / N
    for i in range(B):
        ni = float(n_arr[i])
        if ni <= 0:
            continue
        px = ni / N
        p1 = float(pos_arr[i]) / N
        p0 = float(neg_arr[i]) / N
        if p1 > 0:
            mi_nats += p1 * math.log(p1 / (px * py1))
        if p0 > 0:
            mi_nats += p0 * math.log(p0 / (px * py0))
    mi_bits = mi_nats / math.log(2.0)

    ct = np.column_stack([neg_arr, pos_arr])
    chi2_val, pval, df = chi2_from_contingency(ct)
    cramers_v = math.sqrt(chi2_val / max(N, 1.0))
    return {
        "iv": iv,
        "mi_nats": mi_nats,
        "mi_bits": mi_bits,
        "chi2": chi2_val,
        "pval": pval,
        "df": df,
        "cramers_v": cramers_v,
    }


def oof_te_auc(codes: np.ndarray, y: np.ndarray, folds: np.ndarray, n_cats: int, smooth: float = 20.0) -> float:
    """5-Fold OOF Empirical Bayes Target Encoding ROC-AUC using fast int32 bincount."""
    oof = np.empty(len(y), dtype=np.float64)
    yf = y.astype(np.float64)
    for f in range(5):
        va = folds == f
        tr = ~va
        c_tr = codes[tr]
        y_tr = yf[tr]
        prior = float(y_tr.mean())
        cnt = np.bincount(c_tr, minlength=n_cats).astype(np.float64)
        pos = np.bincount(c_tr, weights=y_tr, minlength=n_cats)
        te_map = (pos + smooth * prior) / (cnt + smooth)
        oof[va] = te_map[codes[va]]
    auc = exact_roc_auc(y, oof)
    del oof, yf
    return auc


def point_biserial(x: np.ndarray, y: np.ndarray) -> float:
    xf = x.astype(np.float64)
    yf = y.astype(np.float64)
    mx = float(xf.mean())
    my = float(yf.mean())
    vx = float(np.mean((xf - mx) ** 2))
    vy = float(np.mean((yf - my) ** 2))
    if vx <= 0 or vy <= 0:
        return 0.0
    cov = float(np.mean((xf - mx) * (yf - my)))
    return cov / math.sqrt(vx * vy)


def read_pq_cols(path: Path, cols: list[str]) -> pl.DataFrame:
    return pl.scan_parquet(path).select(cols).collect()


def stream_csv_raw_float_forensics(
    train_csv: Path,
    test_csv: Path,
    orig_csv: Path,
    float_cols: list[str],
    y_tr: np.ndarray,
) -> list[dict[str, Any]]:
    """Stream CSV float columns one-by-one via Polars lazy scan_csv(low_memory=True) in < 65 MB RSS."""
    n_tr = len(y_tr)
    out = []
    for col in float_cols:
        s_tr_str = pl.scan_csv(train_csv, low_memory=True, schema_overrides={col: pl.String}).select(col).collect()[col]
        s_te_str = pl.scan_csv(test_csv, low_memory=True, schema_overrides={col: pl.String}).select(col).collect()[col]
        s_or_str = pl.scan_csv(orig_csv, low_memory=True, schema_overrides={col: pl.String}).select(col).collect()[col]

        uniq_str_tr = int(s_tr_str.n_unique())
        uniq_flt_tr = int(s_tr_str.cast(pl.Float64).n_unique())
        uniq_str_te = int(s_te_str.n_unique())
        uniq_flt_te = int(s_te_str.cast(pl.Float64).n_unique())
        uniq_str_or = int(s_or_str.n_unique())
        uniq_flt_or = int(s_or_str.cast(pl.Float64).n_unique())

        dec_part = s_tr_str.str.split(".").list.get(1, null_on_oob=True).fill_null("")
        dec_len = dec_part.str.len_chars().to_numpy()
        ends_zero_2dec = (dec_len == 2) & dec_part.str.ends_with("0").to_numpy()
        is_0dec = dec_len == 0
        is_1dec = dec_len == 1
        is_1dec_zero = is_1dec & (dec_part == "0").to_numpy()
        is_1dec_nz = is_1dec & (dec_part != "0").to_numpy()
        is_2dec = dec_len == 2
        is_2dec_nz = is_2dec & (~ends_zero_2dec)

        def sub_stats(mask: np.ndarray) -> dict[str, Any]:
            cnt = int(mask.sum())
            pos = int(y_tr[mask].sum()) if cnt > 0 else 0
            return {
                "n_tr": cnt,
                "share_pct": 100.0 * cnt / n_tr,
                "pos_tr": pos,
                "fraud_rate_pct": 100.0 * pos / cnt if cnt > 0 else 0.0,
            }

        out.append({
            "feature": col,
            "uniq_str_tr": uniq_str_tr,
            "uniq_flt_tr": uniq_flt_tr,
            "extra_string_states_tr": uniq_str_tr - uniq_flt_tr,
            "uniq_str_te": uniq_str_te,
            "uniq_flt_te": uniq_flt_te,
            "extra_string_states_te": uniq_str_te - uniq_flt_te,
            "uniq_str_or": uniq_str_or,
            "uniq_flt_or": uniq_flt_or,
            "fmt_0dec": sub_stats(is_0dec),
            "fmt_1dec_all": sub_stats(is_1dec),
            "fmt_1dec_dot0": sub_stats(is_1dec_zero),
            "fmt_1dec_nonzero": sub_stats(is_1dec_nz),
            "fmt_2dec_all": sub_stats(is_2dec),
            "fmt_2dec_trailing0": sub_stats(ends_zero_2dec),
            "fmt_2dec_nonzero": sub_stats(is_2dec_nz),
            "matched_collision_floats_count": uniq_str_tr - uniq_flt_tr,
        })
        del s_tr_str, s_te_str, s_or_str, dec_part, dec_len
        gc.collect()
    return out


def main() -> None:
    t0 = time.time()
    track_ram("startup")

    BASE = Path(__file__).resolve().parents[1]
    DATA = BASE / "data"
    OUT_JSON = BASE / "eda" / "deep_data_mining_stats.json"

    TRAIN_PQ = DATA / "train.parquet"
    TEST_PQ = DATA / "test.parquet"
    FOLDS_PQ = DATA / "folds.parquet"
    ORIG_CSV = DATA / "original" / "credit_card_fraud_2026.csv"
    TRAIN_CSV = DATA / "train.csv"
    TEST_CSV = DATA / "test.csv"

    FLOAT_COLS = [
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
        "velocity_score",
        "merchant_risk_score",
    ]
    INT_COLS = [
        "txn_count_last_24h",
        "card_age_months",
        "customer_age",
        "cvv_retry_count",
        "time_of_day_hour",
        "day_of_week",
        "prior_disputes",
    ]
    CAT_COLS = [
        "merchant_category",
        "card_type",
        "auth_method",
        "channel",
        "device_type",
    ]
    BOOL_COLS = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    ALL_24 = FLOAT_COLS + INT_COLS + CAT_COLS + BOOL_COLS

    y_tr = read_pq_cols(TRAIN_PQ, ["is_fraud"])["is_fraud"].to_numpy().astype(np.int8)
    folds = read_pq_cols(FOLDS_PQ, ["fold_5"])["fold_5"].to_numpy().astype(np.int8)
    orig_df = pl.read_csv(ORIG_CSV, low_memory=True)
    y_or = orig_df["is_fraud"].to_numpy().astype(np.int8)

    n_tr = int(len(y_tr))
    pos_tr = int(y_tr.sum())
    prior_tr = pos_tr / n_tr
    n_te = int(read_pq_cols(TEST_PQ, ["id"]).height)
    n_or = int(len(y_or))
    pos_or = int(y_or.sum())
    prior_or = pos_or / n_or

    release_working_set()
    track_ram("loaded targets + folds + orig 20k")

    results: dict[str, Any] = {
        "meta": {
            "n_train": n_tr,
            "pos_train": pos_tr,
            "neg_train": n_tr - pos_tr,
            "prior_train": prior_tr,
            "imbalance_ratio": (n_tr - pos_tr) / pos_tr,
            "n_test": n_te,
            "n_total_comp": n_tr + n_te,
            "n_orig": n_or,
            "pos_orig": pos_or,
            "neg_orig": n_or - pos_or,
            "prior_orig": prior_or,
        }
    }

    # =========================================================================
    # STEP 1 & 2: ALL 24 FEATURES QUALITY, CARDINALITY, REPETITION & UNIVARIATE POWER
    # =========================================================================
    feature_quality_table = []
    univariate_ranking = []

    for col in ALL_24:
        s_tr = read_pq_cols(TRAIN_PQ, [col])[col]
        s_te = read_pq_cols(TEST_PQ, [col])[col]
        s_or = orig_df[col]

        dtype_name = str(s_tr.dtype)
        null_tr = int(s_tr.null_count())
        null_te = int(s_te.null_count())
        null_or = int(s_or.null_count())

        u_tr = int(s_tr.n_unique())
        u_te = int(s_te.n_unique())
        u_or = int(s_or.n_unique())
        u_all = int(pl.concat([s_tr, s_te]).n_unique())

        tr_uniq_imp = s_tr.unique().implode()
        or_uniq_imp = s_or.unique().implode()
        te_row_in_tr_pct = 100.0 * float(s_te.is_in(tr_uniq_imp).mean())
        te_val_in_tr_pct = 100.0 * float(s_te.unique().is_in(tr_uniq_imp).mean())
        tr_row_in_or_pct = 100.0 * float(s_tr.is_in(or_uniq_imp).mean())

        vc_all = pl.concat([s_tr.to_frame(), s_te.to_frame()]).group_by(col).len()
        ge20_imp = vc_all.filter(pl.col("len") >= 20)[col].implode()
        tr_ge20_pct = 100.0 * float(s_tr.is_in(ge20_imp).mean())
        median_support_all = float(vc_all["len"].median())
        del vc_all, ge20_imp, tr_uniq_imp, or_uniq_imp

        if col in FLOAT_COLS:
            fgroup = "Continuous Float"
        elif col in INT_COLS:
            fgroup = "Discrete Int"
        elif col in CAT_COLS:
            fgroup = "Categorical"
        else:
            fgroup = "Boolean Flag"

        row_q: dict[str, Any] = {
            "feature": col,
            "group": fgroup,
            "dtype": dtype_name,
            "null_pct_all": 0.0 if (null_tr + null_te + null_or == 0) else 100.0 * (null_tr + null_te) / (n_tr + n_te),
            "uniq_orig_20k": u_or,
            "uniq_train_700k": u_tr,
            "uniq_test_300k": u_te,
            "uniq_comp_1m": u_all,
            "te_row_in_tr_pct": te_row_in_tr_pct,
            "te_val_in_tr_pct": te_val_in_tr_pct,
            "tr_row_in_or_pct": tr_row_in_or_pct,
            "tr_support_ge20_pct": tr_ge20_pct,
            "median_value_support_1m": median_support_all,
        }

        if col in FLOAT_COLS or col in INT_COLS:
            arr_tr = s_tr.to_numpy().astype(np.float64)
            arr_te = s_te.to_numpy().astype(np.float64)
            arr_or = s_or.to_numpy().astype(np.float64)
            q_tr = np.percentile(arr_tr, [25, 50, 75, 95, 99])
            q_or = np.percentile(arr_or, [50, 99])
            mean_tr = float(arr_tr.mean())
            std_tr = float(arr_tr.std())
            skew_tr = float(np.mean(((arr_tr - mean_tr) / max(std_tr, 1e-12)) ** 3))
            row_q.update({
                "mean_tr": mean_tr,
                "std_tr": std_tr,
                "min_tr": float(arr_tr.min()),
                "p25_tr": float(q_tr[0]),
                "p50_tr": float(q_tr[1]),
                "p75_tr": float(q_tr[2]),
                "p95_tr": float(q_tr[3]),
                "p99_tr": float(q_tr[4]),
                "max_tr": float(arr_tr.max()),
                "skew_tr": skew_tr,
                "mean_te": float(arr_te.mean()),
                "min_te": float(arr_te.min()),
                "max_te": float(arr_te.max()),
                "mean_or": float(arr_or.mean()),
                "std_or": float(arr_or.std()),
                "min_or": float(arr_or.min()),
                "p50_or": float(q_or[0]),
                "p99_or": float(q_or[1]),
                "max_or": float(arr_or.max()),
            })
            del arr_te, arr_or
        elif col in BOOL_COLS:
            arr_tr = s_tr.to_numpy().astype(np.float64)
            arr_te = s_te.to_numpy().astype(np.float64)
            arr_or = s_or.to_numpy().astype(np.float64)
            mean_tr = float(arr_tr.mean())
            std_tr = float(arr_tr.std())
            skew_tr = float(np.mean(((arr_tr - mean_tr) / max(std_tr, 1e-12)) ** 3))
            row_q.update({
                "mean_tr": mean_tr,
                "std_tr": std_tr,
                "min_tr": 0.0,
                "p25_tr": float(np.percentile(arr_tr, 25)),
                "p50_tr": float(np.percentile(arr_tr, 50)),
                "p75_tr": float(np.percentile(arr_tr, 75)),
                "p99_tr": float(np.percentile(arr_tr, 99)),
                "max_tr": 1.0,
                "skew_tr": skew_tr,
                "mean_te": float(arr_te.mean()),
                "mean_or": float(arr_or.mean()),
            })
            del arr_te, arr_or
        else:
            vc_tr = s_tr.value_counts().sort("count", descending=True)
            top_cat = str(vc_tr[col][0])
            top_pct = 100.0 * float(vc_tr["count"][0]) / n_tr
            row_q.update({
                "mode_tr": top_cat,
                "mode_pct_tr": top_pct,
            })

        feature_quality_table.append(row_q)

        # Univariate Predictive Power
        cat_df = pl.DataFrame({col: s_tr, "y": y_tr})
        gdf = cat_df.group_by(col).agg([
            pl.len().alias("n"),
            pl.col("y").sum().alias("pos"),
        ]).sort(col)

        uniq_vals = gdf[col]
        code_df = pl.DataFrame({col: s_tr}).join(
            pl.DataFrame({col: uniq_vals, "code": np.arange(len(uniq_vals), dtype=np.int32)}),
            on=col,
            how="left",
        )
        codes = code_df["code"].to_numpy()
        oof_val_te_auc = oof_te_auc(codes, y_tr, folds, len(uniq_vals), smooth=20.0)
        del code_df, codes

        if col in FLOAT_COLS or col in INT_COLS or col in BOOL_COLS:
            raw_auc = exact_auc_from_grouped_df(gdf, col)
            abs_auc = max(raw_auc, 1.0 - raw_auc)
            sign = "+" if raw_auc >= 0.5 else "-"
            r_pb = point_biserial(arr_tr, y_tr)
            del arr_tr

            if col in FLOAT_COLS or u_tr > 25:
                arr_v = s_tr.to_numpy()
                edges = np.unique(np.percentile(arr_v, np.linspace(0, 100, 11)))
                bins = np.searchsorted(edges[1:-1], arr_v, side="right")
                n_bins = len(edges) - 1
                b_n = np.bincount(bins, minlength=n_bins).astype(np.float64)
                b_pos = np.bincount(bins, weights=y_tr.astype(np.float64), minlength=n_bins)
                stats_iv = iv_mi_cramers_from_counts(b_n, b_pos)
                bin_desc = f"{n_bins} deciles"
                del arr_v, bins
            else:
                b_n = gdf["n"].to_numpy().astype(np.float64)
                b_pos = gdf["pos"].to_numpy().astype(np.float64)
                stats_iv = iv_mi_cramers_from_counts(b_n, b_pos)
                bin_desc = f"{len(b_n)} exact levels"
        else:
            raw_auc = oof_val_te_auc
            abs_auc = max(raw_auc, 1.0 - raw_auc)
            sign = "cat (5F-OOF)"
            r_pb = None
            b_n = gdf["n"].to_numpy().astype(np.float64)
            b_pos = gdf["pos"].to_numpy().astype(np.float64)
            stats_iv = iv_mi_cramers_from_counts(b_n, b_pos)
            bin_desc = f"{len(b_n)} categories"

        univariate_ranking.append({
            "feature": col,
            "group": fgroup,
            "raw_auc": raw_auc,
            "univariate_auc": abs_auc,
            "direction": sign,
            "oof_exact_val_te_auc": oof_val_te_auc,
            "non_linear_te_gain": oof_val_te_auc - abs_auc,
            "iv": stats_iv["iv"],
            "mi_nats": stats_iv["mi_nats"],
            "mi_bits": stats_iv["mi_bits"],
            "cramers_v": stats_iv["cramers_v"],
            "point_biserial_r": r_pb,
            "chi2": stats_iv["chi2"],
            "pval": stats_iv["pval"],
            "iv_binning": bin_desc,
        })

        del s_tr, s_te, s_or, cat_df, gdf
        release_working_set()

    univariate_ranking.sort(key=lambda d: d["univariate_auc"], reverse=True)
    for idx, item in enumerate(univariate_ranking, start=1):
        item["rank_auc"] = idx
    iv_order = sorted(range(len(univariate_ranking)), key=lambda i: univariate_ranking[i]["iv"], reverse=True)
    for rk, i in enumerate(iv_order, start=1):
        univariate_ranking[i]["rank_iv"] = rk

    results["feature_quality_table"] = feature_quality_table
    results["univariate_ranking"] = univariate_ranking
    track_ram("completed Step 1 & 2 (all 24 features)")

    # =========================================================================
    # STEP 3A: ALL 5 CATEGORICAL FEATURES DEEP PROFILE
    # =========================================================================
    cat_profiles: dict[str, list[dict[str, Any]]] = {}
    for col in CAT_COLS:
        tr_df = read_pq_cols(TRAIN_PQ, [col, "is_fraud"])
        te_df = read_pq_cols(TEST_PQ, [col])
        g_tr = tr_df.group_by(col).agg([
            pl.len().alias("n_tr"),
            pl.col("is_fraud").sum().alias("pos_tr"),
        ])
        g_te = te_df.group_by(col).agg(pl.len().alias("n_te"))
        g_or = orig_df.group_by(col).agg([
            pl.len().alias("n_or"),
            pl.col("is_fraud").sum().alias("pos_or"),
        ])
        merged = (
            g_tr.join(g_te, on=col, how="full", coalesce=True)
            .join(g_or, on=col, how="full", coalesce=True)
            .fill_null(0)
        )
        rows_cat = []
        for r in merged.iter_rows(named=True):
            ntr = int(r["n_tr"])
            ptr = int(r["pos_tr"])
            nte = int(r["n_te"])
            nor = int(r["n_or"])
            por = int(r["pos_or"])
            rate_tr = ptr / ntr if ntr > 0 else 0.0
            rate_or = por / nor if nor > 0 else 0.0
            lift_tr = rate_tr / prior_tr if ntr > 0 else 0.0
            d1 = (ptr + 0.5) / (pos_tr + 0.5)
            d0 = ((ntr - ptr) + 0.5) / ((n_tr - pos_tr) + 0.5)
            woe = math.log(d1 / d0)
            rows_cat.append({
                "level": str(r[col]),
                "n_tr": ntr,
                "share_tr_pct": 100.0 * ntr / n_tr,
                "pos_tr": ptr,
                "fraud_share_pct": 100.0 * ptr / pos_tr,
                "fraud_rate_tr_pct": 100.0 * rate_tr,
                "lift_tr": lift_tr,
                "woe_tr": woe,
                "n_te": nte,
                "share_te_pct": 100.0 * nte / n_te,
                "n_or": nor,
                "fraud_rate_or_pct": 100.0 * rate_or,
            })
        rows_cat.sort(key=lambda d: d["fraud_rate_tr_pct"], reverse=True)
        cat_profiles[col] = rows_cat
        del tr_df, te_df, g_tr, g_te, g_or, merged
        release_working_set()

    results["categorical_profiles"] = cat_profiles
    track_ram("completed Step 3A (5 categoricals)")

    # =========================================================================
    # STEP 3B: ALL 6 BOOLEAN RISK FLAGS + TOTAL ACTIVE FLAG COUNT (0..6)
    # =========================================================================
    bool_profiles = []
    n_flags_tr = np.zeros(n_tr, dtype=np.int8)
    n_flags_te = np.zeros(n_te, dtype=np.int8)
    n_flags_or = np.zeros(n_or, dtype=np.int8)

    for col in BOOL_COLS:
        b_tr = read_pq_cols(TRAIN_PQ, [col])[col].to_numpy()
        b_te = read_pq_cols(TEST_PQ, [col])[col].to_numpy()
        b_or = orig_df[col].to_numpy()
        n_flags_tr += b_tr.astype(np.int8)
        n_flags_te += b_te.astype(np.int8)
        n_flags_or += b_or.astype(np.int8)

        n1_tr = int(b_tr.sum())
        n0_tr = n_tr - n1_tr
        p1_tr = int(y_tr[b_tr].sum())
        p0_tr = pos_tr - p1_tr
        r1_tr = p1_tr / n1_tr
        r0_tr = p0_tr / n0_tr
        or_tr = (r1_tr / (1.0 - r1_tr)) / (r0_tr / (1.0 - r0_tr))

        n1_or = int(b_or.sum())
        n0_or = n_or - n1_or
        p1_or = int(y_or[b_or].sum())
        p0_or = pos_or - p1_or
        r1_or = p1_or / n1_or
        r0_or = p0_or / n0_or
        or_or = (r1_or / (1.0 - r1_or)) / (r0_or / (1.0 - r0_or))

        bool_profiles.append({
            "flag": col,
            "true_cnt_tr": n1_tr,
            "true_pct_tr": 100.0 * n1_tr / n_tr,
            "true_pct_te": 100.0 * float(b_te.mean()),
            "true_pct_or": 100.0 * n1_or / n_or,
            "rate_false_tr_pct": 100.0 * r0_tr,
            "rate_true_tr_pct": 100.0 * r1_tr,
            "rel_risk_tr": r1_tr / r0_tr,
            "lift_true_tr": r1_tr / prior_tr,
            "odds_ratio_tr": or_tr,
            "rate_false_or_pct": 100.0 * r0_or,
            "rate_true_or_pct": 100.0 * r1_or,
            "odds_ratio_or": or_or,
            "or_sharpening_ratio": or_tr / or_or,
        })
        del b_tr, b_te, b_or
    bool_profiles.sort(key=lambda d: d["odds_ratio_tr"], reverse=True)

    flag_count_dist = []
    for k in range(7):
        m_tr = n_flags_tr == k
        m_te = n_flags_te == k
        m_or = n_flags_or == k
        cnt_k = int(m_tr.sum())
        pos_k = int(y_tr[m_tr].sum())
        cnt_or_k = int(m_or.sum())
        pos_or_k = int(y_or[m_or].sum())
        flag_count_dist.append({
            "n_flags": k,
            "n_tr": cnt_k,
            "share_tr_pct": 100.0 * cnt_k / n_tr,
            "pos_tr": pos_k,
            "share_of_all_frauds_pct": 100.0 * pos_k / pos_tr,
            "fraud_rate_tr_pct": 100.0 * pos_k / cnt_k if cnt_k > 0 else 0.0,
            "lift_tr": (pos_k / cnt_k) / prior_tr if cnt_k > 0 else 0.0,
            "n_te": int(m_te.sum()),
            "share_te_pct": 100.0 * int(m_te.sum()) / n_te,
            "n_or": cnt_or_k,
            "fraud_rate_or_pct": 100.0 * pos_or_k / cnt_or_k if cnt_or_k > 0 else 0.0,
        })

    m_ge3 = n_flags_tr >= 3
    m_ge4 = n_flags_tr >= 4
    cvv_tr_arr = read_pq_cols(TRAIN_PQ, ["cvv_retry_count"])["cvv_retry_count"].to_numpy()
    disp_tr_arr = read_pq_cols(TRAIN_PQ, ["prior_disputes"])["prior_disputes"].to_numpy()
    n_sig8_tr = n_flags_tr + (cvv_tr_arr > 0).astype(np.int8) + (disp_tr_arr > 0).astype(np.int8)
    sig8_dist = []
    for k in range(8):
        m = n_sig8_tr == k if k < 7 else n_sig8_tr >= 7
        c_k = int(m.sum())
        p_k = int(y_tr[m].sum())
        sig8_dist.append({
            "n_signals_8": str(k) if k < 7 else "7+",
            "n_tr": c_k,
            "share_tr_pct": 100.0 * c_k / n_tr,
            "pos_tr": p_k,
            "share_of_all_frauds_pct": 100.0 * p_k / pos_tr,
            "fraud_rate_tr_pct": 100.0 * p_k / c_k if c_k > 0 else 0.0,
            "lift_tr": (p_k / c_k) / prior_tr if c_k > 0 else 0.0,
        })

    results["boolean_flag_profiles"] = bool_profiles
    results["active_bool_flag_count_dist"] = flag_count_dist
    results["active_bool_ge3_summary"] = {
        "ge3_n_tr": int(m_ge3.sum()),
        "ge3_pos_tr": int(y_tr[m_ge3].sum()),
        "ge3_fraud_rate_pct": 100.0 * int(y_tr[m_ge3].sum()) / max(int(m_ge3.sum()), 1),
        "ge4_n_tr": int(m_ge4.sum()),
        "ge4_pos_tr": int(y_tr[m_ge4].sum()),
        "ge4_fraud_rate_pct": 100.0 * int(y_tr[m_ge4].sum()) / max(int(m_ge4.sum()), 1),
    }
    results["eight_risk_signals_dist"] = sig8_dist
    del n_flags_tr, n_flags_te, n_flags_or, cvv_tr_arr, disp_tr_arr, n_sig8_tr
    release_working_set()
    track_ram("completed Step 3B (boolean flags)")

    # =========================================================================
    # STEP 3C: DISCRETE COUNTS & TEMPORAL CYCLICITY
    # =========================================================================
    discrete_profiles: dict[str, Any] = {}
    for col in ["cvv_retry_count", "prior_disputes", "txn_count_last_24h", "time_of_day_hour", "day_of_week"]:
        v_tr = read_pq_cols(TRAIN_PQ, [col])[col].to_numpy()
        v_te = read_pq_cols(TEST_PQ, [col])[col].to_numpy()
        v_or = orig_df[col].to_numpy()
        all_vals = sorted(set(np.unique(v_tr)).union(set(np.unique(v_te))).union(set(np.unique(v_or))))
        rows_d = []
        for val in all_vals:
            mtr = v_tr == val
            mte = v_te == val
            mor = v_or == val
            ntr = int(mtr.sum())
            ptr = int(y_tr[mtr].sum())
            nte = int(mte.sum())
            nor = int(mor.sum())
            por = int(y_or[mor].sum())
            rows_d.append({
                "value": int(val),
                "n_tr": ntr,
                "share_tr_pct": 100.0 * ntr / n_tr,
                "pos_tr": ptr,
                "fraud_rate_tr_pct": 100.0 * ptr / ntr if ntr > 0 else 0.0,
                "lift_tr": (ptr / ntr) / prior_tr if ntr > 0 else 0.0,
                "n_te": nte,
                "share_te_pct": 100.0 * nte / n_te,
                "n_or": nor,
                "pos_or": por,
                "fraud_rate_or_pct": 100.0 * por / nor if nor > 0 else 0.0,
            })
        discrete_profiles[col] = rows_d

        if col == "time_of_day_hour":
            regimes = [
                ("Graveyard (00:00-05:59)", (v_tr >= 0) & (v_tr <= 5), (v_or >= 0) & (v_or <= 5)),
                ("Morning (06:00-11:59)", (v_tr >= 6) & (v_tr <= 11), (v_or >= 6) & (v_or <= 11)),
                ("Afternoon (12:00-17:59)", (v_tr >= 12) & (v_tr <= 17), (v_or >= 12) & (v_or <= 17)),
                ("Evening (18:00-23:59)", (v_tr >= 18) & (v_tr <= 23), (v_or >= 18) & (v_or <= 23)),
            ]
            hour_regimes = []
            for label, m_t, m_o in regimes:
                nt = int(m_t.sum())
                pt = int(y_tr[m_t].sum())
                no = int(m_o.sum())
                po = int(y_or[m_o].sum())
                hour_regimes.append({
                    "regime": label,
                    "n_tr": nt,
                    "share_tr_pct": 100.0 * nt / n_tr,
                    "pos_tr": pt,
                    "fraud_rate_tr_pct": 100.0 * pt / nt,
                    "lift_tr": (pt / nt) / prior_tr,
                    "fraud_rate_or_pct": 100.0 * po / no,
                })
            discrete_profiles["hour_regimes"] = hour_regimes
        del v_tr, v_te, v_or
        release_working_set()

    results["discrete_and_temporal_profiles"] = discrete_profiles
    track_ram("completed Step 3C (discrete & temporal)")

    # =========================================================================
    # STEP 3D: CONTINUOUS QUANTILE CURVES & ZERO-FRAUD SAFE ZONES
    # =========================================================================
    quantile_curves: dict[str, list[dict[str, Any]]] = {}

    def compute_decile_curve(arr: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
        qs = np.percentile(arr, np.linspace(0, 100, 11))
        edges = np.unique(qs)
        bins = np.searchsorted(edges[1:-1], arr, side="right")
        curves = []
        for b in range(len(edges) - 1):
            m = bins == b
            cnt = int(m.sum())
            pos = int(y[m].sum())
            lo = float(arr[m].min()) if cnt > 0 else float(edges[b])
            hi = float(arr[m].max()) if cnt > 0 else float(edges[b + 1])
            curves.append({
                "decile": f"D{b + 1}",
                "min_val": lo,
                "max_val": hi,
                "mean_val": float(arr[m].mean()) if cnt > 0 else 0.0,
                "n_tr": cnt,
                "pos_tr": pos,
                "fraud_rate_pct": 100.0 * pos / cnt if cnt > 0 else 0.0,
                "lift": (pos / cnt) / prior_tr if cnt > 0 else 0.0,
            })
        for pct_label, p_val in [("Top5% (>=P95)", 95), ("Top1% (>=P99)", 99)]:
            thr = float(np.percentile(arr, p_val))
            m = arr >= thr
            cnt = int(m.sum())
            pos = int(y[m].sum())
            curves.append({
                "decile": pct_label,
                "min_val": thr,
                "max_val": float(arr.max()),
                "mean_val": float(arr[m].mean()),
                "n_tr": cnt,
                "pos_tr": pos,
                "fraud_rate_pct": 100.0 * pos / cnt,
                "lift": (pos / cnt) / prior_tr,
            })
        return curves

    for col in FLOAT_COLS + ["customer_age", "card_age_months"]:
        arr = read_pq_cols(TRAIN_PQ, [col])[col].to_numpy().astype(np.float64)
        quantile_curves[col] = compute_decile_curve(arr, y_tr)
        del arr
        release_working_set()

    amt_bal_df = read_pq_cols(TRAIN_PQ, ["amount_usd", "account_balance_usd"])
    ratio_arr = amt_bal_df["amount_usd"].to_numpy() / np.maximum(amt_bal_df["account_balance_usd"].to_numpy(), 0.01)
    quantile_curves["amount_to_balance_ratio"] = compute_decile_curve(ratio_arr, y_tr)
    ratio_auc = exact_roc_auc(y_tr, ratio_arr)
    results["amount_to_balance_ratio_raw_auc"] = ratio_auc
    del amt_bal_df, ratio_arr
    release_working_set()

    def eval_safe_zones(df_sub: pl.DataFrame, y_vec: np.ndarray | None) -> dict[str, Any]:
        mrs = df_sub["merchant_risk_score"].to_numpy()
        vel = df_sub["velocity_score"].to_numpy()
        age = df_sub["customer_age"].to_numpy()
        clean = (
            (df_sub["cvv_retry_count"].to_numpy() == 0)
            & (df_sub["prior_disputes"].to_numpy() == 0)
            & (~df_sub["is_new_merchant"].to_numpy())
            & (~df_sub["is_foreign_transaction"].to_numpy())
            & (~df_sub["used_vpn"].to_numpy())
            & (~df_sub["ip_country_mismatch"].to_numpy())
            & (~df_sub["billing_shipping_mismatch"].to_numpy())
            & (~df_sub["is_ai_generated_scam_attempt"].to_numpy())
        )
        z1 = mrs < 13.1
        z2 = (vel <= 4.1) & (mrs <= 20.0)
        z12 = z1 | z2
        z3_clean = clean & (vel <= 4.1) & (mrs <= 33.8)
        z3_naive_age = (age <= 20) & (mrs <= 24.0)
        out = {
            "Z1_mrs_lt_13_1": {"n": int(z1.sum()), "pct": 100.0 * float(z1.mean())},
            "Z2_vel_le_4_1_mrs_le_20": {"n": int(z2.sum()), "pct": 100.0 * float(z2.mean())},
            "Z1_union_Z2": {"n": int(z12.sum()), "pct": 100.0 * float(z12.mean())},
            "Z3_clean_vel_le_4_1_mrs_le_33_8": {"n": int(z3_clean.sum()), "pct": 100.0 * float(z3_clean.mean())},
            "Z3_trap_age_le_20_mrs_le_24": {"n": int(z3_naive_age.sum()), "pct": 100.0 * float(z3_naive_age.mean())},
            "clean_0_signals": {"n": int(clean.sum()), "pct": 100.0 * float(clean.mean())},
        }
        if y_vec is not None:
            for k, mask in [
                ("Z1_mrs_lt_13_1", z1),
                ("Z2_vel_le_4_1_mrs_le_20", z2),
                ("Z1_union_Z2", z12),
                ("Z3_clean_vel_le_4_1_mrs_le_33_8", z3_clean),
                ("Z3_trap_age_le_20_mrs_le_24", z3_naive_age),
                ("clean_0_signals", clean),
            ]:
                pos_m = int(y_vec[mask].sum())
                out[k]["pos"] = pos_m
                out[k]["fraud_rate_pct"] = 100.0 * pos_m / max(int(mask.sum()), 1)
        return out

    sz_cols = ["merchant_risk_score", "velocity_score", "customer_age", "cvv_retry_count", "prior_disputes"] + BOOL_COLS
    tr_sz_df = read_pq_cols(TRAIN_PQ, sz_cols)
    sz_tr_res = eval_safe_zones(tr_sz_df, y_tr)
    del tr_sz_df
    release_working_set()

    te_sz_df = read_pq_cols(TEST_PQ, sz_cols)
    sz_te_res = eval_safe_zones(te_sz_df, None)
    del te_sz_df
    release_working_set()

    results["quantile_curves"] = quantile_curves
    results["safe_zones"] = {
        "orig_20k": eval_safe_zones(orig_df.select(sz_cols), y_or),
        "train_700k": sz_tr_res,
        "test_300k": sz_te_res,
    }
    track_ram("completed Step 3D (quantile curves & safe zones)")

    # =========================================================================
    # STEP 4: MULTIVARIATE PARADOXES & CROSS-FEATURE ANOMALIES
    # =========================================================================
    def compute_travel_paradox(df_in: pl.DataFrame, y_vec: np.ndarray) -> dict[str, Any]:
        f_arr = df_in["is_foreign_transaction"].to_numpy().astype(np.int8)
        ip_arr = df_in["ip_country_mismatch"].to_numpy().astype(np.int8)
        N = len(y_vec)
        cells = {}
        for f_v in (0, 1):
            for ip_v in (0, 1):
                m = (f_arr == f_v) & (ip_arr == ip_v)
                cnt = int(m.sum())
                pos = int(y_vec[m].sum())
                rate = pos / max(cnt, 1)
                logit = math.log(max(rate, 1e-9) / max(1.0 - rate, 1e-9))
                cells[f"{f_v}{ip_v}"] = {
                    "foreign": f_v,
                    "ip_mismatch": ip_v,
                    "n": cnt,
                    "share_pct": 100.0 * cnt / N,
                    "pos": pos,
                    "fraud_rate_pct": 100.0 * rate,
                    "logit": logit,
                }
        l00 = cells["00"]["logit"]
        l10 = cells["10"]["logit"]
        l01 = cells["01"]["logit"]
        l11 = cells["11"]["logit"]
        l11_additive = l10 + l01 - l00
        p11_additive = 1.0 / (1.0 + math.exp(-l11_additive))
        interaction_logit = l11 - l11_additive
        p_prior = float(y_vec.mean())
        l_prior = math.log(p_prior / (1.0 - p_prior))
        r_f1 = float(y_vec[f_arr == 1].mean())
        r_ip1 = float(y_vec[ip_arr == 1].mean())
        l_f1 = math.log(r_f1 / (1.0 - r_f1))
        l_ip1 = math.log(r_ip1 / (1.0 - r_ip1))
        l11_marginal_nb = l_prior + (l_f1 - l_prior) + (l_ip1 - l_prior)
        p11_marginal_nb = 1.0 / (1.0 + math.exp(-l11_marginal_nb))
        return {
            "cells": cells,
            "additive_cell_expectation_logit": l11_additive,
            "additive_cell_expectation_pct": 100.0 * p11_additive,
            "marginal_naive_bayes_expectation_pct": 100.0 * p11_marginal_nb,
            "observed_11_pct": cells["11"]["fraud_rate_pct"],
            "interaction_delta_logit": interaction_logit,
            "odds_dampening_factor": math.exp(interaction_logit),
        }

    tr_fi = read_pq_cols(TRAIN_PQ, ["is_foreign_transaction", "ip_country_mismatch"])
    travel_paradox = {
        "train_700k": compute_travel_paradox(tr_fi, y_tr),
        "orig_20k": compute_travel_paradox(orig_df.select(["is_foreign_transaction", "ip_country_mismatch"]), y_or),
    }
    del tr_fi
    release_working_set()

    cd_df = read_pq_cols(TRAIN_PQ, ["channel", "device_type", "is_fraud"])
    cd_grp = cd_df.group_by(["channel", "device_type"]).agg([
        pl.len().alias("n"),
        pl.col("is_fraud").sum().alias("pos"),
    ]).sort(["channel", "n"], descending=[False, True])
    channel_device_table = []
    for r in cd_grp.iter_rows(named=True):
        cnt = int(r["n"])
        pos = int(r["pos"])
        rate = pos / cnt
        channel_device_table.append({
            "channel": str(r["channel"]),
            "device_type": str(r["device_type"]),
            "n_tr": cnt,
            "share_tr_pct": 100.0 * cnt / n_tr,
            "pos_tr": pos,
            "fraud_rate_pct": 100.0 * rate,
            "lift": rate / prior_tr,
        })
    del cd_df, cd_grp
    release_working_set()

    am_df = read_pq_cols(TRAIN_PQ, ["auth_method", "merchant_risk_score", "is_fraud"])
    mrs_v = am_df["merchant_risk_score"].to_numpy()
    mrs_band = np.where(
        mrs_v < 20.0,
        "1_Safe (<20)",
        np.where(mrs_v < 35.0, "2_Moderate (20-35)", np.where(mrs_v < 50.0, "3_Elevated (35-50)", "4_HighRisk (>=50)")),
    )
    am_band_df = pl.DataFrame({
        "auth_method": am_df["auth_method"],
        "mrs_band": mrs_band,
        "is_fraud": am_df["is_fraud"],
    }).group_by(["auth_method", "mrs_band"]).agg([
        pl.len().alias("n"),
        pl.col("is_fraud").sum().alias("pos"),
    ]).sort(["auth_method", "mrs_band"])
    auth_mrs_table = []
    for r in am_band_df.iter_rows(named=True):
        cnt = int(r["n"])
        pos = int(r["pos"])
        auth_mrs_table.append({
            "auth_method": str(r["auth_method"]),
            "mrs_band": str(r["mrs_band"]),
            "n_tr": cnt,
            "pos_tr": pos,
            "fraud_rate_pct": 100.0 * pos / cnt,
            "lift": (pos / cnt) / prior_tr,
        })
    del am_df, mrs_v, mrs_band, am_band_df
    release_working_set()

    mc_df = read_pq_cols(TRAIN_PQ, ["merchant_category", "amount_usd", "is_fraud"])
    amt_v = mc_df["amount_usd"].to_numpy()
    amt_band = np.where(
        amt_v < 15.0,
        "1_Micro (<$15)",
        np.where(amt_v < 50.0, "2_Standard ($15-$50)", np.where(amt_v < 200.0, "3_Medium ($50-$200)", "4_Large (>=$200)")),
    )
    mc_band_df = pl.DataFrame({
        "merchant_category": mc_df["merchant_category"],
        "amt_band": amt_band,
        "is_fraud": mc_df["is_fraud"],
    }).group_by(["merchant_category", "amt_band"]).agg([
        pl.len().alias("n"),
        pl.col("is_fraud").sum().alias("pos"),
    ]).sort(["merchant_category", "amt_band"])
    cat_amt_table = []
    for r in mc_band_df.iter_rows(named=True):
        cnt = int(r["n"])
        pos = int(r["pos"])
        cat_amt_table.append({
            "merchant_category": str(r["merchant_category"]),
            "amt_band": str(r["amt_band"]),
            "n_tr": cnt,
            "pos_tr": pos,
            "fraud_rate_pct": 100.0 * pos / cnt,
            "lift": (pos / cnt) / prior_tr,
        })
    del mc_df, amt_v, amt_band, mc_band_df
    release_working_set()

    results["multivariate_paradoxes"] = {
        "travel_cancellation_paradox": travel_paradox,
        "channel_x_device_type": channel_device_table,
        "auth_method_x_mrs_band": auth_mrs_table,
        "merchant_category_x_amount_band": cat_amt_table,
    }
    track_ram("completed Step 4 (multivariate paradoxes)")

    # =========================================================================
    # STEP 5: SYNTHETIC GENERATOR FORENSICS (T=0.70, RAW CSV TRAILING ZERO, BPE DIGITS)
    # =========================================================================
    def verify_temp_sharpening(col: str, t_val: float = 0.70) -> list[dict[str, Any]]:
        s_tr = read_pq_cols(TRAIN_PQ, [col])[col]
        s_or = orig_df[col]
        df_o = pl.DataFrame({"v": s_or, "y": y_or}).group_by("v").agg([
            pl.len().alias("n_or"),
            pl.col("y").sum().alias("pos_or"),
        ])
        df_t = pl.DataFrame({"v": s_tr, "y": y_tr}).group_by("v").agg([
            pl.len().alias("n_tr"),
            pl.col("y").sum().alias("pos_tr"),
        ])
        m = df_o.join(df_t, on="v", how="inner").sort("v")
        n_or_arr = m["n_or"].to_numpy().astype(np.float64)
        pos_or_arr = m["pos_or"].to_numpy().astype(np.float64)
        neg_or_arr = n_or_arr - pos_or_arr
        p1_v = np.maximum(pos_or_arr / max(float(pos_or_arr.sum()), 1.0), 1e-12)
        p0_v = np.maximum(neg_or_arr / max(float(neg_or_arr.sum()), 1.0), 1e-12)
        q1_v = p1_v ** (1.0 / t_val)
        q1_v /= q1_v.sum()
        q0_v = p0_v ** (1.0 / t_val)
        q0_v /= q0_v.sum()
        post_pred = (prior_tr * q1_v) / (prior_tr * q1_v + (1.0 - prior_tr) * q0_v)
        out = []
        for idx, r in enumerate(m.iter_rows(named=True)):
            ntr = int(r["n_tr"])
            ptr = int(r["pos_tr"])
            nor = int(r["n_or"])
            por = int(r["pos_or"])
            obs_tr = ptr / ntr if ntr > 0 else 0.0
            obs_or = por / nor if nor > 0 else 0.0
            out.append({
                "feature": col,
                "value": str(r["v"]),
                "n_or": nor,
                "rate_orig_pct": 100.0 * obs_or,
                "pred_t070_pct": 100.0 * float(post_pred[idx]),
                "n_tr": ntr,
                "rate_train_pct": 100.0 * obs_tr,
                "abs_err_pct_pts": 100.0 * abs(obs_tr - float(post_pred[idx])),
                "amplification_vs_orig": obs_tr / obs_or if obs_or > 0 else None,
            })
        del s_tr, df_o, df_t, m
        return out

    temp_sharpening = {}
    for col in ["cvv_retry_count", "prior_disputes", "auth_method", "ip_country_mismatch", "used_vpn", "is_new_merchant"]:
        temp_sharpening[col] = verify_temp_sharpening(col, 0.70)
    release_working_set()

    tail_truncation = []
    for col in FLOAT_COLS + ["txn_count_last_24h", "card_age_months", "customer_age"]:
        a_tr = read_pq_cols(TRAIN_PQ, [col])[col].to_numpy().astype(np.float64)
        a_te = read_pq_cols(TEST_PQ, [col])[col].to_numpy().astype(np.float64)
        a_or = orig_df[col].to_numpy().astype(np.float64)
        tail_truncation.append({
            "feature": col,
            "orig_min": float(a_or.min()),
            "train_min": float(a_tr.min()),
            "test_min": float(a_te.min()),
            "orig_p99": float(np.percentile(a_or, 99)),
            "train_p99": float(np.percentile(a_tr, 99)),
            "test_p99": float(np.percentile(a_te, 99)),
            "orig_max": float(a_or.max()),
            "train_max": float(a_tr.max()),
            "test_max": float(a_te.max()),
            "max_ratio_train_vs_orig": float(a_tr.max()) / max(float(a_or.max()), 1e-9),
            "pct_orig_exceeding_train_max": 100.0 * float((a_or > a_tr.max()).mean()),
        })
        del a_tr, a_te, a_or
        release_working_set()

    raw_string_forensics = stream_csv_raw_float_forensics(TRAIN_CSV, TEST_CSV, ORIG_CSV, FLOAT_COLS, y_tr)
    release_working_set()
    track_ram("completed Step 5C (CSV string streaming)")

    d1_tables: dict[str, Any] = {}
    d1_rate_vectors: dict[str, np.ndarray] = {}
    cents_rate_vectors: dict[str, np.ndarray] = {}
    cents_summary: dict[str, Any] = {}

    for col in FLOAT_COLS:
        x_tr = read_pq_cols(TRAIN_PQ, [col])[col].to_numpy()
        x_or = orig_df[col].to_numpy()

        d1_tr = (np.floor(np.rint(x_tr * 100.0) / 10.0).astype(np.int64)) % 10
        d1_or = (np.floor(np.rint(x_or * 100.0) / 10.0).astype(np.int64)) % 10
        cents_tr = np.rint(x_tr * 100.0).astype(np.int64) % 100

        ct_tr = np.zeros((10, 2), dtype=np.float64)
        ct_or = np.zeros((10, 2), dtype=np.float64)
        digit_rows = []
        rates_tr_vec = np.zeros(10, dtype=np.float64)
        for d in range(10):
            mt = d1_tr == d
            mo = d1_or == d
            nt = int(mt.sum())
            pt = int(y_tr[mt].sum())
            no = int(mo.sum())
            po = int(y_or[mo].sum())
            ct_tr[d, 0] = nt - pt
            ct_tr[d, 1] = pt
            ct_or[d, 0] = no - po
            ct_or[d, 1] = po
            rt = pt / max(nt, 1)
            ro = po / max(no, 1)
            rates_tr_vec[d] = rt
            digit_rows.append({
                "d1": d,
                "n_tr": nt,
                "pos_tr": pt,
                "fraud_rate_tr_pct": 100.0 * rt,
                "lift_tr": rt / prior_tr,
                "n_or": no,
                "fraud_rate_or_pct": 100.0 * ro,
            })

        chi2_tr, p_tr, _ = chi2_from_contingency(ct_tr)
        chi2_or, p_or, _ = chi2_from_contingency(ct_or)
        d1_rate_vectors[col] = rates_tr_vec
        d1_tables[col] = {
            "digits": digit_rows,
            "min_rate_pct": 100.0 * float(rates_tr_vec.min()),
            "max_rate_pct": 100.0 * float(rates_tr_vec.max()),
            "max_min_ratio": float(rates_tr_vec.max() / max(rates_tr_vec.min(), 1e-12)),
            "chi2_train": chi2_tr,
            "pval_train": p_tr,
            "chi2_orig": chi2_or,
            "pval_orig": p_or,
        }

        if col in ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]:
            c_n = np.bincount(cents_tr, minlength=100).astype(np.float64)
            c_pos = np.bincount(cents_tr, weights=y_tr.astype(np.float64), minlength=100)
            c_rates = c_pos / np.maximum(c_n, 1.0)
            cents_rate_vectors[col] = c_rates
            ct_cents = np.column_stack([c_n - c_pos, c_pos])
            chi2_c, p_c, _ = chi2_from_contingency(ct_cents)
            elig = np.flatnonzero(c_n >= 2000)
            order_c = elig[np.argsort(c_rates[elig])]
            bot3 = [
                {"cents": f".{int(ci):02d}", "n": int(c_n[ci]), "pos": int(c_pos[ci]), "fraud_rate_pct": 100.0 * float(c_rates[ci])}
                for ci in order_c[:3]
            ]
            top3 = [
                {"cents": f".{int(ci):02d}", "n": int(c_n[ci]), "pos": int(c_pos[ci]), "fraud_rate_pct": 100.0 * float(c_rates[ci])}
                for ci in order_c[-3:][::-1]
            ]
            cents_summary[col] = {
                "chi2_train_df99": chi2_c,
                "pval_train": p_c,
                "min_cents_ge2k": bot3[0],
                "max_cents_ge2k": top3[0],
                "spread_ratio_ge2k": top3[0]["fraud_rate_pct"] / max(bot3[0]["fraud_rate_pct"], 1e-9),
                "bottom3_cents": bot3,
                "top3_cents": top3,
            }

        del x_tr, x_or, d1_tr, d1_or, cents_tr
        release_working_set()

    fc4 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
    cross_corr_d1 = []
    cross_corr_cents = []
    for i in range(len(fc4)):
        for j in range(i + 1, len(fc4)):
            c1, c2 = fc4[i], fc4[j]
            r_d1 = float(np.corrcoef(d1_rate_vectors[c1], d1_rate_vectors[c2])[0, 1])
            r_c100 = float(np.corrcoef(cents_rate_vectors[c1], cents_rate_vectors[c2])[0, 1])
            r_c99 = float(np.corrcoef(cents_rate_vectors[c1][1:], cents_rate_vectors[c2][1:])[0, 1])
            cross_corr_d1.append({"col1": c1, "col2": c2, "pearson_r_d1": r_d1})
            cross_corr_cents.append({"col1": c1, "col2": c2, "pearson_r_cents100": r_c100, "pearson_r_cents01_99": r_c99})

    r_pool1_d1 = float(np.corrcoef(d1_rate_vectors["velocity_score"], d1_rate_vectors["merchant_risk_score"])[0, 1])

    results["generative_forensics"] = {
        "temp_070_sharpening": temp_sharpening,
        "tail_truncation": tail_truncation,
        "raw_csv_trailing_zero": raw_string_forensics,
        "first_decimal_d1": d1_tables,
        "cents_00_99": cents_summary,
        "cross_col_d1_corr_pool2": cross_corr_d1,
        "cross_col_cents_corr_pool2": cross_corr_cents,
        "pool1_vel_mrs_d1_corr": r_pool1_d1,
    }

    del orig_df, y_tr, y_or, folds
    release_working_set()
    final_rss = track_ram("finished all computations")
    elapsed = time.time() - t0

    results["runtime"] = {
        "elapsed_sec": round(elapsed, 2),
        "final_rss_mb": round(final_rss, 2),
        "peak_rss_mb": round(PEAK_RSS_MB, 2),
        "ram_budget_limit_mb": 150.0,
        "ram_pass": PEAK_RSS_MB < 150.0,
    }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[SUCCESS] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {elapsed:.2f}s | "
        f"PEAK RAM = {PEAK_RSS_MB:.2f} MB (< 150 MB: {PEAK_RSS_MB < 150.0})"
    )


if __name__ == "__main__":
    main()
