"""
Unit & Mathematical Verification Tests for `src/error_case_anatomy.py`.
Enforces 100% mathematical exactness of Mann-Whitney decomposition (including ties),
subgroup calibration offset estimation, strict 5-fold non-leakage under label permutation,
and `< 250 MB` Peak RSS memory discipline.
"""

from __future__ import annotations

import sys
import unittest

import pytest
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import error_case_anatomy as eca


class TestErrorCaseAnatomy(unittest.TestCase):
    def test_mann_whitney_exact_identity_continuous_and_tied(self) -> None:
        rng = np.random.default_rng(42)
        y = (rng.random(5_000) < 0.05).astype(np.int8)
        # 1. Continuous scores
        s_cont = rng.normal(loc=y * 1.4, scale=1.0, size=len(y))
        res_c = eca.compute_exact_mann_whitney_decomposition(y, s_cont)
        sk_c = float(roc_auc_score(y, s_cont))
        self.assertAlmostEqual(res_c["auc"], sk_c, places=14)
        self.assertAlmostEqual(
            float(np.sum(res_c["neg_above_pos"])) / res_c["total_pairs"],
            1.0 - sk_c,
            places=14,
        )
        self.assertAlmostEqual(
            float(np.sum(res_c["pos_below_neg"])) / res_c["total_pairs"],
            1.0 - sk_c,
            places=14,
        )

        # 2. Heavily tied scores (quantized to 20 levels)
        s_tied = np.round(s_cont * 2.0) / 2.0
        res_t = eca.compute_exact_mann_whitney_decomposition(y, s_tied)
        sk_t = float(roc_auc_score(y, s_tied))
        self.assertAlmostEqual(res_t["auc"], sk_t, places=14)
        self.assertAlmostEqual(
            float(np.sum(res_t["neg_above_pos"])),
            float(np.sum(res_t["pos_below_neg"])),
            places=9,
        )

    def test_subgroup_calibration_offset_recovery_and_gain(self) -> None:
        """
        When a model has genuine inter-subgroup calibration bias (`+0.80` logit shift on group 1),
        both `compute_subgroup_calibration_table` and 5-fold `fit_cv_calibrated_offset_model`
        recover the bias and strictly increase global ROC-AUC across 5/5 folds!
        """
        rng = np.random.default_rng(123)
        n = 20_000
        group = (rng.random(n) < 0.4).astype(np.int32)
        true_signal = rng.normal(0.0, 1.3, size=n)
        true_logit = -3.5 + true_signal + 0.85 * group
        y = (rng.random(n) < expit(true_logit)).astype(np.int8)

        # Miscalibrated model knows `true_signal` perfectly within group, but misses the +0.85 group offset!
        z_miscal = true_signal
        p_miscal = expit(-3.2 + z_miscal)
        tbl = eca.compute_subgroup_calibration_table(y, p_miscal, group, ["G0", "G1"], reg_prior=1.0)
        self.assertLess(tbl[0]["logit_offset_hat"], -0.15)
        self.assertGreater(tbl[1]["logit_offset_hat"], +0.25)

        folds = np.empty(n, dtype=np.int8)
        for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
            folds[va] = k

        X_fix = np.column_stack([eca.build_logit_spline_basis(z_miscal), group.astype(np.float64)])
        s_fixed = eca.fit_cv_calibrated_offset_model(
            X_fix, y, folds, mrs=np.full(n, 50.0), vel=np.full(n, 20.0), C=1.0, apply_z12=False
        )
        st = eca.paired_fold_stats(y, folds, z_miscal, s_fixed)
        self.assertEqual(st["folds_up"], 5)
        self.assertGreater(st["delta_pooled_auc"], 0.005)

    def test_subgroup_meta_weights_zero_leakage_on_shuffled_labels(self) -> None:
        """Under random labels, subgroup-calibrated meta-weights must score ~0.50 (no target leakage)."""
        rng = np.random.default_rng(999)
        n = 12_000
        y_rand = (rng.random(n) < 0.03).astype(np.int8)
        folds = np.empty(n, dtype=np.int8)
        for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y_rand)):
            folds[va] = k
        F_noise = rng.normal(size=(n, 4))
        regime = (rng.random(n) < 0.5).astype(np.int8)
        mrs = np.full(n, 50.0)
        vel = np.full(n, 20.0)

        for cm in ("mle", "platt_hinge", "isotonic"):
            oof_s = eca.run_subgroup_meta_weights_cv(
                F_noise, y_rand, folds, regime, mrs, vel, C=0.2, shrink_lam=1.0, calib_method=cm
            )
            auc = float(roc_auc_score(y_rand, oof_s))
            self.assertLess(abs(auc - 0.50), 0.035, f"Leakage suspected in {cm}: AUC={auc}")

    @pytest.mark.memory
    def test_win32_memory_monitor_under_250mb(self) -> None:
        cur_mb, peak_mb = eca.get_memory_mb()
        self.assertGreater(cur_mb, 5.0)
        self.assertLess(peak_mb, 250.0)

    def test_chunked_newton_cholesky_matches_sklearn_exact(self) -> None:
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(77)
        X = rng.normal(size=(6_000, 6)).astype(np.float32)
        y = (rng.random(6_000) < expit(-3.0 + 0.9 * X[:, 0] - 0.5 * X[:, 1])).astype(np.int8)
        w, b = eca.fit_newton_logreg_dense(X, y, C=0.25, chunk_rows=1024)
        sk = LogisticRegression(C=0.25, solver="newton-cholesky", tol=1e-10, max_iter=150).fit(X.astype(np.float64), y)
        self.assertLess(float(np.max(np.abs(w - sk.coef_.ravel()))), 1e-6)
        self.assertAlmostEqual(b, float(sk.intercept_[0]), places=6)


if __name__ == "__main__":
    unittest.main()
