"""
Unit & Integration Test Suite for `iterative_submit_commander.py`
(`playground-series-s6e11` — Strategic Submission & Iterative Leaderboard Evaluator).

Verifies:
1. Canonical `fold_5` (`StratifiedKFold(5, shuffle=True, random_state=42)`) and `< 300 MB` RAM budget.
2. Strict quarantine & `busyaprime` banned column `{39, 47}` exclusions + zero duplicate column loading.
3. Exact Euclidean Simplex projection (`project_simplex`) and FISTA Simplex QP vs `scipy.optimize.minimize(SLSQP)`.
4. Simultaneous 15-fold chunked `fit_multifold_newton_logreg_path` vs `sklearn` `LogisticRegression(solver='newton-cholesky')`
   (both unconstrained and non-negative constrained `w >= 0`).
5. Leak-free 4-fold `Z1 | Z2` Zero-Fraud Safe Zone learning, order-preserving floor (`nunique == N`),
   and hard failure gate when held-out positives > 0.
6. End-to-end submission CSV export and `validation_suite.validate_submission_csv` schema/open-interval checks.
"""

from __future__ import annotations

import sys
import tempfile
import unittest

import pytest
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import iterative_submit_commander as isc
import validation_suite as vs


class TestIterativeSubmitCommander(unittest.TestCase):
    @pytest.mark.integration
    def test_01_canonical_folds_and_ram_budget(self) -> None:
        info = vs.verify_folds()
        self.assertTrue(info["valid"])
        self.assertTrue(info["exact_skf42_match"])
        self.assertEqual(info["n_rows"], 699_960)
        self.assertEqual(info["n_positives"], 11_689)
        cur_mb, peak_mb = isc.get_memory_mb()
        self.assertGreater(cur_mb, 10.0)
        self.assertLess(cur_mb, 300.0)
        self.assertLess(peak_mb, 300.0)

    def test_02_quarantine_and_busyaprime_exclusions(self) -> None:
        for bad_tok in ("oof/external_quarantine/foo.npy", "board_oof/sub.csv", "amanatar_blend.npy", "asteriospanoras.npy"):
            with self.assertRaises(ValueError):
                isc.assert_clean_source(bad_tok)

        for banned_col in (39, 47):
            with self.assertRaises(ValueError):
                isc.assert_clean_source("oof/external_audited/busyaprime_33_own_members/oof.npy", busya_col=banned_col)

        # Clean column must pass
        isc.assert_clean_source("oof/external_audited/busyaprime_33_own_members/oof.npy", busya_col=1)
        # Verify 52 - 2 banned - 6 already in ext_68 == 44 unique extra busyaprime columns
        extra_cols = [
            c
            for c in range(52)
            if c not in isc.BANNED_BUSYA_COLS and c not in isc.ALREADY_IN_EXT68_BUSYA_COLS
        ]
        self.assertEqual(len(extra_cols), 44)
        self.assertNotIn(39, extra_cols)
        self.assertNotIn(47, extra_cols)

    def test_03_simplex_projection_and_fista_qp_exactness(self) -> None:
        rng = np.random.default_rng(42)
        for m in (1, 7, 80):
            v = rng.normal(0.0, 2.0, size=m)
            w = isc.project_simplex(v)
            self.assertEqual(w.shape, (m,))
            self.assertGreaterEqual(float(w.min()), 0.0)
            self.assertAlmostEqual(float(w.sum()), 1.0, places=12)

        # Compare FISTA QP against scipy SLSQP on correlated 50-model Gram matrix
        A = rng.normal(0.0, 1.0, size=(300, 50))
        H = (A.T @ A) / 300.0 + 0.05 * np.eye(50)
        g = rng.normal(-0.2, 0.2, size=50)

        w_fista = isc.solve_simplex_qp_fista(H, g, max_iter=600, tol=1e-12)

        def slsqp_obj(wv: np.ndarray) -> tuple[float, np.ndarray]:
            return 0.5 * float(wv @ (H @ wv)) + float(g @ wv), H @ wv + g

        res = minimize(
            slsqp_obj,
            np.full(50, 1.0 / 50.0),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 50,
            constraints={"type": "eq", "fun": lambda wv: float(np.sum(wv) - 1.0), "jac": lambda wv: np.ones_like(wv)},
            options={"ftol": 1e-13, "maxiter": 500},
        )
        self.assertLess(float(np.max(np.abs(w_fista - res.x))), 1e-5)
        self.assertAlmostEqual(float(w_fista.sum()), 1.0, places=11)
        self.assertGreaterEqual(float(w_fista.min()), 0.0)

    def test_04_multifold_newton_logreg_matches_sklearn_exact(self) -> None:
        rng = np.random.default_rng(123)
        n_rows, n_test, m_cols = 2500, 600, 8
        latent = rng.normal(0.0, 1.0, size=n_rows)
        y = (rng.uniform(size=n_rows) < expit(-3.2 + 1.4 * latent)).astype(np.int8)
        outer_folds = np.tile(np.arange(5, dtype=np.int8), n_rows // 5)

        X_oof = (latent[:, None] + rng.normal(0.0, 0.9, size=(n_rows, m_cols))).astype(np.float32)
        X_te = rng.normal(0.0, 1.2, size=(n_test, m_cols)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp_d:
            tp = Path(tmp_d)
            oof_bin = tp / "oof.bin"
            te_bin = tp / "test.bin"
            oof_bin.write_bytes(X_oof.tobytes())
            te_bin.write_bytes(X_te.tobytes())

            inner_folds = isc.build_inner_folds_matrix(y, seeds=(7, 8))
            res_map = isc.fit_multifold_newton_logreg_path(
                oof_bin=oof_bin,
                test_bin=te_bin,
                n_rows=n_rows,
                n_test=n_test,
                m_total=m_cols,
                y=y,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                C_list=[0.02, 0.1],
                nonneg=False,
                seeds=(7, 8),
                tol=1e-8,
                chunk_rows=700,
            )

            X64 = X_oof.astype(np.float64)
            for c_val in (0.02, 0.1):
                W_15 = res_map[c_val]["W_15"]
                b_15 = res_map[c_val]["b_15"]
                for si in range(2):
                    for fi in range(5):
                        tr_m = inner_folds[si] != fi
                        clf = LogisticRegression(C=c_val, solver="newton-cholesky", tol=1e-9, max_iter=100)
                        clf.fit(X64[tr_m], y[tr_m])
                        self.assertLess(float(np.max(np.abs(W_15[si, fi] - clf.coef_.ravel()))), 2e-4)
                        self.assertLess(abs(float(b_15[si, fi] - clf.intercept_[0])), 2e-4)

            # Verify hierarchical family assignment slice indexing shape compatibility
            W_fam_full = np.zeros((2, 2, 5, m_cols), dtype=np.float64)
            f_cols = np.array([1, 3, 5], dtype=np.int64)
            W_fam_full[0][:, :, f_cols] = res_map[0.02]["W_15"][:, :, f_cols]
            np.testing.assert_allclose(W_fam_full[0, :, :, 3], res_map[0.02]["W_15"][:, :, 3])

            # Verify nonneg=True produces strictly w >= 0
            nn_map = isc.fit_multifold_newton_logreg_path(
                oof_bin=oof_bin,
                test_bin=te_bin,
                n_rows=n_rows,
                n_test=n_test,
                m_total=m_cols,
                y=y,
                outer_folds=outer_folds,
                inner_folds=inner_folds,
                C_list=[0.05],
                nonneg=True,
                seeds=(7, 8),
                chunk_rows=700,
            )
            self.assertGreaterEqual(float(nn_map[0.05]["W_15"].min()), 0.0)

    def test_05_soft_rank_logit_and_z12_safe_zones(self) -> None:
        z = np.linspace(-11.0, 11.0, 201)
        zs = isc.soft_from_uniform_rl(z, 3e-4)
        self.assertTrue(np.all(np.diff(zs) > 0.0))
        self.assertLess(float(np.max(np.abs(zs))), 8.12)

        rng = np.random.default_rng(99)
        n = 6000
        mrs = rng.uniform(5.0, 60.0, size=n)
        vel = rng.uniform(1.0, 12.0, size=n)
        y = np.zeros(n, dtype=np.int8)
        # Positives exist ONLY outside mrs < 15.5 and outside (vel <= 5.2 & mrs <= 22.5)
        risky = (mrs >= 15.5) & ~((vel <= 5.2) & (mrs <= 22.5))
        y[risky] = (rng.uniform(size=int(np.sum(risky))) < 0.35).astype(np.int8)
        folds = np.tile(np.arange(5, dtype=np.int8), n // 5)
        scores = 0.03 * mrs + 0.05 * vel + rng.normal(0.0, 0.5, size=n)

        cv_rep = isc.verify_z12_safe_floor_cv(scores, y, folds, mrs, vel, mode="learned_0.99")
        self.assertTrue(cv_rep["passed_zero_heldout_frauds"])
        self.assertEqual(cv_rep["total_heldout_positives"], 0)
        self.assertGreaterEqual(cv_rep["pooled_auc_after"], cv_rep["pooled_auc_before"])

        # Order-preserving check: nunique preserved and relative order inside zone preserved
        zone = mrs < 14.0
        floored = isc.apply_order_preserving_zone_floor(scores, zone)
        self.assertEqual(len(np.unique(floored)), len(np.unique(scores)))
        self.assertLess(float(floored[zone].max()), float(floored[~zone].min()))
        np.testing.assert_array_equal(np.argsort(floored[zone]), np.argsort(scores[zone]))

        # Inject a fraud inside canonical zone -> export_validated_submission_csv must reject!
        y_bad = y.copy()
        y_bad[np.argmin(mrs)] = 1
        with tempfile.TemporaryDirectory() as tmp_d:
            with self.assertRaises(ValueError):
                isc.export_validated_submission_csv(
                    test_scores=rng.normal(size=500),
                    oof_rl=scores,
                    y=y_bad,
                    folds=folds,
                    output_csv_path=Path(tmp_d) / "bad.csv",
                    apply_z12=True,
                    z12_mode="canonical_fixed",
                    aux_cols={
                        "mrs_tr": mrs,
                        "vel_tr": vel,
                        "mrs_te": rng.uniform(5.0, 60.0, size=500),
                        "vel_te": rng.uniform(1.0, 12.0, size=500),
                    },
                    strict_shape=False,
                )

    def test_06_export_open_interval_calibration(self) -> None:
        rng = np.random.default_rng(7)
        n_tr, n_te = 1000, 400
        y = np.zeros(n_tr, dtype=np.int8)
        y[:40] = 1
        rng.shuffle(y)
        folds = np.tile(np.arange(5, dtype=np.int8), n_tr // 5)
        oof = y * 1.5 + rng.normal(size=n_tr)
        test_sc = rng.normal(size=n_te)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_csv = Path(tmp_d) / "sub_synth.csv"
            rec = isc.export_validated_submission_csv(
                test_scores=test_sc,
                oof_rl=oof,
                y=y,
                folds=folds,
                output_csv_path=out_csv,
                apply_z12=False,
                strict_shape=False,
            )
            self.assertTrue(out_csv.is_file())
            df = pl.read_csv(out_csv)
            self.assertEqual(df.columns, ["id", "is_fraud"])
            self.assertEqual(len(df), n_te)
            preds = df["is_fraud"].to_numpy()
            self.assertGreater(float(preds.min()), 0.0)
            self.assertLess(float(preds.max()), 1.0)
            self.assertGreater(rec["reference_oof_auc"], 0.70)

    def test_07_wave5_taxonomy_and_phase3_guardrails(self) -> None:
        self.assertEqual(isc.classify_family("sov_compact_lm_poe"), ("Family_A_LM", "A1_Compact_GPT2"))
        self.assertEqual(isc.classify_family("tabpfn35_350k"), ("Family_D_TabPFN", "D1_TabPFN35"))
        self.assertEqual(isc.classify_family("tabiclv2_strat_ens"), ("Family_D_TabPFN", "D2_TabICLv2"))

    def test_08_v4_tpu_lm_taxonomy_and_blacklist_guardrails(self) -> None:
        self.assertEqual(isc.classify_family("davut_gpt2_tpu_s2027_8ep_lse"), ("Family_A_LM", "A2_Natural_GPT2"))
        self.assertEqual(isc.classify_family("sov_tpu_gpt2m_lse"), ("Family_A_LM", "A3_GPT2_Medium"))
        self.assertEqual(isc.classify_family("maverick_ft_transformer"), ("Family_C_TabNN", "C3_FT_Transformer"))
        self.assertEqual(isc.classify_family("spec3w_lgb_l5_bag4"), ("Family_E_GLMBoost_Trees", "E1_LightGBM"))
        self.assertEqual(isc.classify_family("spec_hard_boundary_pure_lgb_bag4"), ("Family_E_GLMBoost_Trees", "E1_LightGBM"))
        for banned in ("sameer_gb10/gb10_bag_oof.npy", "wide_lm_stack.npy", "HeteroForecast_test.npy", "strike_blend.csv"):
            with self.assertRaises(ValueError):
                isc.assert_clean_source(banned)


if __name__ == "__main__":
    unittest.main(verbosity=2)
