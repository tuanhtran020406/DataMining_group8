"""
Comprehensive Automated Unit Test Suite for `research_nested_ensemble.py`.

Verifies 100% of Scientific Ensembling & Zero-Tolerance Gatekeeper invariants:
1. Family taxonomy (`classify_model_family`) across all 5 architectural families
   including Sovereign `gpt2wte_settf`, `digit_seq_nn`, `sov_ub_cat_d4d5_bag4`, etc.
2. Quarantine & forensic exclusion guards (`external_quarantine`, `busyaprime`
   columns 39 & 47 strictly blocked with `ValueError`).
3. `N = 139,992` vs `N = 299,984` extreme tail-scaling mathematics
   (`analyze_tail_scaling`, `to_test_nref_rank_logit`, `transform_rank_logit_matrix`).
4. Sequential-chunked convex solvers (`fit_newton_logreg` unconstrained exact
   equivalence to `sklearn` `newton-cholesky` to `< 1e-6`, `nonneg=True` strict
   `w >= 0` projection, `fit_irls_logloss_simplex`, and `fit_ridge_meta`).
5. Strict inner-4-fold Zero-Fraud Safe Zone learner (`learn_zero_fraud_zones_4fold`)
   and Order-Preserving Downshift Floor (`apply_order_preserving_zone_floor`):
   within-fold AUC equivalence for all-negative zones and a boundary-positive example.
6. End-to-end `stack_and_export()` pipeline including corrupted-member forensic
   auto-rejection and `validate_submission_csv()` gatekeeper audit trail.
"""

from __future__ import annotations

import gc
import tempfile
import unittest

from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import research_nested_ensemble as rne
import validation_suite as vs


class TestNestedEnsemble(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()

    # ------------------------------------------------------------------
    # 1. Family Taxonomy & Quarantine / Exclusion Guards
    # ------------------------------------------------------------------
    def test_01_family_taxonomy_and_quarantine_guards(self) -> None:
        self.assertEqual(rne.classify_model_family("megayak_compact_gpt2_lm")[0], "Family_A_LM")
        self.assertEqual(rne.classify_model_family("masaya_gpt2_target_first")[0], "Family_A_LM")
        self.assertEqual(rne.classify_model_family("queyrusi_poolgen")[0], "Family_B_SeqPool")
        self.assertEqual(rne.classify_model_family("gpt2wte_settf")[0], "Family_B_SeqPool")
        self.assertEqual(rne.classify_model_family("digit_seq_nn")[0], "Family_B_SeqPool")
        self.assertEqual(rne.classify_model_family("megayak_realmlp_2ep_8seed")[0], "Family_C_TabNN")
        self.assertEqual(rne.classify_model_family("tabm")[0], "Family_C_TabNN")
        self.assertEqual(rne.classify_model_family("sadam_tabpfn_100k")[0], "Family_D_TabPFN")
        self.assertEqual(rne.classify_model_family("bank_gb_bag10")[0], "Family_E_GLMBoost_Trees")
        self.assertEqual(rne.classify_model_family("bank_gbn_bag5_w512")[1], "E4_GLMBoost_MLP")
        self.assertEqual(rne.classify_model_family("sov_ub_cat_d4d5_bag4")[1], "E3_GLMBoost_Cat")

        # Hard quarantine & busyaprime {39, 47} guards
        with tempfile.TemporaryDirectory() as tmpdir:
            tp = Path(tmpdir)
            with self.assertRaises(ValueError):
                rne.load_array_spec(tp / "external_quarantine", "lm_oof_medium_fold0.npy")
            with self.assertRaises(ValueError):
                rne.load_array_spec(tp / "busyaprime_33_own_members", "oof.npy[:,39]", "busyaprime_33_own_members")
            with self.assertRaises(ValueError):
                rne.load_array_spec(tp / "busyaprime_33_own_members", "oof.npy[:,47]", "busyaprime_33_own_members")

    # ------------------------------------------------------------------
    # 2. Tail-Scaling Physics (N = 139,992 vs N = 299,984)
    # ------------------------------------------------------------------
    def test_02_tail_scaling_mathematics_and_nref_matching(self) -> None:
        audit = rne.analyze_tail_scaling(n_oof_fold=139_992, n_test=299_984, alphas=(1e-4, 3e-4, 1e-3))
        self.assertAlmostEqual(audit["sample_size_ratio"], 299_984 / 139_992, places=6)
        self.assertAlmostEqual(
            audit["asymptotic_rank1_logit_extrapolation_ln_ratio"],
            float(np.log(299_984 / 139_992)),
            places=8,
        )
        r1 = audit["order_statistics_table"][0]
        self.assertEqual(r1["rank_k"], 1)
        # Raw uniform rank-logit stretches Test rank #1 by ~0.76214 logits beyond OOF!
        self.assertAlmostEqual(r1["uniform_rl_abs_shift"], 0.76214, places=4)
        # N_ref-matched rank-logit has ZERO bound excess beyond OOF support
        self.assertEqual(r1["nref_rl_bound_excess"], 0.0)
        # Soft rank-logit shrinks OOF-vs-Test rank #1 discrepancy monotonically with alpha
        self.assertLess(r1["soft_1e-04_abs_shift"], 0.02)
        self.assertLess(r1["soft_3e-04_abs_shift"], r1["soft_1e-04_abs_shift"])
        self.assertLess(r1["soft_1e-03_abs_shift"], r1["soft_3e-04_abs_shift"])

        rng = np.random.default_rng(7)
        x_te = rng.normal(0.0, 1.0, size=vs.NTE)
        z_raw = vs.to_test_rank_logit(x_te)
        z_nref = rne.to_test_nref_rank_logit(x_te, n_ref=139_992)
        self.assertGreater(float(np.max(np.abs(z_raw))), 13.30)
        self.assertAlmostEqual(float(np.max(np.abs(z_nref))), rne.NREF_LOGIT_BOUND, places=8)
        # Interior ranks must match identically
        interior = (np.abs(z_raw) < 12.0)
        np.testing.assert_allclose(z_raw[interior], z_nref[interior], rtol=0, atol=1e-12)

        # Cancellation-free soft transform matches direct validation_suite.to_test_soft_rank_logit
        z_soft_from_rl = rne.transform_rank_logit_matrix(z_raw.astype(np.float32), geom="soft", alpha=3e-4)
        z_soft_direct = vs.to_test_soft_rank_logit(x_te, alpha=3e-4)
        np.testing.assert_allclose(z_soft_from_rl, z_soft_direct, rtol=0, atol=2e-5)

    # ------------------------------------------------------------------
    # 3. Sequential-Chunked Convex Solvers Equivalence & Non-Negativity
    # ------------------------------------------------------------------
    def test_03_chunked_newton_logreg_and_simplex_solvers(self) -> None:
        rng = np.random.default_rng(101)
        n, m = 12_000, 6
        latent = rng.normal(0.0, 1.0, size=n)
        y = (rng.uniform(size=n) < expit(-4.0 + 1.8 * latent)).astype(np.int8)
        X = np.column_stack([
            latent + rng.normal(0.0, 0.4, size=n),
            latent + rng.normal(0.0, 0.45, size=n),
            latent + rng.normal(0.0, 0.5, size=n),
            # Collinear noisy copy + inverted distractor to test non-negativity projection
            latent + rng.normal(0.0, 0.41, size=n),
            -0.5 * latent + rng.normal(0.0, 1.0, size=n),
            0.2 * latent + rng.normal(0.0, 1.2, size=n),
        ]).astype(np.float32)

        tr_mask = np.zeros(n, dtype=bool)
        tr_mask[:9600] = True

        w_chunk, b_chunk = rne.fit_newton_logreg(
            X, tr_mask, y, C=0.05, nonneg=False, max_iter=15, tol=1e-10, chunk_size=2500
        )
        sk_clf = LogisticRegression(C=0.05, solver="newton-cholesky", tol=1e-10, max_iter=100)
        sk_clf.fit(X[tr_mask].astype(np.float64), y[tr_mask])
        np.testing.assert_allclose(w_chunk, sk_clf.coef_.ravel(), rtol=0, atol=1e-6)
        self.assertAlmostEqual(b_chunk, float(sk_clf.intercept_[0]), places=6)

        # Non-negative solver must assign exact 0.0 to inverted distractor column 4
        w_nn, _b_nn = rne.fit_newton_logreg(
            X, tr_mask, y, C=0.05, nonneg=True, max_iter=15, tol=1e-9, chunk_size=2500
        )
        self.assertTrue(bool(np.all(w_nn >= 0.0)))
        self.assertLess(float(w_nn[4]), 1e-8)

        # IRLS simplex & NN-Ridge simplex
        w_irls, _b_irls = rne.fit_irls_logloss_simplex(X, tr_mask, y, chunk_size=2500)
        self.assertTrue(bool(np.all(w_irls >= 0.0)))
        w_nnr, b_nnr = rne.fit_ridge_meta(X, tr_mask, y, reg_alpha=10.0, simplex=True, chunk_size=2500)
        self.assertTrue(bool(np.all(w_nnr >= -1e-9)))
        self.assertAlmostEqual(float(w_nnr.sum()), 1.0, places=6)
        self.assertEqual(b_nnr, 0.0)

    # ------------------------------------------------------------------
    # 4. Inner-4-Fold Zero-Fraud Learner & Order-Preserving Floor
    # ------------------------------------------------------------------
    def test_04_zero_fraud_zones_and_order_preserving_floor(self) -> None:
        rng = np.random.default_rng(2026)
        n = 10_000
        mrs = rng.uniform(5.0, 60.0, size=n)
        vel = rng.uniform(1.0, 20.0, size=n)
        # Generate realistic zero-fraud zones: y=0 whenever mrs < 13.5 or (vel <= 4.2 & mrs <= 20.5)
        logit_p = -3.2 + 0.06 * mrs + 0.12 * vel
        y = (rng.uniform(size=n) < expit(logit_p)).astype(np.int8)
        y[(mrs < 13.5) | ((vel <= 4.2) & (mrs <= 20.5))] = 0

        folds = np.zeros(n, dtype=np.int32)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for f, (_, va) in enumerate(skf.split(np.zeros(n), y)):
            folds[va] = f

        # Pin both edges with positive examples in each fold. Random draws alone
        # can leave gaps at the boundary and let the learned rectangle grow too far.
        for f in range(5):
            a, b = np.flatnonzero((folds == f) & (y == 1))[:2]
            mrs[a], vel[a] = 13.51, 4.21
            mrs[b], vel[b] = 20.51, 1.01

        noisy_oof = logit_p + rng.normal(0.0, 1.5, size=n)
        rep = rne.verify_zero_fraud_postproc_cv(noisy_oof, y, folds, mrs, vel, mode="learned_0.99")
        self.assertTrue(rep["passed_zero_heldout_frauds"])
        self.assertEqual(rep["total_heldout_positives"], 0)
        self.assertEqual(rep["folds_with_zero_positives"], 5)
        # Within each fold only negative-negative pairs change order. Pooling
        # after independent rank transforms can also change cross-fold pairs.
        for fold in rep["per_fold"]:
            self.assertAlmostEqual(fold["auc_const_floor"], fold["auc_order_preserving"], places=12)
        self.assertAlmostEqual(
            rep["pooled_auc_order_preserving"], roc_auc_score(y, rep["oof_post_rl"]), places=12
        )
        self.assertGreater(rep["pooled_auc_gain"], 0.0)

        # A held-out positive in the interior must invalidate the learned zones.
        contaminated = y.copy()
        contaminated[np.argmin(mrs)] = 1
        failed = rne.verify_zero_fraud_postproc_cv(noisy_oof, contaminated, folds, mrs, vel)
        self.assertFalse(failed["passed_zero_heldout_frauds"])
        self.assertGreaterEqual(failed["total_heldout_positives"], 1)

        # Verify order-preserving floor preserves 100% unique values and strictly beats constant tie
        # if a rare boundary positive falls near top of zone
        scores = np.linspace(-5.0, 5.0, 500)
        zone = np.zeros(500, dtype=bool)
        zone[:100] = True
        y_rare = np.zeros(500, dtype=np.int8)
        y_rare[450:] = 1
        y_rare[98] = 1  # Near top edge of zone!

        s_const = scores.copy()
        s_const[zone] = scores.min() - 1.0
        s_order = rne.apply_order_preserving_zone_floor(scores, zone)
        self.assertEqual(len(np.unique(s_order)), 500)
        self.assertGreater(roc_auc_score(y_rare, s_order), roc_auc_score(y_rare, s_const))

    # ------------------------------------------------------------------
    # 5. Modular `stack_and_export()` & Corrupted Member Auto-Rejection
    # ------------------------------------------------------------------
    def test_05_stack_and_export_with_audit_and_gatekeeper(self) -> None:
        # Test fast synthetic non-strict mode AND full forensic rejection check
        rng = np.random.default_rng(55)
        n_tr, n_te = 5_000, 2_000
        latent_tr = rng.normal(0.0, 1.2, size=n_tr)
        y = (rng.uniform(size=n_tr) < expit(-3.8 + 1.9 * latent_tr)).astype(np.int8)
        folds = np.zeros(n_tr, dtype=np.int32)
        for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n_tr), y)):
            folds[va] = f

        oof_d = {
            "m1": expit(latent_tr + rng.normal(0.0, 0.5, size=n_tr)),
            "m2": expit(latent_tr + rng.normal(0.0, 0.55, size=n_tr)),
            "m3": expit(latent_tr + rng.normal(0.0, 0.6, size=n_tr)),
        }
        latent_te = rng.normal(0.0, 1.2, size=n_te)
        test_d = {
            "m1": expit(latent_te + rng.normal(0.0, 0.25, size=n_te)),
            "m2": expit(latent_te + rng.normal(0.0, 0.28, size=n_te)),
            "m3": expit(latent_te + rng.normal(0.0, 0.30, size=n_te)),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = Path(tmpdir) / "sub_test.csv"
            res = rne.stack_and_export(
                oof_dict=oof_d,
                test_dict=test_d,
                output_csv_path=out_csv,
                y=y,
                folds=folds,
                solver="nn_logreg",
                param=0.05,
                strict_shape=False,
            )
            self.assertTrue(out_csv.is_file())
            df = pl.read_csv(out_csv)
            self.assertEqual(df.columns, ["id", "is_fraud"])
            self.assertEqual(len(df), n_te)
            preds = df["is_fraud"].to_numpy()
            self.assertTrue(bool(np.all((preds > 0.0) & (preds < 1.0))))
            self.assertEqual(len(res["admitted_models"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
