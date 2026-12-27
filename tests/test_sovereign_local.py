"""
Zero-Tolerance Unit, Anti-Leakage, Mathematical Equivalence & Output Audit Suite
for `sovereign_local_pipeline.py` (Kaggle Playground Series S6E11).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest

import pytest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tokenizers import Tokenizer

THIS_DIR = Path(__file__).resolve().parents[1] / "src"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import sovereign_local_pipeline as slp
import validation_suite as vs


class TestSovereignPrimitives(unittest.TestCase):
    def test_floor_truncation_invariant_never_rounds(self) -> None:
        """Verifies int_, ten_, dec_ strictly use np.floor (never merging 13.6 and 14.4)."""
        x = np.array([13.6, 14.4, 0.80, 1269.35], dtype=np.float64)
        dk = slp.extract_float_digit_keys(x)
        np.testing.assert_array_equal(dk["int"], np.array([13, 14, 0, 1269], dtype=np.int64))
        np.testing.assert_array_equal(dk["ten"], np.array([1, 1, 0, 126], dtype=np.int64))
        np.testing.assert_array_equal(dk["dec"], np.array([136, 144, 8, 12693], dtype=np.int64))
        np.testing.assert_array_equal(dk["cents"], np.array([60, 40, 80, 35], dtype=np.int64))
        # Leading digits: "13" -> len=2, l1=21, l2=213; "1269" -> len=4, l1=41, l2=412
        np.testing.assert_array_equal(dk["l1"], np.array([21, 21, 10, 41], dtype=np.int64))
        np.testing.assert_array_equal(dk["l2"], np.array([213, 214, 100, 412], dtype=np.int64))

    @pytest.mark.network
    def test_gpt2_bpe_leading_space_and_trailing_zero_format_keys(self) -> None:
        """Verifies GPT-2 BPE prepends single space `' ' + v` and distinguishes `.8` vs `.80` vs `.0`."""
        gpt2 = Tokenizer.from_pretrained("gpt2")
        s = pd.Series(["13.8", "13.80", "13.0", "1371.37", "13.8"])
        res = slp.extract_bpe_and_format_from_strings(s, gpt2)

        # Leading space ensures first token of " 13.8" is "Ġ13", NOT "13"
        expected_t0 = gpt2.encode(" 13.8").tokens
        self.assertEqual(expected_t0[0], "Ġ13")
        # Row 0 and Row 4 are identical string "13.8" -> identical codes across all keys
        for k in ("t1", "t2", "tl", "tn", "slen", "tzfmt"):
            codes, _ = res["codes"][k]
            self.assertEqual(codes[0], codes[4])

        # "13.8" (len=4, dec="8", ends0=0) vs "13.80" (len=5, dec="80", ends0=1) vs "13.0" (len=4, dec="0", ends0=1)
        slen_c, _ = res["codes"]["slen"]
        tz_c, _ = res["codes"]["tzfmt"]
        self.assertNotEqual(slen_c[0], slen_c[1])
        self.assertNotEqual(tz_c[0], tz_c[1])
        self.assertNotEqual(tz_c[0], tz_c[2])
        self.assertNotEqual(tz_c[1], tz_c[2])

    def test_row_rarity_and_domain_features(self) -> None:
        kcnt_v24 = np.full((3, 24), 100.0, dtype=np.float32)
        kcnt_v24[0, 0] = 1.0
        kcnt_v24[0, 1] = 4.0
        kcnt_v24[0, 2] = 15.0
        amt = np.array([99.0, 9.0, 0.0], dtype=np.float32)
        bal = np.array([9.0, 99.0, 0.0], dtype=np.float32)
        for_tx = np.array([1, 1, 0], dtype=np.int8)
        ip_mis = np.array([1, 0, 1], dtype=np.int8)
        flags = np.zeros((3, 6), dtype=np.int8)
        flags[0, :3] = 1

        mat, names = slp.compute_row_rarity_and_domain_features(kcnt_v24, amt, bal, for_tx, ip_mis, flags)
        self.assertEqual(mat.shape, (3, 9))
        self.assertEqual(mat[0, names.index("row_rare_le2")], 1.0)
        self.assertEqual(mat[0, names.index("row_rare_le5")], 2.0)
        self.assertEqual(mat[0, names.index("row_rare_le20")], 3.0)
        self.assertEqual(mat[1, names.index("row_rare_le20")], 0.0)
        self.assertAlmostEqual(
            float(mat[0, names.index("amount_to_balance_ratio")]),
            float(np.log1p(99.0) - np.log1p(9.0)),
            places=5,
        )
        self.assertEqual(mat[0, names.index("foreign_x_ip_mismatch")], 1.0)
        self.assertEqual(mat[1, names.index("foreign_x_ip_mismatch")], 0.0)
        self.assertEqual(mat[0, names.index("flag_sum")], 3.0)

    def test_subtraction_te_exact_equivalence_and_zero_val_leakage(self) -> None:
        """
        1. Verifies subtraction `te_fold_bagged` matches explicit naive inner-loop TE to < 1e-6.
        2. Verifies mutating outer-val `y[b]` changes `(Ea, Eb, Et)` by strictly 0.0!
        3. Verifies shuffled pure-noise labels yield OOF AUC ~ 0.50 (no self-target leakage).
        """
        rng = np.random.default_rng(123)
        ntr, nte = 2000, 400
        y = (rng.random(ntr) < 0.05).astype(np.int8)
        KMAT = rng.integers(0, 60, size=(ntr + nte, 4), dtype=np.int32)
        NCAT = np.array([60, 60, 60, 60], dtype=np.int32)

        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        a, b = next(skf.split(np.zeros(ntr), y))

        Ea, Eb, Et = slp.te_fold_bagged(a, b, KMAT, y, NCAT, ntr=ntr, smooth=20.0, inner=5, seeds=(0, 1))

        # Reference explicit naive loop
        ya = y[a].astype(np.float64)
        Ea_ref = np.zeros_like(Ea)
        for s in (0, 1):
            for i_idx, o_idx in StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(a)), y[a]):
                pr = ya[i_idx].mean()
                for j in range(4):
                    sb = np.bincount(KMAT[a[i_idx], j], weights=ya[i_idx], minlength=60)
                    nb = np.bincount(KMAT[a[i_idx], j], minlength=60)
                    r = (sb + pr * 20.0) / (nb + 20.0)
                    Ea_ref[o_idx, j] += 0.5 * r[KMAT[a[o_idx], j]]

        np.testing.assert_allclose(Ea, Ea_ref, rtol=0, atol=1e-6)

        # Mutate outer validation labels y[b] -> must have ZERO effect on Ea, Eb, Et!
        y_corrupted = y.copy()
        y_corrupted[b] = 1 - y_corrupted[b]
        Ea2, Eb2, Et2 = slp.te_fold_bagged(a, b, KMAT, y_corrupted, NCAT, ntr=ntr, smooth=20.0, inner=5, seeds=(0, 1))
        np.testing.assert_array_equal(Ea, Ea2)
        np.testing.assert_array_equal(Eb, Eb2)
        np.testing.assert_array_equal(Et, Et2)

        # Shuffled target leakage check across all 5 folds
        oof_noise = np.zeros(ntr, dtype=np.float64)
        for tr_i, va_i in skf.split(np.zeros(ntr), y):
            ea_n, eb_n, _ = slp.te_fold_bagged(tr_i, va_i, KMAT, y, NCAT, ntr=ntr, smooth=20.0, inner=5, seeds=(0,))
            clf = slp.ChunkedNewtonCholeskyGLM(C=0.3).fit(slp.safe_logit(ea_n), y[tr_i])
            oof_noise[va_i] = clf.decision_function(slp.safe_logit(eb_n))
        auc_noise = roc_auc_score(y, oof_noise)
        self.assertTrue(0.42 <= auc_noise <= 0.58, f"Noise OOF AUC={auc_noise:.4f} indicates target leakage!")

    def test_fold_inside_gtest_discovers_planted_xor_and_ignores_val_labels(self) -> None:
        rng = np.random.default_rng(77)
        ntr, nte = 4000, 500
        ntot = ntr + nte
        u1 = rng.integers(0, 2, size=ntot, dtype=np.int32)
        u2 = rng.integers(0, 2, size=ntot, dtype=np.int32)
        u_noise = rng.integers(0, 4, size=ntot, dtype=np.int32)
        f_col = rng.standard_normal(ntot).astype(np.float32)

        # Plant strong pure XOR non-additive interaction between u1 and u2 on train
        xor_signal = (u1[:ntr] ^ u2[:ntr]) == 1
        probs = np.where(xor_signal, 0.25, 0.01)
        y = (rng.random(ntr) < probs).astype(np.int8)

        a = np.arange(0, 3200, dtype=np.int64)
        b = np.arange(3200, 4000, dtype=np.int64)
        disc_pool = {"flag_a": u1, "flag_b": u2, "noise_c": u_noise}
        float_pool = {"amt": f_col}

        Ja, Jb, Jt, JK, names = slp.discover_fold_inside_interactions(
            a, b, y, disc_pool, float_pool, set(), ntr=ntr, g_mult=1.5, min_excess=10.0, max_pairs=5, seeds=(0, 1)
        )
        self.assertIn("gj_flag_a_x_flag_b", names)
        self.assertEqual(Ja.shape[0], len(a))
        self.assertEqual(Jb.shape[0], len(b))
        self.assertEqual(Jt.shape[0], nte)

        # Corrupt y[b] -> selected interactions and encodings must be 100% identical!
        y_flip = y.copy()
        y_flip[b] = 1 - y_flip[b]
        Ja2, Jb2, Jt2, JK2, names2 = slp.discover_fold_inside_interactions(
            a, b, y_flip, disc_pool, float_pool, set(), ntr=ntr, g_mult=1.5, min_excess=10.0, max_pairs=5, seeds=(0, 1)
        )
        self.assertEqual(names, names2)
        np.testing.assert_array_equal(Ja, Ja2)
        np.testing.assert_array_equal(Jb, Jb2)
        np.testing.assert_array_equal(Jt, Jt2)
        np.testing.assert_array_equal(JK, JK2)

    def test_chunked_newton_cholesky_matches_sklearn_exact(self) -> None:
        rng = np.random.default_rng(99)
        X = rng.standard_normal((5000, 25), dtype=np.float32)
        logits_true = 0.6 * X[:, 0] - 0.5 * X[:, 1] - 3.5
        y = (rng.random(5000) < 1.0 / (1.0 + np.exp(-logits_true))).astype(np.int32)

        sk = LogisticRegression(C=0.3, solver="newton-cholesky", tol=1e-7, max_iter=200).fit(X.astype(np.float64), y)
        z_sk = sk.decision_function(X.astype(np.float64))

        with tempfile.TemporaryDirectory() as tmp:
            bin_p = Path(tmp) / "X.bin"
            ch = slp.ChunkedNewtonCholeskyGLM(C=0.3, tol=1e-7, max_iter=200, chunk_rows=1200).fit(X, y, scratch_bin=bin_p)
            z_ch = ch.decision_function_binary(bin_p, 5000, 25, chunk_rows=1200)

        np.testing.assert_allclose(z_ch, z_sk, rtol=0, atol=2e-5)
        self.assertLess(abs(roc_auc_score(y, z_ch) - roc_auc_score(y, z_sk)), 1e-10)

    @pytest.mark.memory
    def test_memory_ceiling_constant_strictly_under_850mb(self) -> None:
        self.assertLessEqual(slp.MAX_PEAK_RSS_MB, 850.0)
        rss = slp.MEM.check("unit_test_check", strict=True)
        self.assertLess(rss, 850.0)


class TestGeneratedSovereignOutputs(unittest.TestCase):
    """
    When `oof/sovereign_local/` contains trained sovereign pairs, forensically audits
    every pair via `validation_suite.audit_member` + verifies ablation CV discipline.
    """

    @pytest.mark.integration
    def test_audit_generated_sovereign_outputs_if_present(self) -> None:
        if not slp.OUT_DIR.is_dir():
            return
        oof_files = sorted(slp.OUT_DIR.glob("*_oof.npy"))
        if not oof_files:
            return

        required_prefixes = [
            "sov_glm_gen",
            "sov_glm_innov",
            "sov_lgb_glmboost_l4",
            "sov_lgb_glmboost_l3",
            "sov_xgb_glmboost_d2",
        ]
        found_names = {p.name[: -len("_oof.npy")] for p in oof_files}
        for req in required_prefixes:
            self.assertIn(req, found_names, f"Missing required sovereign model `{req}` in {slp.OUT_DIR}")

        reports = slp.audit_all_sovereign_members(slp.OUT_DIR)
        self.assertGreaterEqual(len(reports), 5)
        for rep in reports:
            self.assertTrue(rep["passed"], f"Audit failed for {rep['name']}: {rep['reasons']}")
            self.assertTrue(rep["metrics"]["fingerprint_ok"])
            self.assertTrue(rep["metrics"].get("parity_ok", True))

        ablation_p = slp.OUT_DIR / "ablation_report.json"
        self.assertTrue(ablation_p.is_file(), "Missing ablation_report.json")
        ab = json.loads(ablation_p.read_text(encoding="utf-8"))
        self.assertLess(ab["peak_rss_mb"], 850.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
