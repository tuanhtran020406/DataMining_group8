from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import final_day_3config_sprint as sprint


def test_blacklist_guard_blocks_traps_and_allows_clean() -> None:
    clean = [
        {"name": "davut_gpt2_tpu_s2027_8ep_lse", "source_group": "ext_nov26_tpu_lm"},
        {"name": "spec3w_lgb_l5_bag4", "source_group": "sov_cloud_wave6"},
        {"name": "megayak_v18_glm_boost_foldavg", "source_group": "ext_nov26_clean"},
        {"name": "next2060_glmboost_refit3", "source_group": "ext_68"},
    ]
    sprint.assert_no_blacklisted_models(clean)

    for bad in (
        {"name": "sameershaikh27_10f_xgb", "source_group": "ext_nov26"},
        {"name": "sameer_gb10_lgb", "source_group": "ext_nov26"},
        {"name": "board_model_v2", "source_group": "ext_nov26"},
        {"name": "some_ext_refit", "source_group": "ext_nov26"},
    ):
        with pytest.raises(ValueError):
            sprint.assert_no_blacklisted_models([bad])


def test_bounded_safe_z3_respects_strict_002_cap_and_z12_floor() -> None:
    rng = np.random.default_rng(42)
    n = 10_000
    scores = rng.normal(0.0, 2.0, size=n)
    z12 = np.zeros(n, dtype=bool)
    z12[:300] = True
    z3 = z12.copy()
    z3[300:600] = True

    p_z12, dp0 = sprint.apply_bounded_safe_z3(scores, z12, z3, max_shift=0.0)
    assert dp0 == 0.0
    p_new, dp = sprint.apply_bounded_safe_z3(scores, z12, z3, max_shift=0.014)
    assert dp < 0.02, f"Bounded Safe-Z3 exceeded 0.02 cap: {dp}"
    assert float(np.max(p_new[z12])) < float(np.min(p_new[~z12]))
    assert np.all(np.isfinite(p_new))
    assert float(np.min(p_new)) > 0.0 and float(np.max(p_new)) < 1.0


@pytest.mark.integration
def test_aux_data_zero_fraud_invariants() -> None:
    aux = sprint.load_aux_data()
    assert len(aux["y"]) == sprint.NTR
    assert len(aux["test_ids"]) == sprint.NTE
    assert int(np.sum(aux["y"][aux["z12_tr"]])) == 0
    assert int(np.sum(aux["y"][aux["z3_tr"]])) == 0
