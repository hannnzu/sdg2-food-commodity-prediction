"""Unit tests for Stage 7 two-stage refinements (pure logic + boundaries)."""

import numpy as np
import pandas as pd
import pytest

from src.panel_stage7 import (
    GAMMA_GRID,
    VARIANTS,
    WEIGHT_GRID,
    apply_soft_gate,
    calibrate,
    fit_isotonic_calibrator,
)
from src.panel_two_stage import assert_no_test_rows


def test_soft_gate_gamma1_blends_halfway_at_p_half():
    pred, weight = apply_soft_gate(
        np.array([0.5]), np.array([110.0]), np.array([100.0]), gamma=1.0
    )
    assert weight[0] == pytest.approx(0.5)
    assert pred[0] == pytest.approx(105.0)


def test_soft_gate_boundaries_zero_and_one():
    pred, weight = apply_soft_gate(
        np.array([0.0, 1.0]), np.array([110.0, 110.0]), np.array([100.0, 100.0])
    )
    assert pred[0] == pytest.approx(100.0)  # naive
    assert pred[1] == pytest.approx(110.0)  # full regressor
    assert weight.tolist() == [0.0, 1.0]


def test_soft_gate_gamma_sharpens_and_softens():
    args = (np.array([0.5]), np.array([110.0]), np.array([100.0]))
    _, w_low = apply_soft_gate(*args, gamma=0.5)
    _, w_high = apply_soft_gate(*args, gamma=2.0)
    assert w_low[0] > 0.5 > w_high[0]


def test_soft_gate_rejects_nonpositive_gamma():
    with pytest.raises(ValueError):
        apply_soft_gate(np.array([0.5]), np.array([1.0]), np.array([1.0]), gamma=0.0)


def test_soft_gate_clips_probabilities():
    pred, weight = apply_soft_gate(
        np.array([-0.2, 1.3]), np.array([110.0, 110.0]), np.array([100.0, 100.0])
    )
    assert weight.tolist() == [0.0, 1.0]
    assert pred.tolist() == [100.0, 110.0]


def test_isotonic_calibration_monotone_and_bounded():
    rng = np.random.default_rng(42)
    prob = rng.uniform(0, 1, 500)
    label = (rng.uniform(0, 1, 500) < prob).astype(int)
    iso = fit_isotonic_calibrator(prob, label)
    grid = np.linspace(0, 1, 21)
    cal = calibrate(iso, grid)
    assert np.all(np.diff(cal) >= -1e-12)
    assert cal.min() >= 0.0 and cal.max() <= 1.0


def test_isotonic_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        fit_isotonic_calibrator(np.array([0.1, 0.2]), np.array([1]))


def test_variant_and_grid_contract():
    assert len(VARIANTS) == 8
    assert GAMMA_GRID == (0.5, 1.0, 2.0)
    assert WEIGHT_GRID == (2.0, 3.0, 5.0)


def test_no_test_rows_guard_still_active():
    ok = pd.DataFrame({"target_date": ["2025-07-02"], "split": ["validation"]})
    assert_no_test_rows(ok)
    bad = pd.DataFrame({"target_date": ["2025-07-03"], "split": ["validation"]})
    with pytest.raises(AssertionError):
        assert_no_test_rows(bad)
