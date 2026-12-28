"""Unit tests for Stage 8 split conformal intervals (pure logic + boundaries)."""

import numpy as np
import pandas as pd
import pytest

from src.panel_conformal import conformal_quantile, interval_metrics, make_interval
from src.panel_two_stage import assert_no_test_rows


def test_conformal_quantile_finite_sample_correction():
    scores = np.arange(1, 101, dtype=float) / 100.0  # 0.01..1.00, n=100
    # ceil(101*0.8)=81 -> 81st smallest = 0.81 (naive 80% quantile would be 0.80)
    assert conformal_quantile(scores, 0.80) == pytest.approx(0.81)
    assert conformal_quantile(scores, 0.90) == pytest.approx(0.91)


def test_conformal_quantile_small_n_caps_at_max():
    assert conformal_quantile(np.array([0.1, 0.5]), 0.90) == pytest.approx(0.5)


def test_conformal_quantile_rejects_bad_input():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.8)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([0.1]), 1.0)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([-0.1]), 0.8)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([np.nan]), 0.8)


def test_interval_contains_pred_and_clips_at_zero():
    pred = np.array([100.0, 10.0])
    price_t = np.array([100.0, 100.0])
    lower, upper = make_interval(pred, price_t, q=0.5)
    assert lower.tolist() == [50.0, 0.0]  # second clipped, not negative
    assert upper.tolist() == [150.0, 60.0]
    assert (lower <= pred).all() and (upper >= pred).all()


def test_interval_zero_q_collapses_to_pred():
    lower, upper = make_interval(np.array([123.0]), np.array([100.0]), q=0.0)
    assert lower[0] == upper[0] == 123.0


def test_interval_metrics_coverage_and_width():
    m = interval_metrics(
        y_true=np.array([100.0, 200.0]),
        lower=np.array([90.0, 150.0]),
        upper=np.array([110.0, 190.0]),
        price_t=np.array([100.0, 200.0]),
    )
    assert m["coverage"] == pytest.approx(0.5)
    assert m["median_width_rp"] == pytest.approx(30.0)
    assert m["median_width_pct_price"] == pytest.approx(20.0)


def test_assert_no_test_rows_boundary():
    ok = pd.DataFrame({"target_date": pd.to_datetime(["2025-07-02"])})
    assert_no_test_rows(ok)
    bad = pd.DataFrame({"target_date": pd.to_datetime(["2025-07-03"])})
    with pytest.raises(AssertionError):
        assert_no_test_rows(bad)
