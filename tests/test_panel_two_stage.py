"""Unit tests for Stage 6 two-stage gating experiment."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.panel_two_stage import (
    THRESHOLD_GRID,
    apply_gate,
    assert_no_test_rows,
    change_label,
    select_threshold,
)


class TestPanelTwoStage(unittest.TestCase):
    def test_change_label_zero_vs_nonzero(self) -> None:
        labels = change_label(np.array([0.0, 500.0, -250.0, 0.0, 0.5]))
        np.testing.assert_array_equal(labels, np.array([0, 1, 1, 0, 1]))

    def test_gate_below_threshold_uses_naive_at_or_above_uses_regressor(self) -> None:
        prob = np.array([0.10, 0.50, 0.90])
        reg = np.array([11000.0, 12000.0, 13000.0])
        price_t = np.array([10000.0, 10000.0, 10000.0])
        pred, active = apply_gate(prob, reg, price_t, threshold=0.50)
        np.testing.assert_allclose(pred, np.array([10000.0, 12000.0, 13000.0]))
        np.testing.assert_array_equal(active, np.array([False, True, True]))

    def test_gate_scope_mask_forces_naive_outside_scope(self) -> None:
        prob = np.array([0.90, 0.90])
        reg = np.array([11000.0, 12000.0])
        price_t = np.array([10000.0, 10000.0])
        scope = np.array([True, False])
        pred, active = apply_gate(prob, reg, price_t, 0.50, scope_mask=scope)
        np.testing.assert_allclose(pred, np.array([11000.0, 10000.0]))
        np.testing.assert_array_equal(active, np.array([True, False]))

    def test_select_threshold_from_grid_with_tie_to_higher(self) -> None:
        curve = pd.DataFrame(
            {
                "threshold": [0.05, 0.10, 0.15, 0.20],
                "mean_improvement_pct": [1.0, 2.0, 2.0, 0.5],
            }
        )
        selected = select_threshold(curve)
        self.assertEqual(selected, 0.15)
        self.assertIn(selected, THRESHOLD_GRID)

    def test_assert_no_test_rows_rejects_test_period(self) -> None:
        ok = pd.DataFrame(
            {"target_date": pd.to_datetime(["2025-07-02"]), "split": ["validation"]}
        )
        assert_no_test_rows(ok)  # must not raise
        bad_date = pd.DataFrame(
            {"target_date": pd.to_datetime(["2025-07-03"]), "split": ["validation"]}
        )
        with self.assertRaises(AssertionError):
            assert_no_test_rows(bad_date)
        bad_split = pd.DataFrame(
            {"target_date": pd.to_datetime(["2025-07-02"]), "split": ["test"]}
        )
        with self.assertRaises(AssertionError):
            assert_no_test_rows(bad_split)


if __name__ == "__main__":
    unittest.main()
