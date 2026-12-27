"""Unit tests for Stage 3 CV folds, target conversions, metrics, one-hot, and training filter."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.panel_data import COMMODITY_SLUGS, JAVA_PROVINCES
from src.panel_models import (
    ONEHOT_COMMODITY_COLS,
    ONEHOT_PROVINCE_COLS,
    _fit_predict_strategy_once,
    add_fixed_onehot_columns,
    compute_series_metrics,
    convert_target_pred_to_price,
    make_date_cv_folds,
)
from src.panel_features import FEATURE_COLUMNS


class TestPanelModelsStage3(unittest.TestCase):
    def test_date_cv_folds_chronological_and_disjoint(self) -> None:
        """CV validation dates must strictly follow training dates with zero overlap."""
        dates = pd.date_range("2022-02-01", "2022-05-01", freq="D")
        df = pd.DataFrame(
            {
                "target_date": np.tile(dates, 2),
                "commodity": ["beras"] * len(dates) + ["cabai_rawit"] * len(dates),
                "province": ["Banten"] * (2 * len(dates)),
            }
        )
        folds = make_date_cv_folds(df, n_splits=3)
        self.assertEqual(len(folds), 3)
        seen_val = []
        for tr_d, va_d in folds:
            self.assertLess(tr_d.max(), va_d.min())
            self.assertTrue(set(tr_d).isdisjoint(set(va_d)))
            seen_val.append(set(va_d))
        # Validation folds themselves must be pairwise disjoint
        self.assertTrue(seen_val[0].isdisjoint(seen_val[1]))
        self.assertTrue(seen_val[1].isdisjoint(seen_val[2]))

    def test_convert_target_pred_to_price(self) -> None:
        """Manual verification of y_diff and y_pct conversion back to price."""
        price_t = np.array([10000.0, 50000.0])
        pred_diff = np.array([500.0, -2500.0])
        pred_pct = np.array([0.05, -0.05])
        np.testing.assert_allclose(
            convert_target_pred_to_price(price_t, pred_diff, "y_diff"),
            np.array([10500.0, 47500.0]),
        )
        np.testing.assert_allclose(
            convert_target_pred_to_price(price_t, pred_pct, "y_pct"),
            np.array([10500.0, 47500.0]),
        )

    def test_compute_series_metrics_manual(self) -> None:
        """Manual verification of MAE, MAPE, MASE, naive MAE, and improvement %."""
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 190.0])  # abs err = [10, 10] -> MAE = 10; MAPE = (10% + 5%)/2 = 7.5%
        price_t = np.array([100.0, 160.0])  # naive abs err = [0, 40] -> naive MAE = 20
        m = compute_series_metrics(y_true, y_pred, price_t, train_naive_mae=5.0)
        self.assertAlmostEqual(float(m["mae"]), 10.0, places=8)
        self.assertAlmostEqual(float(m["mape_pct"]), 7.5, places=8)
        self.assertAlmostEqual(float(m["mase"]), 2.0, places=8)
        self.assertAlmostEqual(float(m["naive_mae"]), 20.0, places=8)
        self.assertAlmostEqual(float(m["improvement_pct"]), 50.0, places=8)
        self.assertTrue(bool(m["beats_naive"]))

    def test_fixed_onehot_preserves_all_16_columns_on_subset(self) -> None:
        """One-hot must produce all 10+6 fixed columns even when subset has only 1 category."""
        sub = pd.DataFrame({"commodity": ["beras"], "province": ["Banten"]})
        out = add_fixed_onehot_columns(sub)
        for col in ONEHOT_COMMODITY_COLS + ONEHOT_PROVINCE_COLS:
            self.assertIn(col, out.columns)
        self.assertEqual(len(ONEHOT_COMMODITY_COLS), len(COMMODITY_SLUGS))
        self.assertEqual(len(ONEHOT_PROVINCE_COLS), len(JAVA_PROVINCES))
        self.assertEqual(float(out.loc[0, "commodity_beras"]), 1.0)
        self.assertEqual(float(out.loc[0, "commodity_cabai_rawit"]), 0.0)
        self.assertEqual(float(out.loc[0, "province_Banten"]), 1.0)
        self.assertEqual(float(out.loc[0, "province_Jawa Timur"]), 0.0)

    def test_non_observed_target_rejected_from_training(self) -> None:
        """Training function must strictly reject any row with is_observed_target=False."""
        n = 4
        data = {c: [1.0] * n for c in FEATURE_COLUMNS}
        data.update(
            {
                "commodity": ["beras"] * n,
                "province": ["Banten"] * n,
                "price_t": [10000.0] * n,
                "y_diff": [0.0] * n,
                "y_pct": [0.0] * n,
                "is_observed_target": [True, True, False, True],
            }
        )
        df = add_fixed_onehot_columns(pd.DataFrame(data))
        with self.assertRaises(AssertionError):
            _fit_predict_strategy_once("global_ridge", df, df.iloc[:1], {"alpha": 1.0})


if __name__ == "__main__":
    unittest.main()
