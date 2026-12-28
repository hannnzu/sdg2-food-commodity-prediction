"""Tests Tahap 9: validasi input, fitur inferensi, prediksi, monitoring."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.panel_data import COMMODITY_SLUGS, JAVA_PROVINCES
from src.panel_features import _build_features_core
from src.panel_models import GLOBAL_FEATURES, add_fixed_onehot_columns
from src.panel_predict import (
    TrainedSystem,
    add_early_warning,
    build_inference_features,
    monitoring_evaluation,
    predict_feature_rows,
    predict_next_day,
    train_system,
    validate_panel_input,
)


def synthetic_panel(n_days: int = 90, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    parts = []
    for ci, commodity in enumerate(COMMODITY_SLUGS):
        for pi, province in enumerate(JAVA_PROVINCES):
            base = 10000.0 + 1000 * ci + 100 * pi
            steps = rng.choice([0.0, 0.0, 0.0, 50.0, -50.0, 100.0], size=n_days)
            price = base + np.cumsum(steps)
            parts.append(pd.DataFrame({
                "date": dates, "commodity": commodity, "province": province,
                "price": price, "is_observed": True,
            }))
    return pd.concat(parts, ignore_index=True)


def synthetic_features(n_days: int = 220) -> pd.DataFrame:
    panel = synthetic_panel(n_days=n_days)
    # Geser kalender agar target_date berada di rentang train/validation.
    panel["date"] = panel["date"] - pd.Timedelta(days=400)
    features, _ = _build_features_core(
        panel_df=panel, max_target_date=panel["date"].max()
    )
    features = add_fixed_onehot_columns(features)
    features["y_pct"] = features["y_diff"] / features["price_t"]
    return features


class TestValidatePanelInput(unittest.TestCase):
    def test_valid_panel_passes(self) -> None:
        out = validate_panel_input(synthetic_panel())
        self.assertEqual(out[["commodity", "province"]].drop_duplicates().shape[0], 60)

    def test_missing_series_rejected(self) -> None:
        panel = synthetic_panel()
        panel = panel.loc[~((panel["commodity"] == "beras") & (panel["province"] == "Banten"))]
        with self.assertRaisesRegex(ValueError, "60 deret"):
            validate_panel_input(panel)

    def test_nan_rejected(self) -> None:
        panel = synthetic_panel()
        panel.loc[panel.index[0], "price"] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            validate_panel_input(panel)

    def test_inconsistent_last_date_rejected(self) -> None:
        panel = synthetic_panel()
        mask = (panel["commodity"] == "beras") & (panel["province"] == "Banten")
        panel = panel.loc[~(mask & (panel["date"] == panel["date"].max()))]
        with self.assertRaisesRegex(ValueError, "tidak konsisten"):
            validate_panel_input(panel)

    def test_short_history_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "riwayat"):
            validate_panel_input(synthetic_panel(n_days=20))


class TestInferenceFeatures(unittest.TestCase):
    def test_sixty_rows_target_next_day(self) -> None:
        panel = synthetic_panel()
        rows = build_inference_features(panel)
        self.assertEqual(len(rows), 60)
        self.assertTrue((rows["feature_date"] == panel["date"].max()).all())
        self.assertTrue(
            (rows["target_date"] == panel["date"].max() + pd.Timedelta(days=1)).all()
        )
        self.assertFalse(rows[list(GLOBAL_FEATURES)].isna().any().any())


class TestEarlyWarning(unittest.TestCase):
    def test_warning_requires_gate_and_rise(self) -> None:
        df = pd.DataFrame({
            "gate_active": [True, True, False],
            "pred_change_pct": [3.0, 1.0, 5.0],
        })
        out = add_early_warning(df, threshold_pct=2.0)
        self.assertEqual(out["early_warning"].tolist(), [True, False, False])


class TestTrainPredictMonitoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.features = synthetic_features()
        cls.cutoff = cls.features["target_date"].max()
        cls.system = train_system(cls.features, cutoff=cls.cutoff)

    def test_system_metadata_and_quantiles(self) -> None:
        self.assertIsInstance(self.system, TrainedSystem)
        self.assertFalse(self.system.metadata["test_period_used_for_training"])
        for model in ("calibrated_hard", "weighted_hard"):
            self.assertEqual(set(self.system.quantiles[model]), set(COMMODITY_SLUGS))
            for commodity in COMMODITY_SLUGS:
                q = self.system.quantiles[model][commodity]
                self.assertGreaterEqual(q["0.9"], q["0.8"])
                self.assertGreaterEqual(q["0.8"], 0.0)

    def test_predict_next_day_sixty_rows_intervals_contain_pred(self) -> None:
        pred = predict_next_day(self.system, synthetic_panel())
        self.assertEqual(len(pred), 60)
        self.assertTrue(((pred["lower_80"] <= pred["pred_price"])
                         & (pred["pred_price"] <= pred["upper_80"])).all())
        self.assertTrue(((pred["lower_90"] <= pred["lower_80"])
                         & (pred["upper_80"] <= pred["upper_90"])).all())
        self.assertTrue(pred["prob_change_calibrated"].between(0, 1).all())
        # Gate tidak aktif -> prediksi persis naif.
        inactive = pred.loc[~pred["gate_active"]]
        self.assertTrue((inactive["pred_price"] == inactive["price_t"]).all())

    def test_predict_weighted_model(self) -> None:
        rows = build_inference_features(synthetic_panel())
        pred = predict_feature_rows(self.system, rows, model="weighted_hard")
        self.assertEqual(len(pred), 60)
        with self.assertRaisesRegex(ValueError, "tidak dikenal"):
            predict_feature_rows(self.system, rows, model="model_ngawur")

    def test_monitoring_simulation_shape_and_flags(self) -> None:
        mon = monitoring_evaluation(
            self.features, window_days=30, cutoff=self.cutoff
        )
        self.assertEqual(len(mon), 120)  # 2 model x 60 deret
        self.assertTrue((mon["drift_flag"] == (mon["mae_model"] > mon["mae_naive"])).all())
        self.assertTrue(mon["note"].str.contains("simulasi").all())


if __name__ == "__main__":
    unittest.main()
