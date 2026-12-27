"""Unit tests for Stage 2 anti-leakage feature engineering on the 10x6 panel."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.panel_features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    build_stage2_features,
)


def _make_synthetic_panel(
    start: str,
    end: str,
    price_map: dict[tuple[str, str], list[float]] | None = None,
    observed_override: dict[tuple[str, str], list[bool]] | None = None,
) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    if price_map is None:
        price_map = {
            ("beras", "Banten"): [10000.0 + i * 10 for i in range(n)],
            ("beras", "DKI Jakarta"): [12000.0 + i * 20 for i in range(n)],
        }
    parts = []
    for (comm, prov), prices in price_map.items():
        obs = observed_override[(comm, prov)] if observed_override else [True] * n
        parts.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "commodity": comm,
                    "province": prov,
                    "price": prices,
                    "is_observed": obs,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


class TestPanelFeaturesStage2(unittest.TestCase):
    def test_no_future_price_leakage_after_t(self) -> None:
        """Changing prices strictly after day t must not alter features on feature_date <= t."""
        panel_orig = _make_synthetic_panel("2022-01-01", "2022-02-20")
        panel_mod = panel_orig.copy()
        cutoff = pd.Timestamp("2022-02-05")
        panel_mod.loc[panel_mod["date"] > cutoff, "price"] *= 5.0

        res_orig = build_stage2_features(
            panel_orig, max_target_date=pd.Timestamp("2022-02-20"), validate_counts=False
        ).features_df
        res_mod = build_stage2_features(
            panel_mod, max_target_date=pd.Timestamp("2022-02-20"), validate_counts=False
        ).features_df

        sub_orig = res_orig.loc[res_orig["feature_date"] <= cutoff, list(FEATURE_COLUMNS)].reset_index(drop=True)
        sub_mod = res_mod.loc[res_mod["feature_date"] <= cutoff, list(FEATURE_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(sub_orig, sub_mod)

    def test_manual_rolling_pct_change_and_spatial_features(self) -> None:
        """Verify hand-calculated rolling mean/std, pct_change, and leave-one-out spatial ratios."""
        dates = pd.date_range("2022-01-01", "2022-02-05", freq="D")
        n = len(dates)
        # Province A: constant 100 until index 30 (2022-01-31), then 110 on index 31 (2022-02-01)
        p_a = [100.0] * 31 + [110.0] + [110.0] * (n - 32)
        # Province B: constant 200 until index 30, then 220 on index 31
        p_b = [200.0] * 31 + [220.0] + [220.0] * (n - 32)
        # Province C: constant 300 until index 30, then 320 on index 31
        p_c = [300.0] * 31 + [320.0] + [320.0] * (n - 32)

        panel = _make_synthetic_panel(
            "2022-01-01",
            "2022-02-05",
            price_map={
                ("beras", "Banten"): p_a,
                ("beras", "DKI Jakarta"): p_b,
                ("beras", "Jawa Barat"): p_c,
            },
        )
        res = build_stage2_features(
            panel, max_target_date=pd.Timestamp("2022-02-05"), validate_counts=False
        ).features_df

        # Inspect feature_date = 2022-02-01 (index 31) for Banten
        row = res.loc[
            (res["province"] == "Banten") & (res["feature_date"] == pd.Timestamp("2022-02-01"))
        ].iloc[0]

        # Window of 7 days ending at index 31 for Banten: [100, 100, 100, 100, 100, 100, 110]
        win7 = np.array([100.0] * 6 + [110.0])
        self.assertAlmostEqual(float(row["roll_mean_7"]), float(win7.mean()), places=8)
        self.assertAlmostEqual(float(row["roll_std_7"]), float(win7.std(ddof=1)), places=8)
        self.assertAlmostEqual(float(row["pct_change_1"]), (110.0 - 100.0) / 100.0, places=8)
        self.assertAlmostEqual(float(row["pct_change_7"]), (110.0 - 100.0) / 100.0, places=8)

        # Other 2 provinces mean on 2022-01-31 = (200 + 300)/2 = 250; on 2022-02-01 = (220 + 320)/2 = 270
        self.assertAlmostEqual(float(row["price_ratio_other_provinces"]), 110.0 / 270.0, places=8)
        self.assertAlmostEqual(float(row["other_provinces_pct_change_1"]), (270.0 - 250.0) / 250.0, places=8)

    def test_manual_persistence_and_gap_features(self) -> None:
        """Verify streak, last_nonzero_change_pct, zero_change_share_*, and gap_days_since_observed."""
        dates = pd.date_range("2022-01-01", "2022-02-05", freq="D")
        n = len(dates)
        # Keep prices constant at 100 except a jump to 120 on 2022-01-29 (idx 28), then flat at 120
        # On t = 2022-01-31 (idx 30):
        #   - streak = 2 (idx 29 and idx 30 unchanged)
        #   - last_nonzero_change_pct = (120 - 100) / 100 = 0.20
        #   - among last 7 changes (idx 24..30), only idx 28 is nonzero -> zero_change_share_7 = 6/7
        #   - among last 14 changes -> 13/14; among last 30 changes -> 29/30
        prices = [100.0] * 28 + [120.0] * (n - 28)
        obs = [True] * n
        # Make 2022-01-30 (idx 29) and 2022-01-31 (idx 30) ffilled (not observed) -> gap_days = 2 on idx 30
        obs[29] = False
        obs[30] = False

        panel = _make_synthetic_panel(
            "2022-01-01",
            "2022-02-05",
            price_map={("beras", "Banten"): prices, ("beras", "DKI Jakarta"): [200.0] * n},
            observed_override={("beras", "Banten"): obs, ("beras", "DKI Jakarta"): [True] * n},
        )
        res = build_stage2_features(
            panel, max_target_date=pd.Timestamp("2022-02-05"), validate_counts=False
        ).features_df

        row = res.loc[
            (res["province"] == "Banten") & (res["feature_date"] == pd.Timestamp("2022-01-31"))
        ].iloc[0]

        self.assertEqual(int(row["unchanged_streak_days"]), 2)
        self.assertAlmostEqual(float(row["last_nonzero_change_pct"]), 0.20, places=8)
        self.assertAlmostEqual(float(row["zero_change_share_7"]), 6.0 / 7.0, places=8)
        self.assertAlmostEqual(float(row["zero_change_share_14"]), 13.0 / 14.0, places=8)
        self.assertAlmostEqual(float(row["zero_change_share_30"]), 29.0 / 30.0, places=8)
        self.assertEqual(int(row["gap_days_since_observed"]), 2)
        self.assertEqual(int(row["is_observed_t"]), 0)

    def test_split_boundaries_warmup_and_metadata_exclusion(self) -> None:
        """Verify split boundaries (no test rows), earliest warm-up target, and metadata separation."""
        panel = _make_synthetic_panel("2022-01-01", "2025-07-05")
        res = build_stage2_features(
            panel, max_target_date=pd.Timestamp("2025-07-02"), validate_counts=False
        )
        df = res.features_df

        # Warm-up: earliest target_date = 2022-02-01 (30 warm-up days dropped), zero NaNs
        self.assertEqual(res.warmup_dropped_per_series, 30)
        self.assertEqual(df["feature_date"].min(), pd.Timestamp("2022-01-31"))
        self.assertEqual(df["target_date"].min(), pd.Timestamp("2022-02-01"))
        self.assertEqual(df["target_date"].max(), pd.Timestamp("2025-07-02"))
        self.assertFalse(df[list(FEATURE_COLUMNS)].isna().any().any())

        # Exact split boundaries
        self.assertEqual(
            df.loc[df["target_date"] == pd.Timestamp("2024-11-18"), "split"].unique().tolist(),
            ["train"],
        )
        self.assertEqual(
            df.loc[df["target_date"] == pd.Timestamp("2024-11-19"), "split"].unique().tolist(),
            ["validation"],
        )
        self.assertEqual(
            df.loc[df["target_date"] == pd.Timestamp("2025-07-02"), "split"].unique().tolist(),
            ["validation"],
        )
        self.assertFalse((df["target_date"] == pd.Timestamp("2025-07-03")).any())
        self.assertFalse((df["target_date"] > pd.Timestamp("2025-07-02")).any())

        # Metadata columns strictly excluded from features
        for col in ("is_observed_target", "y_price", "y_diff", *METADATA_COLUMNS):
            self.assertNotIn(col, FEATURE_COLUMNS)
            self.assertNotIn(col, CATEGORICAL_COLUMNS)


if __name__ == "__main__":
    unittest.main()
