"""Unit tests for Stage 1 panel construction and naive validation baseline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.panel_data import (
    DATE_COL,
    build_panel_and_audit,
    evaluate_naive_validation,
    load_single_commodity_source,
)


def _write_synthetic_csv(
    folder: Path,
    commodity: str,
    rows: list[dict[str, object]],
) -> Path:
    path = folder / f"final_komoditas_tradisional_{commodity}_2022_2026.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestPanelDataStage1(unittest.TestCase):
    def test_ffill_uses_past_only_and_never_crosses_series(self) -> None:
        """Forward-fill must only propagate past values within the same (commodity, province)."""
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            # 2024-11-17 is observed, 2024-11-18 is missing (must ffill from 17th), 2024-11-19 is observed
            _write_synthetic_csv(
                raw_dir,
                "beras",
                [
                    {DATE_COL: "2024-11-17", "Banten": 10000, "DKI Jakarta": 20000},
                    {DATE_COL: "2024-11-19", "Banten": 11000, "DKI Jakarta": 25000},
                ],
            )
            _write_synthetic_csv(
                raw_dir,
                "gula_pasir",
                [
                    {DATE_COL: "2024-11-17", "Banten": 15000, "DKI Jakarta": 18000},
                    {DATE_COL: "2024-11-19", "Banten": 16000, "DKI Jakarta": 19000},
                ],
            )

            panel_df, _ = build_panel_and_audit(
                raw_dir=raw_dir,
                commodities=("beras", "gula_pasir"),
                provinces=("Banten", "DKI Jakarta"),
                start_date=pd.Timestamp("2024-11-17"),
                end_date=pd.Timestamp("2024-11-19"),
                val_end=pd.Timestamp("2024-11-19"),
                validate_audit=False,
            )

            # Check 2024-11-18 is ffilled from 2024-11-17 (not 19th) and isolated per series
            mid = panel_df.loc[panel_df["date"] == pd.Timestamp("2024-11-18")].set_index(
                ["commodity", "province"]
            )
            self.assertEqual(mid.loc[("beras", "Banten"), "price"], 10000.0)
            self.assertEqual(mid.loc[("beras", "DKI Jakarta"), "price"], 20000.0)
            self.assertEqual(mid.loc[("gula_pasir", "Banten"), "price"], 15000.0)
            self.assertEqual(mid.loc[("gula_pasir", "DKI Jakarta"), "price"], 18000.0)

    def test_is_observed_flag_matches_source_vs_reindexed_dates(self) -> None:
        """is_observed must be True only on source dates and False on reindexed gap dates."""
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            _write_synthetic_csv(
                raw_dir,
                "beras",
                [
                    {DATE_COL: "2024-11-18", "Banten": 10000},
                    {DATE_COL: "2024-11-20", "Banten": 10500},
                ],
            )
            panel_df, audit_df = build_panel_and_audit(
                raw_dir=raw_dir,
                commodities=("beras",),
                provinces=("Banten",),
                start_date=pd.Timestamp("2024-11-18"),
                end_date=pd.Timestamp("2024-11-21"),
                val_end=pd.Timestamp("2024-11-21"),
                validate_audit=False,
            )
            obs_map = dict(zip(panel_df["date"].dt.strftime("%Y-%m-%d"), panel_df["is_observed"]))
            self.assertEqual(
                obs_map,
                {
                    "2024-11-18": True,
                    "2024-11-19": False,
                    "2024-11-20": True,
                    "2024-11-21": False,
                },
            )
            self.assertEqual(int(audit_df.loc[0, "observed_rows"]), 2)
            self.assertEqual(int(audit_df.loc[0, "ffilled_rows"]), 2)

    def test_naive_mae_mape_and_validation_boundaries(self) -> None:
        """Verify hand-calculated MAE/MAPE and exact validation date boundaries.

        Boundaries:
        - 2024-11-18 -> train (excluded from validation)
        - 2024-11-19 -> validation start (included)
        - 2025-07-02 -> validation end (included)
        - 2025-07-03 -> test start (strictly excluded)
        """
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            dates = pd.date_range("2024-11-18", "2025-07-04", freq="D")
            # Default every date to 100, then override specific dates
            prices = {d.strftime("%Y-%m-%d"): 100.0 for d in dates}
            # 2024-11-18 = 100 -> 2024-11-19 = 125 (err = |125 - 100| = 25, MAPE = 25/125 = 20%)
            prices["2024-11-19"] = 125.0
            # Drop 2024-11-20 so it becomes ffilled (= 125.0, artificial 0 error on calendar)
            # 2024-11-21 = 100 (err = |100 - 125| = 25, MAPE = 25/100 = 25%)
            # Make 2025-07-02 = 200 (previous 2025-07-01 = 100, err = 100, MAPE = 50%)
            prices["2025-07-02"] = 200.0
            # Test date 2025-07-03 = 99999 (if leaked, would blow up MAE/MAPE)
            prices["2025-07-03"] = 99999.0

            rows = [
                {DATE_COL: d, "Banten": p}
                for d, p in prices.items()
                if d != "2024-11-20"
            ]
            _write_synthetic_csv(raw_dir, "beras", rows)

            panel_df, _ = build_panel_and_audit(
                raw_dir=raw_dir,
                commodities=("beras",),
                provinces=("Banten",),
                start_date=pd.Timestamp("2024-11-18"),
                end_date=pd.Timestamp("2025-07-04"),
                val_end=pd.Timestamp("2025-07-02"),
                validate_audit=False,
            )
            scores = evaluate_naive_validation(panel_df, validate_val_days=True)
            row = scores.iloc[0]

            self.assertEqual(int(row["n_val_calendar"]), 226)
            self.assertEqual(int(row["n_val_observed_target"]), 225)
            self.assertEqual(int(row["n_val_ffilled_target"]), 1)

            # Total abs error across validation = 25 + 0 + 25 + 100 = 150
            # Total pct error = 20% + 0% + 25% + 50% = 95%
            self.assertAlmostEqual(float(row["mae_calendar"]), 150.0 / 226.0, places=6)
            self.assertAlmostEqual(float(row["mape_calendar_pct"]), 95.0 / 226.0, places=6)
            self.assertAlmostEqual(float(row["mae_observed"]), 150.0 / 225.0, places=6)
            self.assertAlmostEqual(float(row["mape_observed_pct"]), 95.0 / 225.0, places=6)
            # bias = mean(y_pred - y): (-25 + 25 - 100) / 225 = -100 / 225
            self.assertAlmostEqual(float(row["bias_observed"]), -100.0 / 225.0, places=6)

    def test_audit_assertions_fail_on_missing_or_invalid_data(self) -> None:
        """Verify strict errors on missing file, duplicate date, and nonpositive price."""
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_single_commodity_source(raw_dir, "beras", validate_audit=False)

            _write_synthetic_csv(
                raw_dir,
                "beras",
                [
                    {DATE_COL: "2024-11-18", "Banten": 10000},
                    {DATE_COL: "2024-11-18", "Banten": 10500},
                ],
            )
            with self.assertRaises(ValueError):
                load_single_commodity_source(
                    raw_dir, "beras", provinces=("Banten",), validate_audit=False
                )

            _write_synthetic_csv(
                raw_dir,
                "gula_pasir",
                [{DATE_COL: "2024-11-18", "Banten": 0}],
            )
            with self.assertRaises(ValueError):
                load_single_commodity_source(
                    raw_dir, "gula_pasir", provinces=("Banten",), validate_audit=False
                )


if __name__ == "__main__":
    unittest.main()
