"""Unit tests for Stage 4 selective hybrid rule, test split boundaries, and full feature parity."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.panel_data import COMMODITY_SLUGS, VAL_END
from src.panel_features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    build_full_panel_features,
    build_stage2_features,
)
from src.panel_test import HYBRID_COMMODITIES, apply_selective_hybrid


def _make_synthetic_panel(start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    parts = []
    for c_idx, comm in enumerate(("beras", "cabai_rawit")):
        for p_idx, prov in enumerate(("Banten", "DKI Jakarta")):
            parts.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "commodity": comm,
                        "province": prov,
                        "price": [10000.0 + (c_idx * 5000) + (p_idx * 300) + i * 15 for i in range(n)],
                        "is_observed": [True] * n,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


class TestPanelTestStage4(unittest.TestCase):
    def test_selective_hybrid_rule_exact(self) -> None:
        """Registered 4 commodities must use global_xgb; other 6 must equal price_t identically."""
        comms = list(COMMODITY_SLUGS)
        price_t = np.array([10000.0 + i * 1000 for i in range(len(comms))])
        pred_global = price_t + 250.0

        out = apply_selective_hybrid(comms, price_t, pred_global)
        for i, comm in enumerate(comms):
            if comm in HYBRID_COMMODITIES:
                self.assertEqual(out[i], pred_global[i])
            else:
                self.assertEqual(out[i], price_t[i])

    def test_test_split_boundary_and_parity_with_stage2(self) -> None:
        """Train+val rows in full feature panel must match Stage 2 identically and never overlap test."""
        panel = _make_synthetic_panel("2022-01-01", "2025-07-10")
        s2_df = build_stage2_features(
            panel, max_target_date=VAL_END, validate_counts=False
        ).features_df
        full_df = build_full_panel_features(
            panel, max_target_date=pd.Timestamp("2025-07-10"), validate_counts=False
        )

        # Split boundaries
        tv_full = full_df.loc[full_df["target_date"] <= VAL_END].reset_index(drop=True)
        te_full = full_df.loc[full_df["target_date"] > VAL_END].reset_index(drop=True)
        self.assertTrue((tv_full["split"].isin(["train", "validation"])).all())
        self.assertTrue((te_full["split"] == "test").all())
        self.assertEqual(te_full["target_date"].min(), pd.Timestamp("2025-07-03"))

        # Exact parity for train + validation columns
        cols = list(METADATA_COLUMNS) + list(CATEGORICAL_COLUMNS) + list(FEATURE_COLUMNS)
        pd.testing.assert_frame_equal(tv_full[cols], s2_df[cols])


if __name__ == "__main__":
    unittest.main()
