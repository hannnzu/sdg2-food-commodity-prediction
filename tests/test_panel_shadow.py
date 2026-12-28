"""Mock tests for shadow evaluation ledger (no network)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.panel_shadow import (
    append_evaluations,
    append_predictions,
    build_summary_md,
    evaluate_predictions,
    load_evaluations,
    load_predictions,
    normalize_predictions,
    seed_from_stage10,
)


def make_pred(basis="2026-12-28", target="2026-12-29"):
    return pd.DataFrame(
        [
            {
                "basis_date": basis, "target_date": target,
                "commodity": "cabai_rawit", "province": "Jawa Timur",
                "price_t": 68400.0, "prob_change_calibrated": 0.9,
                "gate_active": True, "pred_price": 69206.0,
                "pred_change_pct": 1.18, "lower_80": 66000.0,
                "upper_80": 72000.0, "lower_90": 64000.0,
                "upper_90": 74000.0, "model": "calibrated_hard",
            },
            {
                "basis_date": basis, "target_date": target,
                "commodity": "beras", "province": "Banten",
                "price_t": 16750.0, "prob_change_calibrated": 0.24,
                "gate_active": False, "pred_price": 16750.0,
                "pred_change_pct": 0.0, "lower_80": 16750.0,
                "upper_80": 16750.0, "lower_90": 16692.0,
                "upper_90": 16807.0, "model": "calibrated_hard",
            },
        ]
    )


def make_panel():
    return pd.DataFrame(
        [
            {"date": "2026-12-29", "commodity": "cabai_rawit",
             "province": "Jawa Timur", "price": 70000.0, "is_observed": True},
            # beras target day only forward-filled -> must not be evaluated
            {"date": "2026-12-29", "commodity": "beras",
             "province": "Banten", "price": 16750.0, "is_observed": False},
        ]
    )


def test_append_predictions_idempotent(tmp_path):
    path = tmp_path / "shadow_predictions.csv"
    assert append_predictions(path, make_pred()) == 2
    assert append_predictions(path, make_pred()) == 0  # same keys again
    assert len(load_predictions(path)) == 2
    # A new basis date appends normally.
    assert append_predictions(path, make_pred("2026-12-29", "2026-12-30")) == 2
    assert len(load_predictions(path)) == 4


def test_normalize_accepts_base_date_alias():
    pred = make_pred().rename(columns={"basis_date": "base_date"})
    out = normalize_predictions(pred)
    assert out["basis_date"].iloc[0] == "2026-12-28"


def test_normalize_rejects_missing_columns():
    with pytest.raises(ValueError, match="hilang"):
        normalize_predictions(pd.DataFrame({"commodity": ["beras"]}))


def test_evaluate_only_observed_actuals():
    preds = normalize_predictions(make_pred())
    evals = evaluate_predictions(preds, make_panel(), evaluated_at_utc="2026-12-30T00:00:00Z")
    assert len(evals) == 1  # beras skipped: actual not observed
    row = evals.iloc[0]
    assert row["actual_price"] == 70000.0
    assert row["abs_error_model"] == pytest.approx(794.0)
    assert row["abs_error_naive"] == pytest.approx(1600.0)
    assert row["improvement_pct"] == pytest.approx(50.375)
    assert bool(row["hit_80"]) and bool(row["hit_90"])
    assert bool(row["gate_active"])


def test_append_evaluations_idempotent(tmp_path):
    path = tmp_path / "shadow_evaluations.csv"
    evals = evaluate_predictions(normalize_predictions(make_pred()), make_panel())
    assert append_evaluations(path, evals) == 1
    assert append_evaluations(path, evals) == 0
    assert len(load_evaluations(path)) == 1


def test_seed_from_stage10(tmp_path):
    stage10 = tmp_path / "stage10_live_predictions.csv"
    seed = make_pred().rename(columns={"basis_date": "data_basis_date"})
    seed["sumber"] = "PIHPS Bank Indonesia"
    seed.to_csv(stage10, index=False)
    ledger = tmp_path / "shadow_predictions.csv"
    assert seed_from_stage10(ledger, stage10) == 2
    assert seed_from_stage10(ledger, stage10) == 0  # idempotent
    assert seed_from_stage10(ledger, tmp_path / "missing.csv") == 0


def test_summary_md_labels_and_numbers():
    preds = normalize_predictions(make_pred())
    evals = evaluate_predictions(preds, make_panel())
    md = build_summary_md(preds, evals)
    assert "Shadow Evaluation" in md
    assert "2025-07-02" in md
    assert "cabai merah" in md  # caveat pemetaan
    assert "Hari terevaluasi: **1**" in md
    assert "Coverage interval 80%: **100.0%**" in md
    assert "| cabai_rawit |" in md


def test_summary_md_before_any_evaluation():
    preds = normalize_predictions(make_pred())
    md = build_summary_md(preds, pd.DataFrame())
    assert "Hari terevaluasi: **0**" in md
