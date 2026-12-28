"""Stage 7 experiment: refinements of the Stage 6 two-stage gating.

Validation-only. All hyperparameter/threshold selection uses pooled
chronological-CV out-of-fold (OOF) predictions inside the observed training
split; validation is evaluated exactly once after every choice is locked.
The test period is never built or touched (target_date <= 2025-07-02).

Variants (all reported, no cherry-picking):
1. soft_gating           price_t + P(change) * (regressor - price_t)
   soft_gating_gamma     price_t + P(change)**gamma * (regressor - price_t),
                         gamma in {0.5, 1, 2} selected on OOF
2. changed_only_hard     regressor trained only on changed train rows,
                         hard gate, threshold selected on OOF
   changed_only_soft     same regressor, soft gate (gamma=1)
3. weighted_hard         regressor trained on all rows with sample_weight
                         w in {2, 3, 5} on changed rows (w selected on OOF
                         by best hard-threshold mean improvement), hard gate
   weighted_soft         same selected-weight regressor, soft gate
4. calibrated_hard       isotonic calibration of classifier probabilities
                         (fit only on OOF train probs/labels), hard gate,
                         threshold selected on calibrated OOF
   calibrated_soft       calibrated probabilities, soft gate

Classifier and base regressor configurations are exactly Stage 6 / Stage 3
global_xgb; nothing is re-tuned.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBRegressor

from src.panel_data import DEFAULT_REPORTS_DIR
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH
from src.panel_models import GLOBAL_FEATURES, SEED, compute_series_metrics
from src.panel_two_stage import (
    EXPECTED_NUM_SERIES,
    EXPECTED_TRAIN_OBSERVED,
    EXPECTED_VAL_OBSERVED,
    THRESHOLD_GRID,
    _fit_classifier,
    _fit_regressor,
    _global_regressor_params,
    _predict_price,
    _predict_prob,
    apply_gate,
    assert_no_test_rows,
    change_label,
    classifier_metrics,
    load_stage6_input,
    select_threshold,
)
from src.panel_models import make_date_cv_folds

# Locked Stage 6 classifier configuration (selected in Stage 6 by OOF Brier).
CLASSIFIER_PARAMS: dict[str, object] = {"max_depth": 3, "learning_rate": 0.05}
GAMMA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0)
WEIGHT_GRID: tuple[float, ...] = (2.0, 3.0, 5.0)

VARIANTS: tuple[str, ...] = (
    "soft_gating",
    "soft_gating_gamma",
    "changed_only_hard",
    "changed_only_soft",
    "weighted_hard",
    "weighted_soft",
    "calibrated_hard",
    "calibrated_soft",
)

DEFAULT_VAL_PREDICTIONS_PATH = (
    DEFAULT_FEATURES_OUTPUT_PATH.parent / "val_predictions_stage7.csv"
)


@dataclass(frozen=True)
class Stage7Result:
    val_df: pd.DataFrame
    summary_df: pd.DataFrame
    oof_selection_df: pd.DataFrame
    classifier_metrics_df: pd.DataFrame
    error_analysis_df: pd.DataFrame
    comparators_df: pd.DataFrame
    config_dict: dict[str, object]
    success: dict[str, bool]
    runtime_sec: float


def apply_soft_gate(
    prob_change: np.ndarray,
    regressor_pred: np.ndarray,
    price_t: np.ndarray,
    gamma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend naive and regressor: price_t + p**gamma * (regressor - price_t).

    Returns (blended price prediction, gate weight p**gamma).
    """
    if gamma <= 0:
        raise ValueError("gamma harus positif.")
    prob = np.clip(np.asarray(prob_change, dtype=np.float64), 0.0, 1.0)
    reg = np.asarray(regressor_pred, dtype=np.float64)
    naive = np.asarray(price_t, dtype=np.float64)
    weight = prob**float(gamma)
    return naive + weight * (reg - naive), weight


def fit_isotonic_calibrator(
    oof_prob: np.ndarray, oof_label: np.ndarray
) -> IsotonicRegression:
    """Fit isotonic calibration on OOF train probabilities/labels only."""
    prob = np.asarray(oof_prob, dtype=np.float64)
    label = np.asarray(oof_label, dtype=np.float64)
    if len(prob) != len(label) or len(prob) == 0:
        raise ValueError("Probabilitas dan label OOF tidak selaras.")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(prob, label)
    return iso


def calibrate(iso: IsotonicRegression, prob: np.ndarray) -> np.ndarray:
    return np.clip(iso.predict(np.asarray(prob, dtype=np.float64)), 0.0, 1.0)


def _improvement_stats(frame: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Per-series MAE improvement vs naive, summarised across 60 series."""
    tmp = frame[["commodity", "province", "y_price", "price_t"]].copy()
    tmp["abs_err_model"] = np.abs(tmp["y_price"].to_numpy() - pred)
    tmp["abs_err_naive"] = np.abs(tmp["y_price"].to_numpy() - tmp["price_t"].to_numpy())
    grp = tmp.groupby(["commodity", "province"], sort=False)[
        ["abs_err_model", "abs_err_naive"]
    ].mean()
    imp = (grp["abs_err_naive"] - grp["abs_err_model"]) / grp["abs_err_naive"] * 100.0
    return {
        "mean_improvement_pct": float(imp.mean()),
        "median_improvement_pct": float(imp.median()),
        "n_series_beats_naive": int((imp > 0).sum()),
    }


def _threshold_curve_general(
    oof: pd.DataFrame, prob_col: str, pred_col: str
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for thr in THRESHOLD_GRID:
        pred, active = apply_gate(
            oof[prob_col].to_numpy(),
            oof[pred_col].to_numpy(),
            oof["price_t"].to_numpy(),
            thr,
        )
        rows.append(
            {
                "threshold": thr,
                **_improvement_stats(oof, pred),
                "gate_activation_rate": float(active.mean()),
            }
        )
    return pd.DataFrame(rows)


def _fit_regressor_weighted(
    train_df: pd.DataFrame, params: dict[str, object], changed_weight: float
) -> XGBRegressor:
    mdl = XGBRegressor(**params)
    weights = np.where(
        change_label(train_df["y_diff"].to_numpy()) == 1, float(changed_weight), 1.0
    )
    mdl.fit(
        train_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64),
        train_df["y_pct"].to_numpy(dtype=np.float64),
        sample_weight=weights,
    )
    return mdl


def run_stage7(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    output_val_pred_path: Path = DEFAULT_VAL_PREDICTIONS_PATH,
    n_splits_cv: int = 3,
) -> Stage7Result:
    t_start = time.perf_counter()
    reports_dir = Path(reports_dir)
    df = load_stage6_input(features_path=features_path)
    assert_no_test_rows(df)

    train_obs = (
        df.loc[(df["split"] == "train") & (df["is_observed_target"])]
        .copy()
        .reset_index(drop=True)
    )
    val_obs = (
        df.loc[(df["split"] == "validation") & (df["is_observed_target"])]
        .copy()
        .reset_index(drop=True)
    )
    if len(train_obs) != EXPECTED_TRAIN_OBSERVED:
        raise AssertionError(
            f"Train observed harus {EXPECTED_TRAIN_OBSERVED}, ditemukan {len(train_obs)}."
        )
    if len(val_obs) != EXPECTED_VAL_OBSERVED:
        raise AssertionError(
            f"Validation observed harus {EXPECTED_VAL_OBSERVED}, ditemukan {len(val_obs)}."
        )

    train_naive_mae_map = (
        train_obs.groupby(["commodity", "province"], sort=False)["y_diff"]
        .apply(lambda s: float(s.abs().mean()))
        .to_dict()
    )
    regressor_params = _global_regressor_params(reports_dir)
    cv_folds = make_date_cv_folds(train_obs, n_splits=n_splits_cv)

    # --- Chronological CV inside train: OOF probs + every regressor flavour
    oof_parts: list[pd.DataFrame] = []
    for fold_id, (tr_dates, va_dates) in enumerate(cv_folds, start=1):
        tr_f = train_obs.loc[train_obs["target_date"].isin(tr_dates)].reset_index(drop=True)
        va_f = train_obs.loc[train_obs["target_date"].isin(va_dates)].reset_index(drop=True)
        part = va_f[
            ["commodity", "province", "target_date", "y_price", "price_t", "y_diff"]
        ].copy()
        part["fold"] = fold_id
        clf, _ = _fit_classifier(tr_f, CLASSIFIER_PARAMS)
        part["prob_change"] = _predict_prob(clf, va_f)
        part["pred_base"] = _predict_price(_fit_regressor(tr_f, regressor_params), va_f)
        changed_tr = tr_f.loc[change_label(tr_f["y_diff"].to_numpy()) == 1].reset_index(
            drop=True
        )
        part["pred_changed_only"] = _predict_price(
            _fit_regressor(changed_tr, regressor_params), va_f
        )
        for w in WEIGHT_GRID:
            part[f"pred_weighted_{w:g}"] = _predict_price(
                _fit_regressor_weighted(tr_f, regressor_params, w), va_f
            )
        oof_parts.append(part)
        print(f"[CV] fold {fold_id}: train={len(tr_f)} oof={len(va_f)}")
    oof = pd.concat(oof_parts, ignore_index=True)
    assert_no_test_rows(oof)
    oof_labels = change_label(oof["y_diff"].to_numpy())

    selection_rows: list[dict[str, object]] = []

    def record(variant: str, choice: str, value: object, stats: dict) -> None:
        selection_rows.append(
            {"variant": variant, "choice": choice, "value": value, **stats}
        )

    # 1. Soft gating gamma selection on OOF.
    gamma_stats: dict[float, dict] = {}
    for gamma in GAMMA_GRID:
        pred, _ = apply_soft_gate(
            oof["prob_change"].to_numpy(),
            oof["pred_base"].to_numpy(),
            oof["price_t"].to_numpy(),
            gamma,
        )
        gamma_stats[gamma] = _improvement_stats(oof, pred)
        record("soft_gating_gamma", "gamma_candidate", gamma, gamma_stats[gamma])
    gamma_selected = max(GAMMA_GRID, key=lambda g: gamma_stats[g]["mean_improvement_pct"])
    record("soft_gating_gamma", "gamma_selected", gamma_selected, gamma_stats[gamma_selected])
    record("soft_gating", "gamma_fixed", 1.0, gamma_stats[1.0])
    print(f"[CV] gamma selected={gamma_selected}")

    # 2. Changed-only regressor: hard threshold on OOF.
    curve_changed = _threshold_curve_general(oof, "prob_change", "pred_changed_only")
    thr_changed = select_threshold(curve_changed)
    record(
        "changed_only_hard",
        "threshold_selected",
        thr_changed,
        curve_changed.loc[curve_changed["threshold"] == thr_changed]
        .iloc[0][["mean_improvement_pct", "median_improvement_pct", "n_series_beats_naive"]]
        .to_dict(),
    )
    pred, _ = apply_soft_gate(
        oof["prob_change"].to_numpy(),
        oof["pred_changed_only"].to_numpy(),
        oof["price_t"].to_numpy(),
        1.0,
    )
    record("changed_only_soft", "gamma_fixed", 1.0, _improvement_stats(oof, pred))
    print(f"[CV] changed_only threshold={thr_changed}")

    # 3. Weighted regressor: weight by best hard-threshold OOF mean improvement.
    weight_curves: dict[float, pd.DataFrame] = {}
    weight_best: dict[float, dict] = {}
    for w in WEIGHT_GRID:
        curve = _threshold_curve_general(oof, "prob_change", f"pred_weighted_{w:g}")
        weight_curves[w] = curve
        thr_w = select_threshold(curve)
        best_row = curve.loc[curve["threshold"] == thr_w].iloc[0]
        weight_best[w] = {
            "threshold": thr_w,
            "mean_improvement_pct": float(best_row["mean_improvement_pct"]),
            "median_improvement_pct": float(best_row["median_improvement_pct"]),
            "n_series_beats_naive": int(best_row["n_series_beats_naive"]),
        }
        record("weighted_hard", "weight_candidate", w, weight_best[w])
    weight_selected = max(
        WEIGHT_GRID, key=lambda w: weight_best[w]["mean_improvement_pct"]
    )
    thr_weighted = float(weight_best[weight_selected]["threshold"])
    record("weighted_hard", "weight_selected", weight_selected, weight_best[weight_selected])
    record("weighted_hard", "threshold_selected", thr_weighted, weight_best[weight_selected])
    pred, _ = apply_soft_gate(
        oof["prob_change"].to_numpy(),
        oof[f"pred_weighted_{weight_selected:g}"].to_numpy(),
        oof["price_t"].to_numpy(),
        1.0,
    )
    record("weighted_soft", "gamma_fixed", 1.0, _improvement_stats(oof, pred))
    print(f"[CV] weight selected={weight_selected} threshold={thr_weighted}")

    # 4. Isotonic calibration fit only on OOF; threshold on calibrated OOF.
    iso = fit_isotonic_calibrator(oof["prob_change"].to_numpy(), oof_labels)
    oof["prob_calibrated"] = calibrate(iso, oof["prob_change"].to_numpy())
    curve_cal = _threshold_curve_general(oof, "prob_calibrated", "pred_base")
    thr_calibrated = select_threshold(curve_cal)
    record(
        "calibrated_hard",
        "threshold_selected",
        thr_calibrated,
        curve_cal.loc[curve_cal["threshold"] == thr_calibrated]
        .iloc[0][["mean_improvement_pct", "median_improvement_pct", "n_series_beats_naive"]]
        .to_dict(),
    )
    pred, _ = apply_soft_gate(
        oof["prob_calibrated"].to_numpy(),
        oof["pred_base"].to_numpy(),
        oof["price_t"].to_numpy(),
        1.0,
    )
    record("calibrated_soft", "gamma_fixed", 1.0, _improvement_stats(oof, pred))
    print(f"[CV] calibrated threshold={thr_calibrated}")

    oof_selection_df = pd.DataFrame(selection_rows)

    # --- Final fits on full train observed; validation evaluated exactly once
    clf_final, scale_pos_weight_final = _fit_classifier(train_obs, CLASSIFIER_PARAMS)
    val_prob = _predict_prob(clf_final, val_obs)
    val_prob_cal = calibrate(iso, val_prob)
    val_base = _predict_price(_fit_regressor(train_obs, regressor_params), val_obs)
    changed_train = train_obs.loc[
        change_label(train_obs["y_diff"].to_numpy()) == 1
    ].reset_index(drop=True)
    val_changed = _predict_price(_fit_regressor(changed_train, regressor_params), val_obs)
    val_weighted = _predict_price(
        _fit_regressor_weighted(train_obs, regressor_params, weight_selected), val_obs
    )
    price_t = val_obs["price_t"].to_numpy()
    for arr in (val_prob, val_prob_cal, val_base, val_changed, val_weighted):
        if np.isnan(arr).any():
            raise AssertionError("Prediksi validation mengandung NaN.")

    preds: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    p, wgt = apply_soft_gate(val_prob, val_base, price_t, 1.0)
    preds["soft_gating"] = (p, wgt, "soft")
    p, wgt = apply_soft_gate(val_prob, val_base, price_t, gamma_selected)
    preds["soft_gating_gamma"] = (p, wgt, "soft")
    p, act = apply_gate(val_prob, val_changed, price_t, thr_changed)
    preds["changed_only_hard"] = (p, act.astype(np.float64), "hard")
    p, wgt = apply_soft_gate(val_prob, val_changed, price_t, 1.0)
    preds["changed_only_soft"] = (p, wgt, "soft")
    p, act = apply_gate(val_prob, val_weighted, price_t, thr_weighted)
    preds["weighted_hard"] = (p, act.astype(np.float64), "hard")
    p, wgt = apply_soft_gate(val_prob, val_weighted, price_t, 1.0)
    preds["weighted_soft"] = (p, wgt, "soft")
    p, act = apply_gate(val_prob_cal, val_base, price_t, thr_calibrated)
    preds["calibrated_hard"] = (p, act.astype(np.float64), "hard")
    p, wgt = apply_soft_gate(val_prob_cal, val_base, price_t, 1.0)
    preds["calibrated_soft"] = (p, wgt, "soft")

    val_rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        pred, gate_weight, _kind = preds[variant]
        frame = val_obs[["commodity", "province"]].copy()
        frame["pred"] = pred
        frame["gate_weight"] = gate_weight
        for (comm, prov), grp in frame.groupby(["commodity", "province"], sort=False):
            sub = val_obs.loc[grp.index]
            m = compute_series_metrics(
                y_true=sub["y_price"].to_numpy(),
                y_pred=grp["pred"].to_numpy(),
                price_t=sub["price_t"].to_numpy(),
                train_naive_mae=train_naive_mae_map[(comm, prov)],
            )
            val_rows.append(
                {
                    "commodity": comm,
                    "province": prov,
                    "variant": variant,
                    "n_val_observed": int(len(grp)),
                    "mae": m["mae"],
                    "mape_pct": m["mape_pct"],
                    "mase": m["mase"],
                    "naive_mae": m["naive_mae"],
                    "improvement_pct": m["improvement_pct"],
                    "beats_naive": m["beats_naive"],
                    "mean_gate_weight": float(grp["gate_weight"].mean()),
                }
            )
    val_df = pd.DataFrame(val_rows)
    if len(val_df) != EXPECTED_NUM_SERIES * len(VARIANTS):
        raise AssertionError(
            f"stage7_val harus {EXPECTED_NUM_SERIES * len(VARIANTS)} baris, "
            f"ditemukan {len(val_df)}."
        )

    summary_rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        sub = val_df.loc[val_df["variant"] == variant]
        _, gate_weight, kind = preds[variant]
        summary_rows.append(
            {
                "level": "overall",
                "variant": variant,
                "commodity": "ALL",
                "gate_kind": kind,
                "n_series": int(len(sub)),
                "median_improvement_pct": float(sub["improvement_pct"].median()),
                "mean_improvement_pct": float(sub["improvement_pct"].mean()),
                "n_beats_naive": int(sub["beats_naive"].sum()),
                "median_mae": float(sub["mae"].median()),
                "median_mape_pct": float(sub["mape_pct"].median()),
                "median_mase": float(sub["mase"].median()),
                "mean_gate_weight": float(gate_weight.mean()),
            }
        )
        for comm, grp in sub.groupby("commodity", sort=False):
            comm_weight = gate_weight[val_obs["commodity"].to_numpy() == comm]
            summary_rows.append(
                {
                    "level": "commodity",
                    "variant": variant,
                    "commodity": comm,
                    "gate_kind": kind,
                    "n_series": int(len(grp)),
                    "median_improvement_pct": float(grp["improvement_pct"].median()),
                    "mean_improvement_pct": float(grp["improvement_pct"].mean()),
                    "n_beats_naive": int(grp["beats_naive"].sum()),
                    "median_mae": float(grp["mae"].median()),
                    "median_mape_pct": float(grp["mape_pct"].median()),
                    "median_mase": float(grp["mase"].median()),
                    "mean_gate_weight": float(comm_weight.mean()),
                }
            )
    summary_df = pd.DataFrame(summary_rows)

    # --- Classifier metrics: raw vs calibrated, OOF and validation
    metric_rows: list[dict[str, object]] = []
    val_labels = change_label(val_obs["y_diff"].to_numpy())
    for split_name, labels, raw, cal in (
        ("cv_oof", oof_labels, oof["prob_change"].to_numpy(), oof["prob_calibrated"].to_numpy()),
        ("validation", val_labels, val_prob, val_prob_cal),
    ):
        metric_rows.append(
            {"split": split_name, "probability": "raw", **classifier_metrics(labels, raw)}
        )
        metric_rows.append(
            {
                "split": split_name,
                "probability": "isotonic_calibrated",
                **classifier_metrics(labels, cal),
            }
        )
    classifier_metrics_df = pd.DataFrame(metric_rows)

    # --- Error analysis changed vs unchanged days (validation observed)
    err_frame = pd.DataFrame(
        {
            "changed": val_labels.astype(bool),
            "y_price": val_obs["y_price"].to_numpy(),
            "naive": price_t,
            **{v: preds[v][0] for v in VARIANTS},
        }
    )
    err_rows: list[dict[str, object]] = []
    for changed, grp in err_frame.groupby("changed"):
        for name in ("naive", *VARIANTS):
            err_rows.append(
                {
                    "day_type": "price_changed" if changed else "price_unchanged",
                    "strategy": name,
                    "n": int(len(grp)),
                    "mae": float(np.abs(grp["y_price"] - grp[name]).mean()),
                }
            )
    error_analysis_df = pd.DataFrame(err_rows)

    # --- Comparators from committed Stage 6 artifacts (exact values)
    s6 = pd.read_csv(reports_dir / "two_stage_val_summary.csv")
    s6_row = s6.loc[
        (s6["level"] == "overall") & (s6["variant"] == "two_stage_global")
    ].iloc[0]
    from src.panel_two_stage import _comparators as _stage6_comparators

    stage6_comp = _stage6_comparators(reports_dir, train_naive_mae_map)
    hybrid_row = stage6_comp.loc[stage6_comp["strategy"] == "selective_hybrid"].iloc[0]
    comparators_df = pd.DataFrame(
        [
            {
                "strategy": "selective_hybrid",
                "median_improvement_pct": float(hybrid_row["median_improvement_pct"]),
                "mean_improvement_pct": float(hybrid_row["mean_improvement_pct"]),
                "n_beats_naive": int(hybrid_row["n_beats_naive"]),
                "median_mae": float(hybrid_row["median_mae"]),
                "median_mape_pct": float(hybrid_row["median_mape_pct"]),
                "median_mase": float(hybrid_row["median_mase"]),
                "mean_gate_weight": np.nan,
            },
            {
                "strategy": "two_stage_global",
                "median_improvement_pct": float(s6_row["median_improvement_pct"]),
                "mean_improvement_pct": float(s6_row["mean_improvement_pct"]),
                "n_beats_naive": int(s6_row["n_beats_naive"]),
                "median_mae": float(s6_row["median_mae"]),
                "median_mape_pct": float(s6_row["median_mape_pct"]),
                "median_mase": float(s6_row["median_mase"]),
                "mean_gate_weight": float(s6_row["gate_activation_rate"]),
            },
        ]
    )

    # --- Pre-registered success criteria vs Stage 6 two_stage_global
    success: dict[str, bool] = {}
    for variant in VARIANTS:
        row = summary_df.loc[
            (summary_df["level"] == "overall") & (summary_df["variant"] == variant)
        ].iloc[0]
        success[variant] = bool(
            row["mean_improvement_pct"] > float(s6_row["mean_improvement_pct"])
            and row["n_beats_naive"] >= int(s6_row["n_beats_naive"])
            and row["median_improvement_pct"] >= 0.0
        )

    runtime_sec = float(time.perf_counter() - t_start)
    config_dict: dict[str, object] = {
        "stage": 7,
        "experiment": "two_stage_refinements_soft_changed_weighted_calibrated",
        "seed": SEED,
        "n_splits_cv": n_splits_cv,
        "n_train_observed": int(len(train_obs)),
        "n_train_changed_observed": int(len(changed_train)),
        "n_val_observed": int(len(val_obs)),
        "max_target_date_processed": str(df["target_date"].max().date()),
        "test_touched": False,
        "features": list(GLOBAL_FEATURES),
        "regressor": {
            "source": "reports/model_configs_stage3.json strategies.global_xgb",
            "params": dict(regressor_params),
        },
        "classifier": {
            "source": "Stage 6 selected configuration (locked, not re-tuned)",
            "selected_params": CLASSIFIER_PARAMS,
            "scale_pos_weight_final": scale_pos_weight_final,
        },
        "selection_protocol": (
            "All choices (gamma, thresholds, changed-row weight) selected by "
            "mean per-series MAE improvement vs naive on pooled chronological-CV "
            "out-of-fold predictions inside train; threshold ties resolved to "
            "the higher threshold; isotonic calibration fit only on OOF train "
            "probabilities/labels. Validation evaluated once after locking."
        ),
        "choices": {
            "gamma_grid": list(GAMMA_GRID),
            "gamma_selected": gamma_selected,
            "changed_only_threshold_selected": thr_changed,
            "weight_grid": list(WEIGHT_GRID),
            "weight_selected": weight_selected,
            "weighted_threshold_selected": thr_weighted,
            "calibrated_threshold_selected": thr_calibrated,
        },
        "success_criteria": {
            "mean_improvement_gt_two_stage_global_pct": float(
                s6_row["mean_improvement_pct"]
            ),
            "n_beats_naive_gte": int(s6_row["n_beats_naive"]),
            "median_improvement_gte_pct": 0.0,
        },
        "success_by_variant": success,
        "runtime_sec": round(runtime_sec, 2),
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(reports_dir / "stage7_val.csv", index=False)
    summary_df.to_csv(reports_dir / "stage7_val_summary.csv", index=False)
    oof_selection_df.to_csv(reports_dir / "stage7_oof_selection.csv", index=False)
    classifier_metrics_df.to_csv(
        reports_dir / "stage7_classifier_metrics.csv", index=False
    )
    error_analysis_df.to_csv(reports_dir / "stage7_error_analysis.csv", index=False)
    with open(reports_dir / "stage7_config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, ensure_ascii=False, indent=2)

    output_val_pred_path = Path(output_val_pred_path)
    output_val_pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_out = val_obs[
        ["commodity", "province", "target_date", "y_price", "price_t", "y_diff"]
    ].copy()
    pred_out["target_date"] = pred_out["target_date"].dt.strftime("%Y-%m-%d")
    pred_out["prob_change"] = val_prob
    pred_out["prob_calibrated"] = val_prob_cal
    pred_out["pred_regressor_base"] = val_base
    pred_out["pred_regressor_changed_only"] = val_changed
    pred_out["pred_regressor_weighted"] = val_weighted
    pred_out["pred_naive"] = price_t
    for variant in VARIANTS:
        pred_out[f"pred_{variant}"] = preds[variant][0]
        pred_out[f"gate_weight_{variant}"] = preds[variant][1]
    pred_out.to_csv(output_val_pred_path, index=False)

    return Stage7Result(
        val_df=val_df,
        summary_df=summary_df,
        oof_selection_df=oof_selection_df,
        classifier_metrics_df=classifier_metrics_df,
        error_analysis_df=error_analysis_df,
        comparators_df=comparators_df,
        config_dict=config_dict,
        success=success,
        runtime_sec=runtime_sec,
    )
