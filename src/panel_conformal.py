"""Stage 8: split conformal prediction intervals for the two-stage models.

Validation-only. Conformal calibration uses ONLY out-of-fold (OOF) residuals
from chronological 3-fold CV inside the observed training split; validation
is never used for calibration, only for one coverage evaluation. The test
period is never built or touched (target_date <= 2025-07-02).

Point models are the two Stage 7 leaders, with locked choices:
- calibrated_hard: isotonic-calibrated P(change), hard gate at 0.65,
  base global_xgb regressor.
- weighted_hard: raw P(change), hard gate at 0.85, regressor trained with
  sample_weight=2 on changed rows.

Nonconformity score is the absolute residual normalised by price_t,
r = |y_price - pred| / price_t, so one quantile is comparable across
commodities with very different price levels. The conformal quantile uses
the finite-sample correction ceil((n+1)(1-alpha))/n. Interval:
pred +/- q * price_t, lower bound clipped at 0, always containing pred.

Variants: (a) global single quantile, (b) per-commodity quantile,
(c) gate-conditional quantile (gate active vs naive fallback), at nominal
levels 80% and 90%. Coverage/width are reported as-is, including any
under/over-coverage.

Theory reference: Safitri, Afendi & Susetyo (2025), prediction intervals
for gradient boosting (residual bootstrap / quantile regression); this
stage uses split conformal instead, which gives finite-sample marginal
coverage under exchangeability of calibration and evaluation residuals.
"""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.panel_data import DEFAULT_REPORTS_DIR
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH
from src.panel_models import SEED, make_date_cv_folds
from src.panel_stage7 import (
    CLASSIFIER_PARAMS,
    _fit_regressor_weighted,
    calibrate,
    fit_isotonic_calibrator,
)
from src.panel_two_stage import (
    EXPECTED_TRAIN_OBSERVED,
    EXPECTED_VAL_OBSERVED,
    _fit_classifier,
    _fit_regressor,
    _global_regressor_params,
    _predict_price,
    _predict_prob,
    apply_gate,
    assert_no_test_rows,
    change_label,
    load_stage6_input,
)

# Locked Stage 7 choices (selected on OOF train; not re-selected here).
CALIBRATED_THRESHOLD = 0.65
WEIGHTED_THRESHOLD = 0.85
WEIGHTED_CHANGED_WEIGHT = 2.0
MODELS: tuple[str, ...] = ("calibrated_hard", "weighted_hard")
CONFORMAL_VARIANTS: tuple[str, ...] = ("global", "per_commodity", "gate_conditional")
LEVELS: tuple[float, ...] = (0.80, 0.90)

DEFAULT_VAL_INTERVALS_PATH = (
    DEFAULT_FEATURES_OUTPUT_PATH.parent / "val_intervals_stage8.csv"
)


@dataclass(frozen=True)
class Stage8Result:
    summary_df: pd.DataFrame
    by_commodity_df: pd.DataFrame
    quantiles_df: pd.DataFrame
    config_dict: dict[str, object]
    runtime_sec: float


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample split-conformal quantile of nonconformity scores."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    if len(s) == 0:
        raise ValueError("Skor kalibrasi kosong.")
    if not 0.0 < level < 1.0:
        raise ValueError("Level harus di antara 0 dan 1.")
    if np.isnan(s).any() or (s < 0).any():
        raise ValueError("Skor kalibrasi harus non-negatif dan tanpa NaN.")
    rank = math.ceil((len(s) + 1) * level)
    idx = min(max(rank, 1), len(s)) - 1
    return float(s[idx])


def make_interval(
    pred: np.ndarray, price_t: np.ndarray, q: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """pred +/- q*price_t, lower clipped at 0, always containing pred."""
    p = np.asarray(pred, dtype=np.float64)
    half = np.asarray(q, dtype=np.float64) * np.asarray(price_t, dtype=np.float64)
    lower = np.minimum(np.maximum(p - half, 0.0), p)
    upper = np.maximum(p + half, p)
    return lower, upper


def interval_metrics(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, price_t: np.ndarray
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    return {
        "n": int(len(y)),
        "coverage": float(((y >= lo) & (y <= hi)).mean()),
        "median_width_rp": float(np.median(width)),
        "mean_width_rp": float(width.mean()),
        "median_width_pct_price": float(
            np.median(width / np.asarray(price_t, dtype=np.float64) * 100.0)
        ),
    }


def _q_for_rows(
    variant: str,
    level: float,
    model: str,
    frame: pd.DataFrame,
    gate_active: np.ndarray,
    quantile_map: dict[tuple[str, str, float, str], float],
) -> np.ndarray:
    if variant == "global":
        return np.full(len(frame), quantile_map[(model, variant, level, "ALL")])
    if variant == "per_commodity":
        return frame["commodity"].map(
            lambda c: quantile_map[(model, variant, level, c)]
        ).to_numpy(dtype=np.float64)
    if variant == "gate_conditional":
        q_active = quantile_map[(model, variant, level, "gate_active")]
        q_naive = quantile_map[(model, variant, level, "gate_naive")]
        return np.where(gate_active, q_active, q_naive)
    raise ValueError(f"Varian tidak dikenal: {variant}")


def run_stage8(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    output_val_intervals_path: Path = DEFAULT_VAL_INTERVALS_PATH,
    n_splits_cv: int = 3,
) -> Stage8Result:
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

    regressor_params = _global_regressor_params(reports_dir)
    cv_folds = make_date_cv_folds(train_obs, n_splits=n_splits_cv)

    # --- OOF predictions inside train: the ONLY conformal calibration source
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
        part["pred_weighted"] = _predict_price(
            _fit_regressor_weighted(tr_f, regressor_params, WEIGHTED_CHANGED_WEIGHT), va_f
        )
        oof_parts.append(part)
        print(f"[CV] fold {fold_id}: train={len(tr_f)} oof={len(va_f)}")
    oof = pd.concat(oof_parts, ignore_index=True)
    assert_no_test_rows(oof)

    # Isotonic calibrator fit on OOF train only (same as Stage 7). Caveat:
    # applying it back to the same OOF probabilities makes the calibrated
    # gate assignment on calibration rows slightly in-sample; classifier and
    # regressor predictions themselves remain honest OOF.
    iso = fit_isotonic_calibrator(
        oof["prob_change"].to_numpy(), change_label(oof["y_diff"].to_numpy())
    )
    oof["prob_calibrated"] = calibrate(iso, oof["prob_change"].to_numpy())

    def point_pred(frame: pd.DataFrame, model: str) -> tuple[np.ndarray, np.ndarray]:
        if model == "calibrated_hard":
            return apply_gate(
                frame["prob_calibrated"].to_numpy(),
                frame["pred_base"].to_numpy(),
                frame["price_t"].to_numpy(),
                CALIBRATED_THRESHOLD,
            )
        return apply_gate(
            frame["prob_change"].to_numpy(),
            frame["pred_weighted"].to_numpy(),
            frame["price_t"].to_numpy(),
            WEIGHTED_THRESHOLD,
        )

    # --- Conformal quantiles from OOF normalised residuals only
    quantile_map: dict[tuple[str, str, float, str], float] = {}
    quantile_rows: list[dict[str, object]] = []
    oof_gate: dict[str, np.ndarray] = {}
    for model in MODELS:
        pred_oof, active_oof = point_pred(oof, model)
        oof_gate[model] = active_oof
        scores = np.abs(oof["y_price"].to_numpy() - pred_oof) / oof["price_t"].to_numpy()
        groups: dict[tuple[str, str], np.ndarray] = {
            ("global", "ALL"): scores,
            ("gate_conditional", "gate_active"): scores[active_oof],
            ("gate_conditional", "gate_naive"): scores[~active_oof],
        }
        for comm in sorted(oof["commodity"].unique()):
            groups[("per_commodity", comm)] = scores[
                oof["commodity"].to_numpy() == comm
            ]
        for (variant, group), grp_scores in groups.items():
            for level in LEVELS:
                q = conformal_quantile(grp_scores, level)
                quantile_map[(model, variant, level, group)] = q
                quantile_rows.append(
                    {
                        "model": model,
                        "conformal_variant": variant,
                        "level": level,
                        "group": group,
                        "n_calibration": int(len(grp_scores)),
                        "q_normalised": q,
                        "q_pct_price": q * 100.0,
                    }
                )
    quantiles_df = pd.DataFrame(quantile_rows)

    # --- Final point models on full train observed; validation evaluated once
    clf_final, scale_pos_weight_final = _fit_classifier(train_obs, CLASSIFIER_PARAMS)
    val = val_obs[["commodity", "province", "target_date", "y_price", "price_t", "y_diff"]].copy()
    val["prob_change"] = _predict_prob(clf_final, val_obs)
    val["prob_calibrated"] = calibrate(iso, val["prob_change"].to_numpy())
    val["pred_base"] = _predict_price(_fit_regressor(train_obs, regressor_params), val_obs)
    val["pred_weighted"] = _predict_price(
        _fit_regressor_weighted(train_obs, regressor_params, WEIGHTED_CHANGED_WEIGHT),
        val_obs,
    )
    assert_no_test_rows(val)

    summary_rows: list[dict[str, object]] = []
    commodity_rows: list[dict[str, object]] = []
    interval_out = val.copy()
    interval_out["target_date"] = interval_out["target_date"].dt.strftime("%Y-%m-%d")
    for model in MODELS:
        pred, active = point_pred(val, model)
        if np.isnan(pred).any():
            raise AssertionError("Prediksi titik validation mengandung NaN.")
        interval_out[f"pred_{model}"] = pred
        interval_out[f"gate_active_{model}"] = active
        for variant in CONFORMAL_VARIANTS:
            for level in LEVELS:
                q = _q_for_rows(variant, level, model, val, active, quantile_map)
                lower, upper = make_interval(pred, val["price_t"].to_numpy(), q)
                if (lower > pred).any() or (upper < pred).any() or (lower < 0).any():
                    raise AssertionError("Interval tidak valid.")
                tag = f"{model}_{variant}_{int(level * 100)}"
                interval_out[f"lower_{tag}"] = lower
                interval_out[f"upper_{tag}"] = upper
                m = interval_metrics(
                    val["y_price"].to_numpy(), lower, upper, val["price_t"].to_numpy()
                )
                summary_rows.append(
                    {
                        "model": model,
                        "conformal_variant": variant,
                        "level": level,
                        **m,
                        "coverage_gap_pp": (m["coverage"] - level) * 100.0,
                        "gate_activation_rate": float(active.mean()),
                    }
                )
                tmp = pd.DataFrame(
                    {
                        "commodity": val["commodity"].to_numpy(),
                        "y": val["y_price"].to_numpy(),
                        "lo": lower,
                        "hi": upper,
                        "price_t": val["price_t"].to_numpy(),
                        "active": active,
                    }
                )
                for comm, grp in tmp.groupby("commodity", sort=False):
                    cm = interval_metrics(
                        grp["y"].to_numpy(),
                        grp["lo"].to_numpy(),
                        grp["hi"].to_numpy(),
                        grp["price_t"].to_numpy(),
                    )
                    commodity_rows.append(
                        {
                            "model": model,
                            "conformal_variant": variant,
                            "level": level,
                            "commodity": comm,
                            **cm,
                            "coverage_gap_pp": (cm["coverage"] - level) * 100.0,
                            "gate_activation_rate": float(grp["active"].mean()),
                        }
                    )
                # Gate-conditional breakdown for every variant (diagnostic).
                for name, mask in (("gate_active", active), ("gate_naive", ~active)):
                    gm = interval_metrics(
                        val["y_price"].to_numpy()[mask],
                        lower[mask],
                        upper[mask],
                        val["price_t"].to_numpy()[mask],
                    )
                    commodity_rows.append(
                        {
                            "model": model,
                            "conformal_variant": variant,
                            "level": level,
                            "commodity": f"[{name}]",
                            **gm,
                            "coverage_gap_pp": (gm["coverage"] - level) * 100.0,
                            "gate_activation_rate": float(active[mask].mean()),
                        }
                    )
    summary_df = pd.DataFrame(summary_rows)
    by_commodity_df = pd.DataFrame(commodity_rows)

    runtime_sec = float(time.perf_counter() - t_start)
    config_dict: dict[str, object] = {
        "stage": 8,
        "experiment": "split_conformal_intervals_two_stage",
        "seed": SEED,
        "n_splits_cv": n_splits_cv,
        "n_train_observed": int(len(train_obs)),
        "n_calibration_oof": int(len(oof)),
        "n_val_observed": int(len(val_obs)),
        "max_target_date_processed": str(df["target_date"].max().date()),
        "test_touched": False,
        "models": {
            "calibrated_hard": {
                "threshold_calibrated_prob": CALIBRATED_THRESHOLD,
                "regressor": "global_xgb Stage 3 config, all train observed",
            },
            "weighted_hard": {
                "threshold_raw_prob": WEIGHTED_THRESHOLD,
                "changed_row_weight": WEIGHTED_CHANGED_WEIGHT,
                "regressor": "global_xgb Stage 3 config, weighted changed rows",
            },
            "classifier_params": CLASSIFIER_PARAMS,
            "scale_pos_weight_final": scale_pos_weight_final,
        },
        "conformal": {
            "method": "split conformal, finite-sample quantile ceil((n+1)*level)/n",
            "score": "|y_price - pred| / price_t",
            "calibration_source": (
                "OOF residuals from chronological 3-fold CV inside train only; "
                "validation never used for calibration"
            ),
            "variants": list(CONFORMAL_VARIANTS),
            "levels": list(LEVELS),
            "interval": "pred +/- q*price_t, lower clipped at 0, contains pred",
            "caveat": (
                "Isotonic calibrator fit on pooled OOF and applied back to OOF "
                "rows for calibrated_hard gate assignment; classifier/regressor "
                "OOF predictions are honest, gate assignment slightly in-sample. "
                "Coverage guarantee is marginal under exchangeability; time-series "
                "drift can break it, hence empirical validation coverage reported."
            ),
        },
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
    summary_df.to_csv(reports_dir / "stage8_val_summary.csv", index=False)
    by_commodity_df.to_csv(reports_dir / "stage8_by_commodity.csv", index=False)
    quantiles_df.to_csv(reports_dir / "stage8_quantiles.csv", index=False)
    with open(reports_dir / "stage8_config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, ensure_ascii=False, indent=2)

    output_val_intervals_path = Path(output_val_intervals_path)
    output_val_intervals_path.parent.mkdir(parents=True, exist_ok=True)
    interval_out.to_csv(output_val_intervals_path, index=False)

    return Stage8Result(
        summary_df=summary_df,
        by_commodity_df=by_commodity_df,
        quantiles_df=quantiles_df,
        config_dict=config_dict,
        runtime_sec=runtime_sec,
    )
