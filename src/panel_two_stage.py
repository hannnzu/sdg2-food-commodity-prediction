"""Stage 6 experiment: two-stage (hurdle-style) change-detection gating.

A global XGBoost classifier predicts P(price changes tomorrow); the Stage 3
``global_xgb`` regressor is used only when that probability reaches a
threshold selected exclusively from chronological CV inside the observed
training split. Below the threshold the naive forecast (tomorrow = today)
is used. Evaluation happens once on observed validation targets; the test
period is never built or touched (hard ceiling: target_date <= 2025-07-02).
"""

from __future__ import annotations

import itertools
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

from src.panel_data import DEFAULT_REPORTS_DIR, VAL_END, build_panel_and_audit
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH, build_stage2_features
from src.panel_models import (
    GLOBAL_FEATURES,
    SEED,
    XGB_FIXED_PARAMS,
    add_fixed_onehot_columns,
    compute_series_metrics,
    convert_target_pred_to_price,
    make_date_cv_folds,
)

HYBRID_COMMODITIES: tuple[str, ...] = (
    "cabai_merah",
    "cabai_rawit",
    "telur_ayam",
    "bawang_merah",
)

VARIANTS: tuple[str, ...] = ("two_stage_global", "two_stage_hybrid_scope")

THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))

CLASSIFIER_GRID: tuple[dict[str, object], ...] = tuple(
    {"max_depth": md, "learning_rate": lr}
    for md, lr in itertools.product((2, 3), (0.03, 0.05))
)

CLASSIFIER_FIXED_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "min_child_weight": 5,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "gamma": 0,
    "tree_method": "hist",
    "random_state": SEED,
    "n_jobs": 1,
}

EXPECTED_TRAIN_OBSERVED = 57_204
EXPECTED_VAL_OBSERVED = 13_020
EXPECTED_NUM_SERIES = 60
DEFAULT_VAL_PREDICTIONS_PATH = (
    DEFAULT_FEATURES_OUTPUT_PATH.parent / "val_predictions_stage6.csv"
)


@dataclass(frozen=True)
class Stage6Result:
    val_df: pd.DataFrame
    summary_df: pd.DataFrame
    cv_threshold_df: pd.DataFrame
    classifier_metrics_df: pd.DataFrame
    error_analysis_df: pd.DataFrame
    comparators_df: pd.DataFrame
    config_dict: dict[str, object]
    success: dict[str, bool]
    runtime_sec: float


def change_label(y_diff: np.ndarray) -> np.ndarray:
    """Binary label: 1 when the observed price changes, 0 when unchanged."""
    return (np.asarray(y_diff, dtype=np.float64) != 0.0).astype(np.int64)


def assert_no_test_rows(df: pd.DataFrame) -> None:
    """Hard guard: no processed row may reach into the locked test period."""
    target_dates = pd.to_datetime(df["target_date"])
    if (target_dates > VAL_END).any():
        raise AssertionError(
            "Kebocoran periode test: ditemukan target_date > 2025-07-02."
        )
    if "split" in df.columns and (df["split"] == "test").any():
        raise AssertionError("Kebocoran periode test: ditemukan split='test'.")


def apply_gate(
    prob_change: np.ndarray,
    regressor_pred: np.ndarray,
    price_t: np.ndarray,
    threshold: float,
    scope_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use the regressor at/above threshold (and inside scope), else naive.

    Returns (gated price prediction, boolean gate-activation mask).
    """
    prob = np.asarray(prob_change, dtype=np.float64)
    reg = np.asarray(regressor_pred, dtype=np.float64)
    naive = np.asarray(price_t, dtype=np.float64)
    active = prob >= float(threshold)
    if scope_mask is not None:
        active = active & np.asarray(scope_mask, dtype=bool)
    return np.where(active, reg, naive), active


def select_threshold(curve_df: pd.DataFrame) -> float:
    """Pick threshold maximizing mean improvement; ties go to the higher one."""
    best_mean = curve_df["mean_improvement_pct"].max()
    tied = curve_df.loc[
        np.isclose(curve_df["mean_improvement_pct"], best_mean), "threshold"
    ]
    return float(tied.max())


def classifier_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-15, 1 - 1e-15)
    return {
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "auc": float(roc_auc_score(y, p)),
        "prevalence_change": float(y.mean()),
        "n": int(len(y)),
    }


def load_stage6_input(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
) -> pd.DataFrame:
    """Load/build Stage 2 features (train+validation only) without touching
    Stage 1-2 report artifacts; processed CSVs are gitignored."""
    features_path = Path(features_path)
    if features_path.exists():
        df = pd.read_csv(features_path)
    else:
        panel_df, _ = build_panel_and_audit()
        result = build_stage2_features(panel_df)
        df = result.features_df.copy()
        features_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(features_path, index=False)

    df["feature_date"] = pd.to_datetime(df["feature_date"], errors="raise")
    df["target_date"] = pd.to_datetime(df["target_date"], errors="raise")
    if df["is_observed_target"].dtype == object:
        df["is_observed_target"] = df["is_observed_target"].map(
            {"True": True, "False": False, True: True, False: False}
        )
    df["is_observed_target"] = df["is_observed_target"].astype(bool)
    assert_no_test_rows(df)
    df["y_pct"] = df["y_diff"] / df["price_t"]
    return add_fixed_onehot_columns(df)


def _global_regressor_params(reports_dir: Path) -> dict[str, object]:
    """Read the exact Stage 3 global_xgb configuration from committed artifacts."""
    cfg_path = Path(reports_dir) / "model_configs_stage3.json"
    with open(cfg_path, encoding="utf-8") as f:
        stage3 = json.load(f)
    glob = stage3["strategies"]["global_xgb"]
    if list(glob["features"]) != list(GLOBAL_FEATURES):
        raise AssertionError("Fitur global_xgb artefak Tahap 3 tidak cocok dengan kode.")
    params = dict(XGB_FIXED_PARAMS)
    params.update(glob["selected_params"])
    params["n_jobs"] = 1
    return params


def _fit_classifier(
    train_df: pd.DataFrame, params: dict[str, object]
) -> tuple[XGBClassifier, float]:
    y = change_label(train_df["y_diff"].to_numpy())
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise AssertionError("Kelas label perubahan tidak lengkap pada data latih.")
    scale_pos_weight = n_neg / n_pos
    mdl = XGBClassifier(
        **CLASSIFIER_FIXED_PARAMS, **params, scale_pos_weight=scale_pos_weight
    )
    mdl.fit(train_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64), y)
    return mdl, float(scale_pos_weight)


def _fit_regressor(
    train_df: pd.DataFrame, params: dict[str, object]
) -> XGBRegressor:
    mdl = XGBRegressor(**params)
    mdl.fit(
        train_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64),
        train_df["y_pct"].to_numpy(dtype=np.float64),
    )
    return mdl


def _predict_prob(mdl: XGBClassifier, df: pd.DataFrame) -> np.ndarray:
    return mdl.predict_proba(df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64))[:, 1]


def _predict_price(mdl: XGBRegressor, df: pd.DataFrame) -> np.ndarray:
    return convert_target_pred_to_price(
        df["price_t"].to_numpy(),
        mdl.predict(df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)),
        "y_pct",
    )


def _threshold_curve(oof: pd.DataFrame) -> pd.DataFrame:
    """Mean/median per-series improvement vs naive for every threshold (OOF)."""
    rows: list[dict[str, object]] = []
    for thr in THRESHOLD_GRID:
        pred, active = apply_gate(
            oof["prob_change"].to_numpy(),
            oof["pred_regressor"].to_numpy(),
            oof["price_t"].to_numpy(),
            thr,
        )
        frame = oof[["commodity", "province", "y_price", "price_t"]].copy()
        frame["abs_err_model"] = np.abs(frame["y_price"].to_numpy() - pred)
        frame["abs_err_naive"] = np.abs(
            frame["y_price"].to_numpy() - frame["price_t"].to_numpy()
        )
        grp = frame.groupby(["commodity", "province"], sort=False)[
            ["abs_err_model", "abs_err_naive"]
        ].mean()
        improvements = (
            (grp["abs_err_naive"] - grp["abs_err_model"]) / grp["abs_err_naive"] * 100.0
        )
        rows.append(
            {
                "threshold": thr,
                "mean_improvement_pct": float(improvements.mean()),
                "median_improvement_pct": float(improvements.median()),
                "n_series_beats_naive": int((improvements > 0).sum()),
                "gate_activation_rate": float(active.mean()),
            }
        )
    return pd.DataFrame(rows)


def _comparators(reports_dir: Path, train_naive_mae_map: dict) -> pd.DataFrame:
    """Validation comparators from committed Stage 3 artifacts (not recomputed
    with a different method); selective_hybrid derived exactly as registered."""
    comp = pd.read_csv(Path(reports_dir) / "model_comparison_val.csv")
    rows: list[dict[str, object]] = []

    glob = comp.loc[comp["strategy"] == "global_xgb"].copy()
    hybrid = glob.copy()
    in_scope = hybrid["commodity"].isin(HYBRID_COMMODITIES)
    hybrid["mae"] = np.where(in_scope, hybrid["mae"], hybrid["naive_mae"])
    hybrid["improvement_pct"] = np.where(in_scope, hybrid["improvement_pct"], 0.0)
    # MAPE/MASE for naive-scoped series: scale by the same naive ratio.
    ratio = np.where(
        hybrid["naive_mae"] > 0, hybrid["mae"] / hybrid["naive_mae"], 1.0
    )
    naive_scores = pd.read_csv(Path(reports_dir) / "naive_val_scores.csv")
    naive_map = {
        (r.commodity, r.province): r for r in naive_scores.itertuples(index=False)
    }
    hybrid["mape_pct"] = [
        (row.mape_pct if row.commodity in HYBRID_COMMODITIES
         else float(naive_map[(row.commodity, row.province)].mape_observed_pct))
        for row in hybrid.itertuples(index=False)
    ]
    hybrid["mase"] = [
        row.mae / train_naive_mae_map[(row.commodity, row.province)]
        for row in hybrid.itertuples(index=False)
    ]
    del ratio

    naive = glob.copy()
    naive["mae"] = naive["naive_mae"]
    naive["improvement_pct"] = 0.0
    naive["mape_pct"] = [
        float(naive_map[(r.commodity, r.province)].mape_observed_pct)
        for r in naive.itertuples(index=False)
    ]
    naive["mase"] = [
        r.mae / train_naive_mae_map[(r.commodity, r.province)]
        for r in naive.itertuples(index=False)
    ]

    frames = {
        "naive": naive,
        "global_xgb": glob,
        "per_commodity_xgb": comp.loc[comp["strategy"] == "per_commodity_xgb"],
        "selective_hybrid": hybrid,
    }
    for name, frame in frames.items():
        rows.append(
            {
                "strategy": name,
                "median_improvement_pct": float(frame["improvement_pct"].median()),
                "mean_improvement_pct": float(frame["improvement_pct"].mean()),
                "n_beats_naive": int((frame["improvement_pct"] > 0).sum()),
                "median_mae": float(frame["mae"].median()),
                "median_mape_pct": float(frame["mape_pct"].median()),
                "median_mase": float(frame["mase"].median()),
            }
        )
    return pd.DataFrame(rows)


def run_stage6(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    output_val_pred_path: Path = DEFAULT_VAL_PREDICTIONS_PATH,
    n_splits_cv: int = 3,
) -> Stage6Result:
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

    # --- Chronological CV inside train: OOF classifier probs + regressor preds
    oof_parts: list[pd.DataFrame] = []
    for fold_id, (tr_dates, va_dates) in enumerate(cv_folds, start=1):
        tr_f = train_obs.loc[train_obs["target_date"].isin(tr_dates)].reset_index(drop=True)
        va_f = train_obs.loc[train_obs["target_date"].isin(va_dates)].reset_index(drop=True)
        reg = _fit_regressor(tr_f, regressor_params)
        part = va_f[
            ["commodity", "province", "target_date", "y_price", "price_t", "y_diff"]
        ].copy()
        part["fold"] = fold_id
        part["pred_regressor"] = _predict_price(reg, va_f)
        for cfg_idx, params in enumerate(CLASSIFIER_GRID):
            clf, _ = _fit_classifier(tr_f, params)
            part[f"prob_cfg{cfg_idx}"] = _predict_prob(clf, va_f)
        oof_parts.append(part)
        print(f"[CV] fold {fold_id}: train={len(tr_f)} oof={len(va_f)}")
    oof = pd.concat(oof_parts, ignore_index=True)
    assert_no_test_rows(oof)
    oof_labels = change_label(oof["y_diff"].to_numpy())

    # Classifier config by pooled OOF Brier score (lowest wins).
    brier_by_cfg: dict[int, float] = {}
    for cfg_idx in range(len(CLASSIFIER_GRID)):
        brier_by_cfg[cfg_idx] = float(
            brier_score_loss(oof_labels, oof[f"prob_cfg{cfg_idx}"].to_numpy())
        )
    best_cfg_idx = min(brier_by_cfg, key=lambda k: brier_by_cfg[k])
    best_clf_params = dict(CLASSIFIER_GRID[best_cfg_idx])
    oof["prob_change"] = oof[f"prob_cfg{best_cfg_idx}"].to_numpy()
    print(f"[CV] classifier selected={best_clf_params} brier={brier_by_cfg}")

    cv_threshold_df = _threshold_curve(oof)
    threshold = select_threshold(cv_threshold_df)
    print(f"[CV] threshold selected={threshold}")

    # --- Final fit on full train observed; validation evaluated exactly once
    clf_final, scale_pos_weight_final = _fit_classifier(train_obs, best_clf_params)
    reg_final = _fit_regressor(train_obs, regressor_params)
    val_prob = _predict_prob(clf_final, val_obs)
    val_reg_pred = _predict_price(reg_final, val_obs)
    if np.isnan(val_prob).any() or np.isnan(val_reg_pred).any():
        raise AssertionError("Prediksi validation mengandung NaN.")

    scope_mask = val_obs["commodity"].isin(HYBRID_COMMODITIES).to_numpy()
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "two_stage_global": apply_gate(
            val_prob, val_reg_pred, val_obs["price_t"].to_numpy(), threshold
        ),
        "two_stage_hybrid_scope": apply_gate(
            val_prob,
            val_reg_pred,
            val_obs["price_t"].to_numpy(),
            threshold,
            scope_mask=scope_mask,
        ),
    }

    val_rows: list[dict[str, object]] = []
    for variant, (pred, active) in preds.items():
        frame = val_obs[["commodity", "province"]].copy()
        frame["pred"] = pred
        frame["active"] = active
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
                    "gate_activation_rate": float(grp["active"].mean()),
                }
            )
    val_df = pd.DataFrame(val_rows)
    if len(val_df) != EXPECTED_NUM_SERIES * len(VARIANTS):
        raise AssertionError(f"two_stage_val harus 120 baris, ditemukan {len(val_df)}.")

    summary_rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        sub = val_df.loc[val_df["variant"] == variant]
        _, active = preds[variant]
        summary_rows.append(
            {
                "level": "overall",
                "variant": variant,
                "commodity": "ALL",
                "n_series": int(len(sub)),
                "median_improvement_pct": float(sub["improvement_pct"].median()),
                "mean_improvement_pct": float(sub["improvement_pct"].mean()),
                "n_beats_naive": int(sub["beats_naive"].sum()),
                "median_mae": float(sub["mae"].median()),
                "median_mape_pct": float(sub["mape_pct"].median()),
                "median_mase": float(sub["mase"].median()),
                "gate_activation_rate": float(active.mean()),
            }
        )
        for comm, grp in sub.groupby("commodity", sort=False):
            comm_active = active[val_obs["commodity"].to_numpy() == comm]
            summary_rows.append(
                {
                    "level": "commodity",
                    "variant": variant,
                    "commodity": comm,
                    "n_series": int(len(grp)),
                    "median_improvement_pct": float(grp["improvement_pct"].median()),
                    "mean_improvement_pct": float(grp["improvement_pct"].mean()),
                    "n_beats_naive": int(grp["beats_naive"].sum()),
                    "median_mae": float(grp["mae"].median()),
                    "median_mape_pct": float(grp["mape_pct"].median()),
                    "median_mase": float(grp["mase"].median()),
                    "gate_activation_rate": float(comm_active.mean()),
                }
            )
    summary_df = pd.DataFrame(summary_rows)

    # --- Classifier metrics (OOF + validation) and validation calibration
    metric_rows: list[dict[str, object]] = []
    for split_name, labels, probs in (
        ("cv_oof", oof_labels, oof["prob_change"].to_numpy()),
        ("validation", change_label(val_obs["y_diff"].to_numpy()), val_prob),
    ):
        metric_rows.append(
            {"section": "metrics", "split": split_name, **classifier_metrics(labels, probs)}
        )
    calib = pd.DataFrame(
        {
            "prob": val_prob,
            "label": change_label(val_obs["y_diff"].to_numpy()),
        }
    )
    calib["decile"] = pd.qcut(calib["prob"], 10, labels=False, duplicates="drop") + 1
    for decile, grp in calib.groupby("decile"):
        metric_rows.append(
            {
                "section": "calibration_validation",
                "split": "validation",
                "decile": int(decile),
                "mean_prob": float(grp["prob"].mean()),
                "freq_change_actual": float(grp["label"].mean()),
                "n": int(len(grp)),
            }
        )
    classifier_metrics_df = pd.DataFrame(metric_rows)

    # --- Error analysis: changed vs unchanged days (validation observed)
    hybrid_pred = np.where(scope_mask, val_reg_pred, val_obs["price_t"].to_numpy())
    err_frame = pd.DataFrame(
        {
            "changed": change_label(val_obs["y_diff"].to_numpy()).astype(bool),
            "y_price": val_obs["y_price"].to_numpy(),
            "naive": val_obs["price_t"].to_numpy(),
            "selective_hybrid": hybrid_pred,
            "two_stage_global": preds["two_stage_global"][0],
            "two_stage_hybrid_scope": preds["two_stage_hybrid_scope"][0],
        }
    )
    err_rows: list[dict[str, object]] = []
    for changed, grp in err_frame.groupby("changed"):
        for name in ("naive", "selective_hybrid", "two_stage_global", "two_stage_hybrid_scope"):
            err_rows.append(
                {
                    "day_type": "price_changed" if changed else "price_unchanged",
                    "strategy": name,
                    "n": int(len(grp)),
                    "mae": float(np.abs(grp["y_price"] - grp[name]).mean()),
                }
            )
    error_analysis_df = pd.DataFrame(err_rows)

    comparators_df = _comparators(reports_dir, train_naive_mae_map)
    hybrid_row = comparators_df.loc[
        comparators_df["strategy"] == "selective_hybrid"
    ].iloc[0]

    success: dict[str, bool] = {}
    for variant in VARIANTS:
        row = summary_df.loc[
            (summary_df["level"] == "overall") & (summary_df["variant"] == variant)
        ].iloc[0]
        success[variant] = bool(
            row["mean_improvement_pct"] > float(hybrid_row["mean_improvement_pct"])
            and row["n_beats_naive"] >= 16
            and row["median_improvement_pct"]
            >= float(hybrid_row["median_improvement_pct"])
        )

    runtime_sec = float(time.perf_counter() - t_start)
    config_dict: dict[str, object] = {
        "stage": 6,
        "experiment": "two_stage_change_detection_gating",
        "seed": SEED,
        "n_splits_cv": n_splits_cv,
        "n_train_observed": int(len(train_obs)),
        "n_val_observed": int(len(val_obs)),
        "max_target_date_processed": str(df["target_date"].max().date()),
        "test_touched": False,
        "features": list(GLOBAL_FEATURES),
        "regressor": {
            "source": "reports/model_configs_stage3.json strategies.global_xgb",
            "params": {k: v for k, v in regressor_params.items()},
        },
        "classifier": {
            "grid": [dict(g) for g in CLASSIFIER_GRID],
            "fixed_params": CLASSIFIER_FIXED_PARAMS,
            "selected_params": best_clf_params,
            "oof_brier_by_config": {
                json.dumps(CLASSIFIER_GRID[i], sort_keys=True): brier_by_cfg[i]
                for i in range(len(CLASSIFIER_GRID))
            },
            "scale_pos_weight_final": scale_pos_weight_final,
        },
        "threshold_grid": list(THRESHOLD_GRID),
        "threshold_selected": threshold,
        "threshold_selection": (
            "max mean per-series MAE improvement vs naive on pooled "
            "chronological-CV out-of-fold predictions inside train; "
            "ties resolved to the higher threshold"
        ),
        "hybrid_commodities": list(HYBRID_COMMODITIES),
        "success_criteria": {
            "mean_improvement_gt_hybrid_pct": float(hybrid_row["mean_improvement_pct"]),
            "n_beats_naive_gte": 16,
            "median_improvement_gte_hybrid_pct": float(
                hybrid_row["median_improvement_pct"]
            ),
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
    val_df.to_csv(reports_dir / "two_stage_val.csv", index=False)
    summary_df.to_csv(reports_dir / "two_stage_val_summary.csv", index=False)
    cv_threshold_df.to_csv(reports_dir / "two_stage_cv_threshold.csv", index=False)
    classifier_metrics_df.to_csv(
        reports_dir / "two_stage_classifier_metrics.csv", index=False
    )
    error_analysis_df.to_csv(reports_dir / "two_stage_error_analysis.csv", index=False)
    with open(reports_dir / "two_stage_config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, ensure_ascii=False, indent=2)

    output_val_pred_path = Path(output_val_pred_path)
    output_val_pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_out = val_obs[
        ["commodity", "province", "target_date", "y_price", "price_t", "y_diff"]
    ].copy()
    pred_out["target_date"] = pred_out["target_date"].dt.strftime("%Y-%m-%d")
    pred_out["prob_change"] = val_prob
    pred_out["pred_regressor"] = val_reg_pred
    pred_out["pred_naive"] = val_obs["price_t"].to_numpy()
    pred_out["pred_selective_hybrid"] = hybrid_pred
    for variant in VARIANTS:
        pred_out[f"pred_{variant}"] = preds[variant][0]
        pred_out[f"gate_active_{variant}"] = preds[variant][1]
    pred_out.to_csv(output_val_pred_path, index=False)

    return Stage6Result(
        val_df=val_df,
        summary_df=summary_df,
        cv_threshold_df=cv_threshold_df,
        classifier_metrics_df=classifier_metrics_df,
        error_analysis_df=error_analysis_df,
        comparators_df=comparators_df,
        config_dict=config_dict,
        success=success,
        runtime_sec=runtime_sec,
    )
