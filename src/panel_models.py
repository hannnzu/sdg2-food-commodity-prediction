"""Reusable module for Stage 3: comparing 4 modeling strategies against naive
strictly on the validation split (observed targets), with chronological CV tuning
performed exclusively inside the observed training split.
"""

from __future__ import annotations

import itertools
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.panel_data import COMMODITY_SLUGS, DEFAULT_REPORTS_DIR, JAVA_PROVINCES, VAL_END
from src.panel_features import (
    DEFAULT_FEATURES_OUTPUT_PATH,
    FEATURE_COLUMNS,
    load_or_build_panel,
    run_stage2,
)

SEED = 42

RELATIVE_FEATURES: tuple[str, ...] = (
    "ratio_roll_mean_7",
    "ratio_roll_mean_14",
    "pct_change_1",
    "pct_change_7",
    "rel_roll_std_7",
    "rel_roll_std_14",
    "unchanged_streak_days",
    "last_nonzero_change_pct",
    "zero_change_share_7",
    "zero_change_share_14",
    "zero_change_share_30",
    "gap_days_since_observed",
    "is_observed_t",
    "price_ratio_other_provinces",
    "other_provinces_pct_change_1",
    "dow_target",
    "month_target",
    "month_sin_target",
    "month_cos_target",
    "dekat_hari_raya_target",
)

ONEHOT_COMMODITY_COLS: tuple[str, ...] = tuple(f"commodity_{c}" for c in COMMODITY_SLUGS)
ONEHOT_PROVINCE_COLS: tuple[str, ...] = tuple(f"province_{p}" for p in JAVA_PROVINCES)

LOCAL_XGB_FEATURES: tuple[str, ...] = FEATURE_COLUMNS
GLOBAL_FEATURES: tuple[str, ...] = RELATIVE_FEATURES + ONEHOT_COMMODITY_COLS + ONEHOT_PROVINCE_COLS
PER_COMMODITY_FEATURES: tuple[str, ...] = RELATIVE_FEATURES + ONEHOT_PROVINCE_COLS

STRATEGIES: tuple[str, ...] = (
    "local_xgb",
    "global_xgb",
    "per_commodity_xgb",
    "global_ridge",
)

XGB_FIXED_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "gamma": 0,
    "objective": "reg:absoluteerror",
    "tree_method": "hist",
    "random_state": SEED,
}

XGB_GRID: tuple[dict[str, object], ...] = tuple(
    {"max_depth": md, "learning_rate": lr, "min_child_weight": mcw}
    for md, lr, mcw in itertools.product((2, 3, 4), (0.03, 0.05), (1, 5))
)

RIDGE_GRID: tuple[dict[str, object], ...] = tuple(
    {"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 1000.0)
)

EXPECTED_NUM_SERIES = 60
EXPECTED_VAL_OBSERVED_PER_SERIES = 217
DEFAULT_VAL_PREDICTIONS_PATH = DEFAULT_FEATURES_OUTPUT_PATH.parent / "val_predictions_stage3.csv"


@dataclass(frozen=True)
class Stage3Result:
    comparison_val_df: pd.DataFrame
    summary_df: pd.DataFrame
    tuning_df: pd.DataFrame
    val_predictions_df: pd.DataFrame
    configs_dict: dict[str, object]
    recommended_strategy: str
    runtime_sec: float


def add_fixed_onehot_columns(
    df: pd.DataFrame,
    commodities: Iterable[str] = COMMODITY_SLUGS,
    provinces: Iterable[str] = JAVA_PROVINCES,
) -> pd.DataFrame:
    """Add deterministic one-hot columns using fixed category order (never fit on val)."""
    out = df.copy()
    for c in commodities:
        out[f"commodity_{c}"] = (out["commodity"] == c).astype(np.float64)
    for p in provinces:
        out[f"province_{p}"] = (out["province"] == p).astype(np.float64)
    return out


def convert_target_pred_to_price(
    price_t: np.ndarray,
    pred_target: np.ndarray,
    target_mode: str,
) -> np.ndarray:
    """Convert y_diff or y_pct prediction back to Rp/kg price scale."""
    p = np.asarray(price_t, dtype=np.float64)
    pred = np.asarray(pred_target, dtype=np.float64)
    if target_mode == "y_diff":
        return p + pred
    if target_mode == "y_pct":
        return p * (1.0 + pred)
    raise ValueError(f"Unknown target_mode: {target_mode}")


def make_date_cv_folds(
    train_obs_df: pd.DataFrame,
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build chronological CV folds based on sorted unique target_date in train_obs."""
    unique_dates = np.sort(pd.to_datetime(train_obs_df["target_date"]).unique())
    if len(unique_dates) <= n_splits:
        raise ValueError("Jumlah tanggal unik tidak cukup untuk TimeSeriesSplit.")
    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in tscv.split(unique_dates):
        tr_dates = unique_dates[tr_idx]
        va_dates = unique_dates[va_idx]
        if tr_dates.max() >= va_dates.min():
            raise AssertionError("CV date fold overlap detected.")
        folds.append((tr_dates, va_dates))
    return folds


def compute_series_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    price_t: np.ndarray,
    train_naive_mae: float,
) -> dict[str, float | bool]:
    """Compute MAE, MAPE (%), MASE, naive_mae, improvement_pct, and beats_naive."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    pt = np.asarray(price_t, dtype=np.float64)
    if train_naive_mae <= 0:
        raise AssertionError("train_naive_mae harus > 0 untuk menghitung MASE.")

    abs_err = np.abs(yt - yp)
    naive_err = np.abs(yt - pt)
    mae = float(abs_err.mean())
    naive_mae = float(naive_err.mean())
    mape_pct = float((abs_err / yt).mean() * 100.0)
    mase = float(mae / train_naive_mae)
    improvement_pct = float((naive_mae - mae) / naive_mae * 100.0) if naive_mae > 0 else 0.0
    beats_naive = bool(improvement_pct > 0.0)
    return {
        "mae": mae,
        "mape_pct": mape_pct,
        "mase": mase,
        "naive_mae": naive_mae,
        "improvement_pct": improvement_pct,
        "beats_naive": beats_naive,
    }


def _score_cv_median_ratio(cv_frame: pd.DataFrame) -> float:
    """Compute median across series of (CV MAE model / CV MAE naive)."""
    df = cv_frame.copy()
    df["abs_err_model"] = (df["y_price"] - df["y_pred"]).abs()
    df["abs_err_naive"] = (df["y_price"] - df["price_t"]).abs()
    grp = df.groupby(["commodity", "province"], sort=False)[["abs_err_model", "abs_err_naive"]].mean()
    if (grp["abs_err_naive"] <= 0).any():
        raise AssertionError("Terdapat deret dengan MAE CV naif == 0 sehingga rasio tidak terdefinisi.")
    ratios = grp["abs_err_model"] / grp["abs_err_naive"]
    return float(ratios.median())


def _fit_predict_strategy_once(
    strategy: str,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    params: dict[str, object],
    n_jobs_xgb: int = -1,
) -> np.ndarray:
    """Fit strategy on train_df (observed train rows only) and predict prices on eval_df."""
    if not train_df["is_observed_target"].all():
        raise AssertionError("Baris latih wajib memiliki is_observed_target=True.")

    if strategy == "local_xgb":
        preds = np.empty(len(eval_df), dtype=np.float64)
        preds.fill(np.nan)
        eval_groups = {k: idx for k, idx in eval_df.groupby(["commodity", "province"], sort=False).groups.items()}
        for key, tr_grp in train_df.groupby(["commodity", "province"], sort=False):
            if key not in eval_groups:
                continue
            ev_idx = eval_groups[key]
            ev_grp = eval_df.loc[ev_idx]
            X_tr = tr_grp[list(LOCAL_XGB_FEATURES)].to_numpy(dtype=np.float64)
            y_tr = tr_grp["y_diff"].to_numpy(dtype=np.float64)
            X_ev = ev_grp[list(LOCAL_XGB_FEATURES)].to_numpy(dtype=np.float64)
            mdl = XGBRegressor(**XGB_FIXED_PARAMS, **params, n_jobs=1)
            mdl.fit(X_tr, y_tr)
            preds[eval_df.index.get_indexer(ev_idx)] = convert_target_pred_to_price(
                ev_grp["price_t"].to_numpy(), mdl.predict(X_ev), "y_diff"
            )
        if np.isnan(preds).any():
            raise AssertionError("Ada baris eval local_xgb yang tidak terprediksi.")
        return preds

    if strategy == "global_xgb":
        X_tr = train_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        y_tr = train_df["y_pct"].to_numpy(dtype=np.float64)
        X_ev = eval_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        mdl = XGBRegressor(**XGB_FIXED_PARAMS, **params, n_jobs=n_jobs_xgb)
        mdl.fit(X_tr, y_tr)
        return convert_target_pred_to_price(eval_df["price_t"].to_numpy(), mdl.predict(X_ev), "y_pct")

    if strategy == "per_commodity_xgb":
        preds = np.empty(len(eval_df), dtype=np.float64)
        preds.fill(np.nan)
        eval_groups = {k: idx for k, idx in eval_df.groupby("commodity", sort=False).groups.items()}
        for comm, tr_grp in train_df.groupby("commodity", sort=False):
            if comm not in eval_groups:
                continue
            ev_idx = eval_groups[comm]
            ev_grp = eval_df.loc[ev_idx]
            X_tr = tr_grp[list(PER_COMMODITY_FEATURES)].to_numpy(dtype=np.float64)
            y_tr = tr_grp["y_pct"].to_numpy(dtype=np.float64)
            X_ev = ev_grp[list(PER_COMMODITY_FEATURES)].to_numpy(dtype=np.float64)
            mdl = XGBRegressor(**XGB_FIXED_PARAMS, **params, n_jobs=n_jobs_xgb)
            mdl.fit(X_tr, y_tr)
            preds[eval_df.index.get_indexer(ev_idx)] = convert_target_pred_to_price(
                ev_grp["price_t"].to_numpy(), mdl.predict(X_ev), "y_pct"
            )
        if np.isnan(preds).any():
            raise AssertionError("Ada baris eval per_commodity_xgb yang tidak terprediksi.")
        return preds

    if strategy == "global_ridge":
        X_tr = train_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        y_tr = train_df["y_pct"].to_numpy(dtype=np.float64)
        X_ev = eval_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        scaler = StandardScaler().fit(X_tr)
        mdl = Ridge(alpha=float(params["alpha"]), random_state=SEED)
        mdl.fit(scaler.transform(X_tr), y_tr)
        return convert_target_pred_to_price(
            eval_df["price_t"].to_numpy(), mdl.predict(scaler.transform(X_ev)), "y_pct"
        )

    raise ValueError(f"Unknown strategy: {strategy}")


def load_stage3_input(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> pd.DataFrame:
    """Load Stage 2 feature panel and strictly assert zero test-period leakage."""
    features_path = Path(features_path)
    if not features_path.exists():
        # Rebuild automatically via Stage 1 & Stage 2 functions
        panel_path = features_path.parent / "panel_10x6.csv"
        if not panel_path.exists():
            load_or_build_panel(panel_path=panel_path)
        run_stage2(panel_path=panel_path, output_features_path=features_path, reports_dir=reports_dir)

    df = pd.read_csv(features_path)
    df["feature_date"] = pd.to_datetime(df["feature_date"], errors="raise")
    df["target_date"] = pd.to_datetime(df["target_date"], errors="raise")
    if df["is_observed_target"].dtype == object:
        df["is_observed_target"] = df["is_observed_target"].map(
            {"True": True, "False": False, True: True, False: False}
        )
    df["is_observed_target"] = df["is_observed_target"].astype(bool)

    if (df["target_date"] > VAL_END).any() or (df["split"] == "test").any():
        raise AssertionError("Kebocoran data: ditemukan target_date > 2025-07-02 atau split='test' pada input Tahap 3.")

    df["y_pct"] = df["y_diff"] / df["price_t"]
    df = add_fixed_onehot_columns(df)
    return df


def run_stage3(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    naive_scores_path: Path = DEFAULT_REPORTS_DIR / "naive_val_scores.csv",
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    output_val_pred_path: Path = DEFAULT_VAL_PREDICTIONS_PATH,
    n_splits_cv: int = 3,
    validate_stage1_match: bool = True,
) -> Stage3Result:
    """Execute full Stage 3 pipeline: train CV tuning + single validation evaluation."""
    t_start = time.perf_counter()
    df = load_stage3_input(features_path=features_path, reports_dir=reports_dir)

    train_obs = df.loc[(df["split"] == "train") & (df["is_observed_target"])].copy().reset_index(drop=True)
    val_all = df.loc[df["split"] == "validation"].copy().reset_index(drop=True)
    val_obs = val_all.loc[val_all["is_observed_target"]].copy().reset_index(drop=True)

    n_train_obs = int(len(train_obs))
    n_val_obs = int(len(val_obs))
    if n_train_obs == 0 or n_val_obs == 0:
        raise AssertionError("Train observed atau validation observed kosong.")

    # Verify recomputed naive validation scores match Stage 1 naive_val_scores.csv
    if validate_stage1_match:
        naive_s1 = pd.read_csv(naive_scores_path)
        for (comm, prov), grp in val_obs.groupby(["commodity", "province"], sort=False):
            n_obs_s = int(len(grp))
            if n_obs_s != EXPECTED_VAL_OBSERVED_PER_SERIES:
                raise AssertionError(f"Expected {EXPECTED_VAL_OBSERVED_PER_SERIES} val observed rows, got {n_obs_s}.")
            abs_e = (grp["y_price"] - grp["price_t"]).abs()
            mae_re = float(abs_e.mean())
            mape_re = float((abs_e / grp["y_price"]).mean() * 100.0)
            s1_row = naive_s1.loc[(naive_s1["commodity"] == comm) & (naive_s1["province"] == prov)].iloc[0]
            if int(s1_row["n_val_observed_target"]) != n_obs_s:
                raise AssertionError(f"Mismatch n_val_observed untuk {comm}-{prov}.")
            if not np.isclose(mae_re, float(s1_row["mae_observed"]), atol=1e-7, rtol=1e-7):
                raise AssertionError(f"Mismatch MAE naif Tahap 1 vs hitung ulang pada {comm}-{prov}.")
            if not np.isclose(mape_re, float(s1_row["mape_observed_pct"]), atol=1e-7, rtol=1e-7):
                raise AssertionError(f"Mismatch MAPE naif Tahap 1 vs hitung ulang pada {comm}-{prov}.")

    # Train observed naive MAE per series (denominator for MASE)
    train_naive_mae_map = (
        train_obs.groupby(["commodity", "province"], sort=False)["y_diff"]
        .apply(lambda s: float(s.abs().mean()))
        .to_dict()
    )

    cv_folds = make_date_cv_folds(train_obs, n_splits=n_splits_cv)

    tuning_rows: list[dict[str, object]] = []
    best_configs: dict[str, dict[str, object]] = {}
    best_cv_scores: dict[str, float] = {}

    for strategy in STRATEGIES:
        grid = RIDGE_GRID if strategy == "global_ridge" else XGB_GRID
        strat_records: list[dict[str, object]] = []
        t_strat = time.perf_counter()

        for cfg_idx, params in enumerate(grid):
            fold_preds: list[pd.DataFrame] = []
            for fold_id, (tr_dates, va_dates) in enumerate(cv_folds, start=1):
                tr_f = train_obs.loc[train_obs["target_date"].isin(tr_dates)].reset_index(drop=True)
                va_f = train_obs.loc[train_obs["target_date"].isin(va_dates)].reset_index(drop=True)
                pred_va = _fit_predict_strategy_once(strategy, tr_f, va_f, params, n_jobs_xgb=-1)
                fold_preds.append(
                    pd.DataFrame(
                        {
                            "commodity": va_f["commodity"].to_numpy(),
                            "province": va_f["province"].to_numpy(),
                            "y_price": va_f["y_price"].to_numpy(dtype=np.float64),
                            "price_t": va_f["price_t"].to_numpy(dtype=np.float64),
                            "y_pred": pred_va,
                        }
                    )
                )

            pooled_cv = pd.concat(fold_preds, ignore_index=True)
            med_ratio = _score_cv_median_ratio(pooled_cv)
            rec = {
                "strategy": strategy,
                "config_id": cfg_idx,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_median_mae_ratio_vs_naive": med_ratio,
                "is_selected": False,
                **params,
            }
            strat_records.append(rec)

        # Select winning config for this strategy strictly from CV criterion (smallest median ratio)
        best_rec = min(strat_records, key=lambda r: float(r["cv_median_mae_ratio_vs_naive"]))
        best_rec["is_selected"] = True
        best_configs[strategy] = json.loads(str(best_rec["params_json"]))
        best_cv_scores[strategy] = float(best_rec["cv_median_mae_ratio_vs_naive"])
        tuning_rows.extend(strat_records)
        print(
            f"[CV] {strategy:18s} | selected={best_configs[strategy]} | "
            f"cv_median_ratio={best_cv_scores[strategy]:.5f} | {time.perf_counter() - t_strat:.1f}s"
        )

    tuning_df = pd.DataFrame(tuning_rows)

    # Fit each strategy ONCE on full train_obs with selected params and predict on ALL validation rows
    val_pred_table = val_all[
        ["commodity", "province", "target_date", "is_observed_target", "y_price", "price_t"]
    ].copy()
    val_pred_table["pred_naive"] = val_pred_table["price_t"].to_numpy(dtype=np.float64)

    for strategy in STRATEGIES:
        preds_all_val = _fit_predict_strategy_once(
            strategy=strategy,
            train_df=train_obs,
            eval_df=val_all,
            params=best_configs[strategy],
            n_jobs_xgb=-1,
        )
        if np.isnan(preds_all_val).any():
            raise AssertionError(f"Ditemukan NaN pada prediksi validation untuk {strategy}.")
        val_pred_table[f"pred_{strategy}"] = preds_all_val

    # Evaluate ONLY on validation rows with is_observed_target == True
    val_pred_obs = val_pred_table.loc[val_pred_table["is_observed_target"]].copy()
    comp_rows: list[dict[str, object]] = []
    for strategy in STRATEGIES:
        pcol = f"pred_{strategy}"
        for (comm, prov), grp in val_pred_obs.groupby(["commodity", "province"], sort=False):
            m = compute_series_metrics(
                y_true=grp["y_price"].to_numpy(),
                y_pred=grp[pcol].to_numpy(),
                price_t=grp["price_t"].to_numpy(),
                train_naive_mae=train_naive_mae_map[(comm, prov)],
            )
            comp_rows.append(
                {
                    "commodity": comm,
                    "province": prov,
                    "strategy": strategy,
                    "n_val_observed": int(len(grp)),
                    **m,
                }
            )

    comparison_val_df = pd.DataFrame(comp_rows)
    if len(comparison_val_df) != EXPECTED_NUM_SERIES * len(STRATEGIES):
        raise AssertionError(
            f"model_comparison_val.csv harus {EXPECTED_NUM_SERIES * len(STRATEGIES)} baris, "
            f"ditemukan {len(comparison_val_df)}."
        )

    # Aggregate summary per strategy
    summary_rows: list[dict[str, object]] = []
    for strategy in STRATEGIES:
        sub = comparison_val_df.loc[comparison_val_df["strategy"] == strategy]
        summary_rows.append(
            {
                "strategy": strategy,
                "n_series": int(len(sub)),
                "n_train_observed": n_train_obs,
                "n_val_observed": n_val_obs,
                "median_improvement_pct": float(sub["improvement_pct"].median()),
                "mean_improvement_pct": float(sub["improvement_pct"].mean()),
                "n_beats_naive": int(sub["beats_naive"].sum()),
                "median_mae": float(sub["mae"].median()),
                "median_mape_pct": float(sub["mape_pct"].median()),
                "median_mase": float(sub["mase"].median()),
                "cv_median_mae_ratio_vs_naive": best_cv_scores[strategy],
                "selected_config": json.dumps(best_configs[strategy], sort_keys=True),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    # Tie-breaker order: highest median_improvement_pct, highest n_beats_naive, lowest median_mape_pct
    summary_sorted = summary_df.sort_values(
        ["median_improvement_pct", "n_beats_naive", "median_mape_pct"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    recommended_strategy = str(summary_sorted.loc[0, "strategy"])

    runtime_sec = float(time.perf_counter() - t_start)

    configs_dict: dict[str, object] = {
        "seed": SEED,
        "n_splits_cv": n_splits_cv,
        "n_train_observed_total": n_train_obs,
        "n_val_observed_total": n_val_obs,
        "recommended_strategy": recommended_strategy,
        "runtime_sec": round(runtime_sec, 2),
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "strategies": {
            "local_xgb": {
                "target": "y_diff",
                "n_models": 60,
                "features": list(LOCAL_XGB_FEATURES),
                "fixed_params": XGB_FIXED_PARAMS,
                "selected_params": best_configs["local_xgb"],
                "cv_median_mae_ratio_vs_naive": best_cv_scores["local_xgb"],
            },
            "global_xgb": {
                "target": "y_pct",
                "n_models": 1,
                "features": list(GLOBAL_FEATURES),
                "fixed_params": XGB_FIXED_PARAMS,
                "selected_params": best_configs["global_xgb"],
                "cv_median_mae_ratio_vs_naive": best_cv_scores["global_xgb"],
            },
            "per_commodity_xgb": {
                "target": "y_pct",
                "n_models": 10,
                "features": list(PER_COMMODITY_FEATURES),
                "fixed_params": XGB_FIXED_PARAMS,
                "selected_params": best_configs["per_commodity_xgb"],
                "cv_median_mae_ratio_vs_naive": best_cv_scores["per_commodity_xgb"],
            },
            "global_ridge": {
                "target": "y_pct",
                "n_models": 1,
                "scaler": "StandardScaler (fit strictly on train fold / full train_obs)",
                "features": list(GLOBAL_FEATURES),
                "selected_params": best_configs["global_ridge"],
                "cv_median_mae_ratio_vs_naive": best_cv_scores["global_ridge"],
            },
        },
    }

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison_val_df.to_csv(reports_dir / "model_comparison_val.csv", index=False)
    summary_df.to_csv(reports_dir / "model_comparison_summary.csv", index=False)
    tuning_df.to_csv(reports_dir / "tuning_results_stage3.csv", index=False)
    with open(reports_dir / "model_configs_stage3.json", "w", encoding="utf-8") as f:
        json.dump(configs_dict, f, ensure_ascii=False, indent=2)

    output_val_pred_path = Path(output_val_pred_path)
    output_val_pred_path.parent.mkdir(parents=True, exist_ok=True)
    val_pred_out = val_pred_table.copy()
    val_pred_out["target_date"] = pd.to_datetime(val_pred_out["target_date"]).dt.strftime("%Y-%m-%d")
    val_pred_out.to_csv(output_val_pred_path, index=False)

    return Stage3Result(
        comparison_val_df=comparison_val_df,
        summary_df=summary_df,
        tuning_df=tuning_df,
        val_predictions_df=val_pred_table,
        configs_dict=configs_dict,
        recommended_strategy=recommended_strategy,
        runtime_sec=runtime_sec,
    )
