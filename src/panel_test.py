"""Reusable module for Stage 4: one-time test evaluation of all pre-registered
strategies (including selective_hybrid) and publication-ready error/figure outputs.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.panel_data import COMMODITY_SLUGS, DEFAULT_PROCESSED_PATH, DEFAULT_REPORTS_DIR, JAVA_PROVINCES, VAL_END
from src.panel_features import (
    CATEGORICAL_COLUMNS,
    DEFAULT_FEATURES_OUTPUT_PATH,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    build_full_panel_features,
    load_or_build_panel,
)
from src.panel_models import (
    GLOBAL_FEATURES,
    LOCAL_XGB_FEATURES,
    PER_COMMODITY_FEATURES,
    SEED,
    XGB_FIXED_PARAMS,
    add_fixed_onehot_columns,
    compute_series_metrics,
    convert_target_pred_to_price,
)

PRIMARY_STRATEGY = "per_commodity_xgb"
HYBRID_COMMODITIES: tuple[str, ...] = (
    "cabai_merah",
    "cabai_rawit",
    "telur_ayam",
    "bawang_merah",
)
assert len(HYBRID_COMMODITIES) == 4

TEST_STRATEGIES: tuple[str, ...] = (
    "local_xgb",
    "global_xgb",
    "per_commodity_xgb",
    "global_ridge",
    "selective_hybrid",
    "naive",
)

EXPECTED_TRAIN_VAL_OBSERVED_ROWS = 70224
EXPECTED_SERIES = 60
EXPECTED_TEST_CALENDAR_PER_SERIES = 225

DEFAULT_FULL_FEATURES_PATH = DEFAULT_PROCESSED_PATH.parent / "panel_features_10x6_full.csv"
DEFAULT_TEST_PREDICTIONS_PATH = DEFAULT_PROCESSED_PATH.parent / "test_predictions_stage4.csv"
DEFAULT_STAGE3_CONFIG_PATH = DEFAULT_REPORTS_DIR / "model_configs_stage3.json"
DEFAULT_FIGURES_DIR = DEFAULT_REPORTS_DIR / "figures"

COMMODITY_DISPLAY_NAMES: dict[str, str] = {
    "beras": "Rice",
    "gula_pasir": "Granulated Sugar",
    "minyak_goreng": "Cooking Oil",
    "daging_sapi": "Beef",
    "daging_ayam": "Chicken Meat",
    "telur_ayam": "Chicken Eggs",
    "bawang_merah": "Shallots",
    "bawang_putih": "Garlic",
    "cabai_merah": "Red Chili",
    "cabai_rawit": "Bird's Eye Chili",
}


@dataclass(frozen=True)
class Stage4Result:
    comparison_test_df: pd.DataFrame
    summary_df: pd.DataFrame
    error_analysis_df: pd.DataFrame
    top10_errors_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    test_predictions_df: pd.DataFrame
    figure_paths: tuple[Path, Path, Path]
    n_train_val_observed: int
    n_test_observed: int
    n_test_observed_per_series: int
    runtime_sec: float


def load_and_validate_stage3_config(
    config_path: Path = DEFAULT_STAGE3_CONFIG_PATH,
) -> dict[str, object]:
    """Load pre-registered Stage 3 configs and strictly validate schemas."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Konfigurasi Tahap 3 tidak ditemukan: {config_path}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("recommended_strategy") != PRIMARY_STRATEGY:
        raise AssertionError(
            f"Strategi utama harus '{PRIMARY_STRATEGY}', ditemukan '{cfg.get('recommended_strategy')}'."
        )

    strats = cfg["strategies"]
    expected_specs = {
        "local_xgb": ("y_diff", list(LOCAL_XGB_FEATURES)),
        "global_xgb": ("y_pct", list(GLOBAL_FEATURES)),
        "per_commodity_xgb": ("y_pct", list(PER_COMMODITY_FEATURES)),
        "global_ridge": ("y_pct", list(GLOBAL_FEATURES)),
    }
    for s_name, (exp_target, exp_feats) in expected_specs.items():
        if s_name not in strats:
            raise AssertionError(f"Strategi '{s_name}' hilang di {config_path}")
        s_cfg = strats[s_name]
        if s_cfg["target"] != exp_target:
            raise AssertionError(f"Target '{s_name}' tidak sesuai ({s_cfg['target']} != {exp_target}).")
        if s_cfg["features"] != exp_feats:
            raise AssertionError(f"Daftar fitur '{s_name}' tidak sesuai dengan Stage 3.")
        if s_name != "global_ridge" and s_cfg.get("fixed_params") != XGB_FIXED_PARAMS:
            raise AssertionError(f"Fixed params '{s_name}' tidak sesuai dengan Stage 3.")

    return cfg


def build_and_verify_full_features(
    panel_path: Path = DEFAULT_PROCESSED_PATH,
    stage2_features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    output_full_path: Path = DEFAULT_FULL_FEATURES_PATH,
    validate_counts: bool = True,
) -> pd.DataFrame:
    """Build train+val+test feature table and assert train+val matches Stage 2 identically."""
    panel_df = load_or_build_panel(panel_path=panel_path, validate_panel=validate_counts)
    full_df = build_full_panel_features(panel_df=panel_df, validate_counts=validate_counts)

    # Assert train+validation rows in full_df are identical to Stage 2 output
    stage2_path = Path(stage2_features_path)
    if stage2_path.exists():
        s2_df = pd.read_csv(stage2_path)
        s2_df["feature_date"] = pd.to_datetime(s2_df["feature_date"])
        s2_df["target_date"] = pd.to_datetime(s2_df["target_date"])
        if s2_df["is_observed_target"].dtype == object:
            s2_df["is_observed_target"] = s2_df["is_observed_target"].map(
                {"True": True, "False": False, True: True, False: False}
            )
        s2_df["is_observed_target"] = s2_df["is_observed_target"].astype(bool)

        tv_full = full_df.loc[full_df["target_date"] <= VAL_END].reset_index(drop=True)
        cols = list(METADATA_COLUMNS) + list(CATEGORICAL_COLUMNS) + list(FEATURE_COLUMNS)
        pd.testing.assert_frame_equal(tv_full[cols], s2_df[cols], check_exact=False, rtol=1e-12, atol=1e-12)

    output_full_path = Path(output_full_path)
    output_full_path.parent.mkdir(parents=True, exist_ok=True)
    out = full_df.copy()
    out["feature_date"] = pd.to_datetime(out["feature_date"]).dt.strftime("%Y-%m-%d")
    out["target_date"] = pd.to_datetime(out["target_date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(output_full_path, index=False)

    return full_df


def apply_selective_hybrid(
    commodities: Iterable[str] | pd.Series,
    price_t: np.ndarray,
    pred_global_xgb: np.ndarray,
    hybrid_commodities: tuple[str, ...] = HYBRID_COMMODITIES,
) -> np.ndarray:
    """Apply pre-registered selective hybrid: global_xgb for 4 commodities, naive (price_t) for 6 others."""
    if tuple(hybrid_commodities) != HYBRID_COMMODITIES:
        raise AssertionError("Daftar komoditas selective_hybrid tidak boleh diubah dari pra-registrasi.")
    comm_arr = np.asarray(list(commodities))
    p_t = np.asarray(price_t, dtype=np.float64)
    p_g = np.asarray(pred_global_xgb, dtype=np.float64)
    mask = np.isin(comm_arr, hybrid_commodities)
    out = np.where(mask, p_g, p_t)

    # Verify exact equality with price_t for the other 6 commodities
    if not np.array_equal(out[~mask], p_t[~mask]):
        raise AssertionError("Prediksi hybrid untuk komoditas non-terdaftar harus identik dengan price_t.")
    return out


def _fit_and_predict_deterministic(
    strategy: str,
    train_val_obs: pd.DataFrame,
    test_df: pd.DataFrame,
    strategy_cfg: dict[str, object],
) -> tuple[np.ndarray, pd.DataFrame | None]:
    """Fit strategy once on train+validation observed with n_jobs=1 and predict on test_df."""
    if (pd.to_datetime(train_val_obs["target_date"]) > VAL_END).any():
        raise AssertionError("Kebocoran data: ditemukan baris latih dengan target_date > 2025-07-02.")
    if not train_val_obs["is_observed_target"].all():
        raise AssertionError("Baris latih wajib memiliki is_observed_target=True.")
    if (pd.to_datetime(test_df["target_date"]) <= VAL_END).any():
        raise AssertionError("Baris test wajib memiliki target_date > 2025-07-02.")

    sel_params = dict(strategy_cfg["selected_params"])  # type: ignore[arg-type]

    if strategy == "local_xgb":
        preds = np.empty(len(test_df), dtype=np.float64)
        preds.fill(np.nan)
        te_groups = {k: idx for k, idx in test_df.groupby(["commodity", "province"], sort=False).groups.items()}
        for key, tr_grp in train_val_obs.groupby(["commodity", "province"], sort=False):
            if key not in te_groups:
                continue
            te_idx = te_groups[key]
            te_grp = test_df.loc[te_idx]
            X_tr = tr_grp[list(LOCAL_XGB_FEATURES)].to_numpy(dtype=np.float64)
            y_tr = tr_grp["y_diff"].to_numpy(dtype=np.float64)
            X_te = te_grp[list(LOCAL_XGB_FEATURES)].to_numpy(dtype=np.float64)
            mdl = XGBRegressor(**XGB_FIXED_PARAMS, **sel_params, n_jobs=1)
            mdl.fit(X_tr, y_tr)
            preds[test_df.index.get_indexer(te_idx)] = convert_target_pred_to_price(
                te_grp["price_t"].to_numpy(), mdl.predict(X_te), "y_diff"
            )
        if np.isnan(preds).any():
            raise AssertionError("Ada baris test local_xgb yang tidak terprediksi.")
        return preds, None

    if strategy == "global_xgb":
        X_tr = train_val_obs[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        y_tr = train_val_obs["y_pct"].to_numpy(dtype=np.float64)
        X_te = test_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        mdl = XGBRegressor(**XGB_FIXED_PARAMS, **sel_params, n_jobs=1)
        mdl.fit(X_tr, y_tr)
        preds = convert_target_pred_to_price(test_df["price_t"].to_numpy(), mdl.predict(X_te), "y_pct")

        # Extract gain feature importance cleanly
        booster_gain = mdl.get_booster().get_score(importance_type="gain")
        imp_rows = []
        for idx, feat_name in enumerate(GLOBAL_FEATURES):
            gain_val = float(booster_gain.get(f"f{idx}", 0.0))
            imp_rows.append({"feature": feat_name, "gain": gain_val})
        imp_df = pd.DataFrame(imp_rows).sort_values("gain", ascending=False).reset_index(drop=True)
        total_gain = float(imp_df["gain"].sum())
        imp_df["gain_share_pct"] = (imp_df["gain"] / total_gain * 100.0) if total_gain > 0 else 0.0
        return preds, imp_df

    if strategy == "per_commodity_xgb":
        preds = np.empty(len(test_df), dtype=np.float64)
        preds.fill(np.nan)
        te_groups = {k: idx for k, idx in test_df.groupby("commodity", sort=False).groups.items()}
        for comm, tr_grp in train_val_obs.groupby("commodity", sort=False):
            if comm not in te_groups:
                continue
            te_idx = te_groups[comm]
            te_grp = test_df.loc[te_idx]
            X_tr = tr_grp[list(PER_COMMODITY_FEATURES)].to_numpy(dtype=np.float64)
            y_tr = tr_grp["y_pct"].to_numpy(dtype=np.float64)
            X_te = te_grp[list(PER_COMMODITY_FEATURES)].to_numpy(dtype=np.float64)
            mdl = XGBRegressor(**XGB_FIXED_PARAMS, **sel_params, n_jobs=1)
            mdl.fit(X_tr, y_tr)
            preds[test_df.index.get_indexer(te_idx)] = convert_target_pred_to_price(
                te_grp["price_t"].to_numpy(), mdl.predict(X_te), "y_pct"
            )
        if np.isnan(preds).any():
            raise AssertionError("Ada baris test per_commodity_xgb yang tidak terprediksi.")
        return preds, None

    if strategy == "global_ridge":
        X_tr = train_val_obs[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        y_tr = train_val_obs["y_pct"].to_numpy(dtype=np.float64)
        X_te = test_df[list(GLOBAL_FEATURES)].to_numpy(dtype=np.float64)
        scaler = StandardScaler().fit(X_tr)
        mdl = Ridge(alpha=float(sel_params["alpha"]), random_state=SEED)
        mdl.fit(scaler.transform(X_tr), y_tr)
        preds = convert_target_pred_to_price(
            test_df["price_t"].to_numpy(), mdl.predict(scaler.transform(X_te)), "y_pct"
        )
        return preds, None

    raise ValueError(f"Unknown strategy: {strategy}")


def _plot_heatmap(
    comparison_df: pd.DataFrame,
    strategy: str,
    title: str,
    out_path: Path,
) -> Path:
    sub = comparison_df.loc[comparison_df["strategy"] == strategy]
    piv = sub.pivot(index="commodity", columns="province", values="improvement_pct")
    piv = piv.reindex(index=list(COMMODITY_SLUGS), columns=list(JAVA_PROVINCES))
    row_labels = [COMMODITY_DISPLAY_NAMES[c] for c in piv.index]
    col_labels = list(piv.columns)

    vals = piv.to_numpy(dtype=np.float64)
    vmax = max(abs(float(np.nanmin(vals))), abs(float(np.nanmax(vals))), 1.0)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=300)
    im = ax.imshow(vals, cmap="RdBu", norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            txt_color = "white" if abs(v) > 0.55 * vmax else "black"
            ax.text(j, i, f"{v:+.2f}%", ha="center", va="center", color=txt_color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("MAE Improvement vs. Naive (%)", fontsize=9)
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("Province", fontsize=9.5)
    ax.set_ylabel("Commodity", fontsize=9.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_median_bar_by_commodity(
    comparison_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    strategies = ("per_commodity_xgb", "global_xgb", "selective_hybrid")
    labels = {
        "per_commodity_xgb": "Per-Commodity XGBoost",
        "global_xgb": "Global XGBoost",
        "selective_hybrid": "Selective Hybrid",
    }
    colors = {
        "per_commodity_xgb": "#2b6cb0",
        "global_xgb": "#ed8936",
        "selective_hybrid": "#2f855a",
    }

    sub = comparison_df.loc[comparison_df["strategy"].isin(strategies)]
    med = sub.groupby(["commodity", "strategy"])["improvement_pct"].median().unstack()
    med = med.reindex(index=list(COMMODITY_SLUGS))

    x = np.arange(len(med.index))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    for idx, s in enumerate(strategies):
        offset = (idx - 1) * w
        ax.bar(x + offset, med[s].to_numpy(dtype=np.float64), width=w, label=labels[s], color=colors[s])

    ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([COMMODITY_DISPLAY_NAMES[c] for c in med.index], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Median MAE Improvement vs. Naive (%)", fontsize=9.5)
    ax.set_xlabel("Commodity", fontsize=9.5)
    ax.set_title("Test Set Median MAE Improvement vs. Naive Across Commodities", fontsize=11)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def run_stage4(
    panel_path: Path = DEFAULT_PROCESSED_PATH,
    stage2_features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    full_features_path: Path = DEFAULT_FULL_FEATURES_PATH,
    stage3_config_path: Path = DEFAULT_STAGE3_CONFIG_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    output_test_pred_path: Path = DEFAULT_TEST_PREDICTIONS_PATH,
    validate_counts: bool = True,
) -> Stage4Result:
    """Run one-time Stage 4 test evaluation for all pre-registered strategies."""
    t_start = time.perf_counter()
    cfg = load_and_validate_stage3_config(stage3_config_path)

    full_df = build_and_verify_full_features(
        panel_path=panel_path,
        stage2_features_path=stage2_features_path,
        output_full_path=full_features_path,
        validate_counts=validate_counts,
    )
    full_df["y_pct"] = full_df["y_diff"] / full_df["price_t"]
    full_df = add_fixed_onehot_columns(full_df)

    train_obs = full_df.loc[(full_df["split"] == "train") & (full_df["is_observed_target"])].copy()
    train_val_obs = full_df.loc[
        (full_df["target_date"] <= VAL_END) & (full_df["is_observed_target"])
    ].copy().reset_index(drop=True)
    test_all = full_df.loc[full_df["split"] == "test"].copy().reset_index(drop=True)

    n_train_val_obs = int(len(train_val_obs))
    if validate_counts and n_train_val_obs != EXPECTED_TRAIN_VAL_OBSERVED_ROWS:
        raise AssertionError(
            f"Jumlah baris train+validation observed harus {EXPECTED_TRAIN_VAL_OBSERVED_ROWS}, "
            f"ditemukan {n_train_val_obs}."
        )

    # Train naive MAE per series (same MASE denominator as Stage 3)
    train_naive_mae_map = (
        train_obs.groupby(["commodity", "province"], sort=False)["y_diff"]
        .apply(lambda s: float(s.abs().mean()))
        .to_dict()
    )

    test_pred_table = test_all[
        [
            "commodity",
            "province",
            "target_date",
            "is_observed_target",
            "y_price",
            "price_t",
            "dekat_hari_raya_target",
        ]
    ].copy()
    test_pred_table["pred_naive"] = test_pred_table["price_t"].to_numpy(dtype=np.float64)

    global_imp_df: pd.DataFrame | None = None
    for strat in ("local_xgb", "global_xgb", "per_commodity_xgb", "global_ridge"):
        preds, imp_df = _fit_and_predict_deterministic(
            strategy=strat,
            train_val_obs=train_val_obs,
            test_df=test_all,
            strategy_cfg=cfg["strategies"][strat],  # type: ignore[index]
        )
        if np.isnan(preds).any():
            raise AssertionError(f"Ditemukan NaN pada prediksi test untuk {strat}.")
        test_pred_table[f"pred_{strat}"] = preds
        if imp_df is not None:
            global_imp_df = imp_df

    assert global_imp_df is not None
    test_pred_table["pred_selective_hybrid"] = apply_selective_hybrid(
        commodities=test_pred_table["commodity"],
        price_t=test_pred_table["price_t"].to_numpy(),
        pred_global_xgb=test_pred_table["pred_global_xgb"].to_numpy(),
        hybrid_commodities=HYBRID_COMMODITIES,
    )

    # Evaluate ONLY on test observed rows
    test_obs = test_pred_table.loc[test_pred_table["is_observed_target"]].copy()
    test_obs["y_diff"] = test_obs["y_price"] - test_obs["price_t"]
    n_test_obs = int(len(test_obs))
    obs_per_series_counts = test_obs.groupby(["commodity", "province"], sort=False).size().unique()
    n_test_obs_per_series = int(obs_per_series_counts[0]) if len(obs_per_series_counts) == 1 else -1

    comp_rows: list[dict[str, object]] = []
    for strat in TEST_STRATEGIES:
        pcol = f"pred_{strat}"
        for (comm, prov), grp in test_obs.groupby(["commodity", "province"], sort=False):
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
                    "strategy": strat,
                    "n_test_observed": int(len(grp)),
                    **m,
                }
            )

    comparison_test_df = pd.DataFrame(comp_rows)
    if validate_counts and len(comparison_test_df) != EXPECTED_SERIES * len(TEST_STRATEGIES):
        raise AssertionError(
            f"model_comparison_test.csv harus {EXPECTED_SERIES * len(TEST_STRATEGIES)} baris, "
            f"ditemukan {len(comparison_test_df)}."
        )

    summary_rows: list[dict[str, object]] = []
    for strat in TEST_STRATEGIES:
        sub = comparison_test_df.loc[comparison_test_df["strategy"] == strat]
        summary_rows.append(
            {
                "strategy": strat,
                "n_series": int(len(sub)),
                "n_train_val_observed": n_train_val_obs,
                "n_test_observed": n_test_obs,
                "median_improvement_pct": float(sub["improvement_pct"].median()),
                "mean_improvement_pct": float(sub["improvement_pct"].mean()),
                "n_beats_naive": int(sub["beats_naive"].sum()),
                "median_mae": float(sub["mae"].median()),
                "median_mape_pct": float(sub["mape_pct"].median()),
                "median_mase": float(sub["mase"].median()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Error analysis for primary (per_commodity_xgb), selective_hybrid, and naive reference
    err_rows: list[dict[str, object]] = []
    subsets = [
        ("dekat_hari_raya_target == 1", test_obs["dekat_hari_raya_target"] == 1),
        ("dekat_hari_raya_target == 0", test_obs["dekat_hari_raya_target"] == 0),
        ("price_changed (y_diff != 0)", test_obs["y_diff"] != 0),
        ("price_unchanged (y_diff == 0)", test_obs["y_diff"] == 0),
    ]
    for strat in (PRIMARY_STRATEGY, "selective_hybrid", "naive"):
        pcol = f"pred_{strat}"
        for cond_name, mask in subsets:
            g = test_obs.loc[mask]
            abs_e = (g["y_price"] - g[pcol]).abs()
            pct_e = (abs_e / g["y_price"]) * 100.0
            err_rows.append(
                {
                    "strategy": strat,
                    "condition": cond_name,
                    "n_rows": int(len(g)),
                    "mae": float(abs_e.mean()),
                    "median_abs_error": float(abs_e.median()),
                    "mape_pct": float(pct_e.mean()),
                }
            )
    error_analysis_df = pd.DataFrame(err_rows)

    # Top-10 largest absolute errors for primary strategy (per_commodity_xgb)
    top10_df = test_obs.assign(
        abs_error=(test_obs["y_price"] - test_obs[f"pred_{PRIMARY_STRATEGY}"]).abs()
    ).nlargest(10, "abs_error")[
        ["commodity", "province", "target_date", "y_price", f"pred_{PRIMARY_STRATEGY}", "abs_error"]
    ].rename(columns={f"pred_{PRIMARY_STRATEGY}": "y_pred"}).reset_index(drop=True)

    # Save reports and predictions
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison_test_df.to_csv(reports_dir / "model_comparison_test.csv", index=False)
    summary_df.to_csv(reports_dir / "model_comparison_test_summary.csv", index=False)
    error_analysis_df.to_csv(reports_dir / "error_analysis_stage4.csv", index=False)
    global_imp_df.to_csv(reports_dir / "global_feature_importance_stage4.csv", index=False)

    output_test_pred_path = Path(output_test_pred_path)
    output_test_pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_out = test_pred_table.copy()
    pred_out["target_date"] = pd.to_datetime(pred_out["target_date"]).dt.strftime("%Y-%m-%d")
    pred_out.to_csv(output_test_pred_path, index=False)

    # Generate 3 publication-ready figures (300 dpi, English labels)
    figures_dir = Path(figures_dir)
    f1 = _plot_heatmap(
        comparison_test_df,
        strategy=PRIMARY_STRATEGY,
        title="Test Set MAE Improvement vs. Naive (%) — Per-Commodity XGBoost",
        out_path=figures_dir / "fig_heatmap_improvement_per_commodity.png",
    )
    f2 = _plot_heatmap(
        comparison_test_df,
        strategy="selective_hybrid",
        title="Test Set MAE Improvement vs. Naive (%) — Selective Hybrid",
        out_path=figures_dir / "fig_heatmap_improvement_hybrid.png",
    )
    f3 = _plot_median_bar_by_commodity(
        comparison_test_df,
        out_path=figures_dir / "fig_median_improvement_by_commodity.png",
    )

    runtime_sec = float(time.perf_counter() - t_start)
    return Stage4Result(
        comparison_test_df=comparison_test_df,
        summary_df=summary_df,
        error_analysis_df=error_analysis_df,
        top10_errors_df=top10_df,
        feature_importance_df=global_imp_df,
        test_predictions_df=test_pred_table,
        figure_paths=(f1, f2, f3),
        n_train_val_observed=n_train_val_obs,
        n_test_observed=n_test_obs,
        n_test_observed_per_series=n_test_obs_per_series,
        runtime_sec=runtime_sec,
    )
