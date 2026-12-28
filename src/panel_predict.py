"""Stage 9: usable H+1 prediction system for the 10x6 panel.

Trains the two Stage 7 leaders as a deployable system and serves next-day
predictions for all 60 commodity-province series:

- ``calibrated_hard``: isotonic-calibrated P(price changes), hard gate at
  0.65, base Stage 3 ``global_xgb`` regressor (primary model; only variant
  that met the Stage 7 pre-registered success criteria).
- ``weighted_hard``: raw P(price changes), hard gate at 0.85, regressor
  trained with sample_weight=2 on changed rows (secondary model; best mean
  validation improvement in Stage 7).

Training pool is train+validation observed rows only
(``target_date <= 2025-07-02``). The locked test period is deliberately NOT
used for training, so the Stage 4 one-time test claims stay uncontaminated
and Stage 6-8 validation claims remain the honest evidence base. Isotonic
calibration and per-commodity split-conformal quantiles (80%/90%) come from
chronological 3-fold out-of-fold predictions inside the training pool.

Model binaries are local artifacts under ``data/processed/models_stage9/``
(gitignored); they are never committed.
"""

from __future__ import annotations

import json
import pickle
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.panel_conformal import (
    CALIBRATED_THRESHOLD,
    LEVELS,
    WEIGHTED_CHANGED_WEIGHT,
    WEIGHTED_THRESHOLD,
    conformal_quantile,
    make_interval,
)
from src.panel_data import (
    COMMODITY_SLUGS,
    DATE_COL,
    DEFAULT_RAW_DIR,
    DEFAULT_REPORTS_DIR,
    JAVA_PROVINCES,
    VAL_END,
    expected_filename,
)
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH, _build_features_core
from src.panel_models import GLOBAL_FEATURES, SEED, add_fixed_onehot_columns, make_date_cv_folds
from src.panel_stage7 import (
    CLASSIFIER_PARAMS,
    _fit_regressor_weighted,
    calibrate,
    fit_isotonic_calibrator,
)
from src.panel_two_stage import (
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

MODELS: tuple[str, ...] = ("calibrated_hard", "weighted_hard")
PRIMARY_MODEL = "calibrated_hard"
TRAINING_CUTOFF = VAL_END  # 2025-07-02; test period never used for training
MIN_HISTORY_DAYS = 40  # Stage 2 warm-up needs 31 daily changes; keep margin
DEFAULT_MODEL_DIR = DEFAULT_FEATURES_OUTPUT_PATH.parent / "models_stage9"
DEFAULT_WARNING_THRESHOLD_PCT = 2.0


@dataclass
class TrainedSystem:
    """Fitted Stage 9 system: classifier + calibrator + two regressors."""

    classifier: object
    isotonic: object
    regressor_base: object
    regressor_weighted: object
    # quantiles[model][commodity][str(level)] = conformal q (fraction of price_t)
    quantiles: dict[str, dict[str, dict[str, float]]]
    metadata: dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Input validation (data-quality gate before any inference)
# --------------------------------------------------------------------------

def validate_panel_input(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Validate a long-format price panel; return a cleaned sorted copy.

    Required columns: date, commodity, province, price. ``is_observed`` is
    optional (defaults True). Hard requirements: exactly the 60 expected
    series, continuous daily dates per series, identical last date across
    all series, at least MIN_HISTORY_DAYS of history, no NaN, price > 0.
    """
    required = ["date", "commodity", "province", "price"]
    missing = [c for c in required if c not in panel_df.columns]
    if missing:
        raise ValueError(f"Kolom panel wajib hilang: {missing}. Wajib: {required}.")
    df = panel_df.copy()
    if "is_observed" not in df.columns:
        df["is_observed"] = True
    df = df[required + ["is_observed"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise").dt.normalize()
    df["price"] = pd.to_numeric(df["price"], errors="raise").astype(float)
    if df["is_observed"].dtype == object:
        df["is_observed"] = df["is_observed"].map(
            {"True": True, "False": False, True: True, False: False}
        )
    df["is_observed"] = df["is_observed"].astype(bool)

    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Panel mengandung nilai kosong (NaN) pada kolom: {bad}.")
    if (df["price"] <= 0).any():
        raise ValueError("Panel mengandung harga <= 0; harga harus positif (Rp/kg).")
    if df.duplicated(subset=["date", "commodity", "province"]).any():
        raise ValueError("Panel mengandung baris duplikat (date, commodity, province).")

    expected = {(c, p) for c in COMMODITY_SLUGS for p in JAVA_PROVINCES}
    found = set(map(tuple, df[["commodity", "province"]].drop_duplicates().to_numpy()))
    if found != expected:
        raise ValueError(
            f"Panel harus tepat 60 deret (10 komoditas x 6 provinsi Jawa). "
            f"Hilang: {sorted(expected - found)}; tidak dikenal: {sorted(found - expected)}."
        )

    last_dates = df.groupby(["commodity", "province"])["date"].max()
    if last_dates.nunique() != 1:
        raise ValueError(
            "Tanggal terakhir tidak konsisten antar-deret: "
            + ", ".join(
                f"{c}-{p}={d.date()}" for (c, p), d in last_dates.items()
                if d != last_dates.max()
            )
            + f" (maksimum {last_dates.max().date()}). Samakan tanggal basis semua deret."
        )
    for (commodity, province), grp in df.groupby(["commodity", "province"]):
        dates = grp["date"].sort_values()
        if len(dates) < MIN_HISTORY_DAYS:
            raise ValueError(
                f"Deret {commodity}-{province} hanya {len(dates)} hari; "
                f"butuh minimal {MIN_HISTORY_DAYS} hari riwayat untuk fitur Tahap 2."
            )
        gaps = dates.diff().dropna().dt.days
        if not (gaps == 1).all():
            raise ValueError(
                f"Deret {commodity}-{province} tidak kontinu harian "
                f"(ada celah tanggal). Lengkapi kalender harian (forward-fill dari masa lalu) dulu."
            )
    return df.sort_values(["commodity", "province", "date"]).reset_index(drop=True)


def load_raw_dir(input_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Load the 10 per-commodity raw CSVs from a directory into a long panel.

    Accepts either the directory that directly contains
    ``final_komoditas_tradisional_<komoditas>_2022_2026.csv`` files or any
    parent directory containing them nested (searched recursively).
    Forward-fill is strictly within each series from the past, mirroring
    Stage 1; ``is_observed`` marks source dates.
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Direktori input tidak ditemukan: {input_dir}")
    parts: list[pd.DataFrame] = []
    for commodity in COMMODITY_SLUGS:
        name = expected_filename(commodity)
        direct = input_dir / name
        candidates = [direct] if direct.exists() else sorted(input_dir.rglob(name))
        if not candidates:
            raise FileNotFoundError(
                f"File {name} tidak ditemukan di {input_dir} (dicari rekursif)."
            )
        src = pd.read_csv(candidates[0])
        required = [DATE_COL, *JAVA_PROVINCES]
        missing = [c for c in required if c not in src.columns]
        if missing:
            raise ValueError(f"Kolom wajib hilang pada {candidates[0]}: {missing}")
        src = src[required].copy()
        src[DATE_COL] = pd.to_datetime(src[DATE_COL], errors="raise").dt.normalize()
        if src[DATE_COL].duplicated().any():
            raise ValueError(f"Tanggal duplikat pada {candidates[0]}.")
        src = src.sort_values(DATE_COL).reset_index(drop=True)
        calendar = pd.date_range(src[DATE_COL].min(), src[DATE_COL].max(), freq="D")
        indexed = src.set_index(DATE_COL)
        for province in JAVA_PROVINCES:
            vals = pd.to_numeric(indexed[province], errors="raise")
            if vals.isna().any() or (vals <= 0).any():
                raise ValueError(
                    f"Nilai kosong/<=0 pada {commodity}-{province} di {candidates[0]}."
                )
            observed = calendar.isin(vals.index)
            filled = vals.reindex(calendar).ffill()
            if filled.isna().any():
                raise ValueError(
                    f"NaN setelah forward-fill pada {commodity}-{province}; "
                    "tanggal awal deret harus teramati."
                )
            parts.append(
                pd.DataFrame(
                    {
                        "date": calendar,
                        "commodity": commodity,
                        "province": province,
                        "price": filled.to_numpy(dtype=float),
                        "is_observed": observed.astype(bool),
                    }
                )
            )
    return validate_panel_input(pd.concat(parts, ignore_index=True))


def load_panel_csv(path: Path) -> pd.DataFrame:
    """Load a long-format panel CSV (date, commodity, province, price[, is_observed])."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File panel tidak ditemukan: {path}")
    return validate_panel_input(pd.read_csv(path))


# --------------------------------------------------------------------------
# Inference features (exact Stage 2 pipeline)
# --------------------------------------------------------------------------

def build_inference_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Build Stage 2 features for the last panel date, targeting last_date+1.

    A dummy next-day row (price = last price, not observed) is appended per
    series so the shared Stage 2 core emits the feature row for the final
    real date; the dummy target itself is discarded and never used.
    """
    panel = validate_panel_input(panel_df)
    last_date = panel["date"].max()
    dummy = panel.loc[panel["date"] == last_date].copy()
    dummy["date"] = last_date + pd.Timedelta(days=1)
    dummy["is_observed"] = False
    extended = pd.concat([panel, dummy], ignore_index=True)
    features, _ = _build_features_core(
        panel_df=extended, max_target_date=last_date + pd.Timedelta(days=1)
    )
    rows = features.loc[features["feature_date"] == last_date].copy()
    if len(rows) != 60:
        raise AssertionError(f"Fitur inferensi harus 60 baris, ditemukan {len(rows)}.")
    rows = add_fixed_onehot_columns(rows)
    if rows[list(GLOBAL_FEATURES)].isna().any().any():
        raise AssertionError("Fitur inferensi mengandung NaN.")
    return rows.reset_index(drop=True)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def _oof_predictions(
    pool_obs: pd.DataFrame, regressor_params: dict[str, object], n_splits_cv: int = 3
) -> pd.DataFrame:
    """Chronological-CV out-of-fold predictions inside the training pool."""
    folds = make_date_cv_folds(pool_obs, n_splits=n_splits_cv)
    oof_parts: list[pd.DataFrame] = []
    for tr_dates, va_dates in folds:
        tr = pool_obs.loc[pool_obs["target_date"].isin(tr_dates)]
        va = pool_obs.loc[pool_obs["target_date"].isin(va_dates)].copy()
        clf, _ = _fit_classifier(tr, CLASSIFIER_PARAMS)
        reg_base = _fit_regressor(tr, regressor_params)
        reg_weighted = _fit_regressor_weighted(
            tr, regressor_params, WEIGHTED_CHANGED_WEIGHT
        )
        va["prob_raw"] = _predict_prob(clf, va)
        va["pred_base"] = _predict_price(reg_base, va)
        va["pred_weighted"] = _predict_price(reg_weighted, va)
        oof_parts.append(va)
    return pd.concat(oof_parts, ignore_index=True)


def train_system(
    features_df: pd.DataFrame,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    cutoff: pd.Timestamp = TRAINING_CUTOFF,
    n_splits_cv: int = 3,
) -> TrainedSystem:
    """Fit the Stage 9 system on observed rows with target_date <= cutoff.

    ``cutoff`` defaults to 2025-07-02 (end of validation). The monitoring
    simulation passes an earlier cutoff so its evaluation window stays
    genuinely out-of-sample.
    """
    df = features_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    if "y_pct" not in df.columns:
        df["y_pct"] = df["y_diff"] / df["price_t"]
    pool = df.loc[(df["target_date"] <= cutoff) & (df["is_observed_target"])].copy()
    if pool.empty:
        raise ValueError(f"Tidak ada baris observed dengan target_date <= {cutoff.date()}.")
    if pool["target_date"].max() > TRAINING_CUTOFF:
        raise AssertionError("Pool training melewati cutoff 2025-07-02 (periode test).")

    regressor_params = _global_regressor_params(Path(reports_dir))
    oof = _oof_predictions(pool, regressor_params, n_splits_cv=n_splits_cv)
    isotonic = fit_isotonic_calibrator(
        oof["prob_raw"].to_numpy(), change_label(oof["y_diff"].to_numpy())
    )
    oof["prob_calibrated"] = calibrate(isotonic, oof["prob_raw"].to_numpy())
    pred_cal, _ = apply_gate(
        oof["prob_calibrated"].to_numpy(), oof["pred_base"].to_numpy(),
        oof["price_t"].to_numpy(), CALIBRATED_THRESHOLD,
    )
    pred_w, _ = apply_gate(
        oof["prob_raw"].to_numpy(), oof["pred_weighted"].to_numpy(),
        oof["price_t"].to_numpy(), WEIGHTED_THRESHOLD,
    )
    oof["pred_calibrated_hard"] = pred_cal
    oof["pred_weighted_hard"] = pred_w

    quantiles: dict[str, dict[str, dict[str, float]]] = {}
    for model in MODELS:
        scores = (
            np.abs(oof["y_price"].to_numpy() - oof[f"pred_{model}"].to_numpy())
            / oof["price_t"].to_numpy()
        )
        oof[f"score_{model}"] = scores
        quantiles[model] = {}
        for commodity in COMMODITY_SLUGS:
            mask = (oof["commodity"] == commodity).to_numpy()
            quantiles[model][commodity] = {
                str(level): conformal_quantile(scores[mask], level) for level in LEVELS
            }

    classifier, scale_pos_weight = _fit_classifier(pool, CLASSIFIER_PARAMS)
    regressor_base = _fit_regressor(pool, regressor_params)
    regressor_weighted = _fit_regressor_weighted(
        pool, regressor_params, WEIGHTED_CHANGED_WEIGHT
    )
    metadata: dict[str, object] = {
        "stage": 9,
        "system": "panel_10x6_h1_prediction",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_pool": "train+validation observed" if cutoff == TRAINING_CUTOFF else f"observed target_date <= {cutoff.date()}",
        "training_cutoff_target_date": str(cutoff.date()),
        "test_period_used_for_training": False,
        "test_period_note": (
            "Periode test (2025-07-03 s.d. 2026-02-12) sengaja TIDAK dipakai "
            "training agar klaim test satu kali Tahap 4 tidak terkontaminasi; "
            "bukti performa model dua tahap tetap sebatas validation Tahap 6-8."
        ),
        "n_training_rows_observed": int(len(pool)),
        "n_oof_rows": int(len(oof)),
        "primary_model": PRIMARY_MODEL,
        "models": {
            "calibrated_hard": {
                "threshold_calibrated_prob": CALIBRATED_THRESHOLD,
                "regressor": "global_xgb Stage 3 config, all pool observed",
                "validation_stage7": {"mean_improvement_pct": 1.86, "n_beats_naive": 31},
            },
            "weighted_hard": {
                "threshold_raw_prob": WEIGHTED_THRESHOLD,
                "changed_row_weight": WEIGHTED_CHANGED_WEIGHT,
                "regressor": "global_xgb Stage 3 config, weighted changed rows",
                "validation_stage7": {"mean_improvement_pct": 2.09, "n_beats_naive": 24},
            },
        },
        "classifier_params": {**CLASSIFIER_PARAMS, "scale_pos_weight": scale_pos_weight},
        "regressor_params": regressor_params,
        "features": list(GLOBAL_FEATURES),
        "conformal": {
            "method": "split conformal per commodity, finite-sample quantile",
            "score": "|y_price - pred| / price_t",
            "calibration_source": "chronological 3-fold OOF residuals inside training pool",
            "levels": list(LEVELS),
            "quantiles_fraction_of_price_t": quantiles,
        },
        "seed": SEED,
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    return TrainedSystem(
        classifier=classifier,
        isotonic=isotonic,
        regressor_base=regressor_base,
        regressor_weighted=regressor_weighted,
        quantiles=quantiles,
        metadata=metadata,
    )


def save_system(system: TrainedSystem, model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Persist system pickle + metadata JSON (gitignored local artifacts)."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "system.pkl", "wb") as f:
        pickle.dump(system, f)
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(system.metadata, f, indent=2, ensure_ascii=False, default=str)
    return model_dir


def load_system(model_dir: Path = DEFAULT_MODEL_DIR) -> TrainedSystem:
    model_dir = Path(model_dir)
    pkl = model_dir / "system.pkl"
    if not pkl.exists():
        raise FileNotFoundError(
            f"Model Tahap 9 belum dilatih ({pkl} tidak ada). "
            "Jalankan: python scripts/run_panel_stage9.py"
        )
    with open(pkl, "rb") as f:
        system = pickle.load(f)
    if not isinstance(system, TrainedSystem):
        raise ValueError(f"Artefak {pkl} bukan TrainedSystem Tahap 9.")
    return system


def train_and_save_final(
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> TrainedSystem:
    """Train on train+validation observed (cutoff 2025-07-02) and persist."""
    df = load_stage6_input(features_path=features_path)
    assert_no_test_rows(df)
    system = train_system(df, reports_dir=reports_dir, cutoff=TRAINING_CUTOFF)
    save_system(system, model_dir=model_dir)
    return system


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------

def predict_feature_rows(
    system: TrainedSystem, rows: pd.DataFrame, model: str = PRIMARY_MODEL
) -> pd.DataFrame:
    """Predict H+1 for prepared Stage 2 feature rows (one row per series)."""
    if model not in MODELS:
        raise ValueError(f"Model tidak dikenal: {model}. Pilihan: {MODELS}")
    prob_raw = _predict_prob(system.classifier, rows)
    prob_cal = calibrate(system.isotonic, prob_raw)
    if model == "calibrated_hard":
        reg_pred = _predict_price(system.regressor_base, rows)
        pred, active = apply_gate(
            prob_cal, reg_pred, rows["price_t"].to_numpy(), CALIBRATED_THRESHOLD
        )
    else:
        reg_pred = _predict_price(system.regressor_weighted, rows)
        pred, active = apply_gate(
            prob_raw, reg_pred, rows["price_t"].to_numpy(), WEIGHTED_THRESHOLD
        )
    price_t = rows["price_t"].to_numpy(dtype=np.float64)
    out = pd.DataFrame(
        {
            "base_date": pd.to_datetime(rows["feature_date"]).dt.date.astype(str),
            "target_date": pd.to_datetime(rows["target_date"]).dt.date.astype(str),
            "commodity": rows["commodity"].to_numpy(),
            "province": rows["province"].to_numpy(),
            "price_t": price_t,
            "prob_change_raw": prob_raw,
            "prob_change_calibrated": prob_cal,
            "gate_active": active,
            "pred_price": pred,
            "pred_change_pct": (pred - price_t) / price_t * 100.0,
            "model": model,
        }
    )
    for level in LEVELS:
        q = out["commodity"].map(
            lambda c: system.quantiles[model][c][str(level)]
        ).to_numpy(dtype=np.float64)
        lower, upper = make_interval(pred, price_t, q)
        tag = int(level * 100)
        out[f"lower_{tag}"] = lower
        out[f"upper_{tag}"] = upper
    return out


def add_early_warning(
    pred_df: pd.DataFrame, threshold_pct: float = DEFAULT_WARNING_THRESHOLD_PCT
) -> pd.DataFrame:
    """Flag series where the gate is active and predicted rise exceeds threshold."""
    out = pred_df.copy()
    out["early_warning"] = out["gate_active"] & (
        out["pred_change_pct"] > float(threshold_pct)
    )
    out["warning_threshold_pct"] = float(threshold_pct)
    return out


def predict_next_day(
    system: TrainedSystem,
    panel_df: pd.DataFrame,
    model: str = PRIMARY_MODEL,
    warning_threshold_pct: float = DEFAULT_WARNING_THRESHOLD_PCT,
) -> pd.DataFrame:
    """Full inference: validated panel -> 60 H+1 predictions with intervals."""
    rows = build_inference_features(panel_df)
    pred = predict_feature_rows(system, rows, model=model)
    pred = add_early_warning(pred, threshold_pct=warning_threshold_pct)
    order = {c: i for i, c in enumerate(COMMODITY_SLUGS)}
    pred["_o"] = pred["commodity"].map(order)
    return (
        pred.sort_values(["_o", "province"]).drop(columns="_o").reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# Walk-forward monitoring simulation
# --------------------------------------------------------------------------

def monitoring_evaluation(
    features_df: pd.DataFrame,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    window_days: int = 90,
    cutoff: pd.Timestamp = TRAINING_CUTOFF,
) -> pd.DataFrame:
    """Simulate drift monitoring on the last ``window_days`` before cutoff.

    Honest walk-forward flavour: a monitoring system is trained only on
    observed rows strictly before the window, then evaluated on observed
    targets inside the window. Per series and model, MAE is compared with
    naive; ``drift_flag`` marks series where the model loses to naive.
    This is a simulation on historical validation data, not live monitoring.
    """
    df = features_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    if "y_pct" not in df.columns:
        df["y_pct"] = df["y_diff"] / df["price_t"]
    window_start = cutoff - pd.Timedelta(days=window_days - 1)
    window = df.loc[
        (df["target_date"] >= window_start)
        & (df["target_date"] <= cutoff)
        & (df["is_observed_target"])
    ].copy()
    if window.empty:
        raise ValueError("Jendela monitoring kosong.")
    monitor_system = train_system(
        df, reports_dir=reports_dir, cutoff=window_start - pd.Timedelta(days=1)
    )
    rows: list[dict[str, object]] = []
    for model in MODELS:
        pred = predict_feature_rows(monitor_system, window, model=model)
        frame = window[["commodity", "province", "y_price", "price_t"]].copy()
        frame["pred"] = pred["pred_price"].to_numpy()
        frame["gate_active"] = pred["gate_active"].to_numpy()
        for (commodity, province), grp in frame.groupby(["commodity", "province"]):
            mae_model = float(np.abs(grp["y_price"] - grp["pred"]).mean())
            mae_naive = float(np.abs(grp["y_price"] - grp["price_t"]).mean())
            rows.append(
                {
                    "model": model,
                    "commodity": commodity,
                    "province": province,
                    "window_start": str(window_start.date()),
                    "window_end": str(cutoff.date()),
                    "n_observed": int(len(grp)),
                    "mae_model": mae_model,
                    "mae_naive": mae_naive,
                    "improvement_pct": (
                        (mae_naive - mae_model) / mae_naive * 100.0
                        if mae_naive > 0 else 0.0
                    ),
                    "gate_activation_rate": float(grp["gate_active"].mean()),
                    "drift_flag": bool(mae_model > mae_naive),
                    "note": "simulasi monitoring historis (walk-forward), bukan live",
                }
            )
    return pd.DataFrame(rows)


def run_stage9(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
) -> dict[str, object]:
    """Train final system, write demo predictions + monitoring artifacts."""
    t_start = time.perf_counter()
    reports_dir = Path(reports_dir)
    system = train_and_save_final(
        features_path=features_path, reports_dir=reports_dir, model_dir=model_dir
    )

    panel = load_raw_dir(raw_dir)
    demo = predict_next_day(system, panel, model=PRIMARY_MODEL)
    base_date = str(panel["date"].max().date())
    demo["data_basis_date"] = base_date
    demo["note"] = (
        f"DEMO dari data historis terakhir ({base_date}); bukan prediksi live. "
        "Model dilatih train+validation observed s.d. 2025-07-02 (test tidak dipakai)."
    )
    demo_path = reports_dir / "stage9_demo_predictions.csv"
    demo.to_csv(demo_path, index=False)

    df = load_stage6_input(features_path=features_path)
    monitoring = monitoring_evaluation(df, reports_dir=reports_dir)
    monitoring_path = reports_dir / "stage9_monitoring.csv"
    monitoring.to_csv(monitoring_path, index=False)

    config = {
        **system.metadata,
        "demo": {
            "data_basis_date": base_date,
            "target_date": str(demo["target_date"].iloc[0]),
            "n_series": int(len(demo)),
            "n_gate_active": int(demo["gate_active"].sum()),
            "n_early_warning": int(demo["early_warning"].sum()),
            "warning_threshold_pct": DEFAULT_WARNING_THRESHOLD_PCT,
            "label": "demo data historis terakhir, bukan klaim live",
        },
        "monitoring": {
            "window_days": 90,
            "window_end": str(TRAINING_CUTOFF.date()),
            "label": "simulasi walk-forward historis, bukan monitoring live",
            "drift_flagged_by_model": {
                m: int(monitoring.loc[monitoring["model"] == m, "drift_flag"].sum())
                for m in MODELS
            },
        },
        "runtime_sec": round(time.perf_counter() - t_start, 2),
    }
    with open(reports_dir / "stage9_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)
    return {
        "system": system,
        "demo": demo,
        "monitoring": monitoring,
        "config": config,
        "demo_path": demo_path,
        "monitoring_path": monitoring_path,
    }
