"""Modul inferensi harga besok (t+1) dari deret historis live.

Mendukung model tersimpan di `models/` (XGBoost Tuned, Ridge, LSTM Final) dengan
fallback otomatis ke prediksi Naif jika file model belum tersedia.
"""

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.config import LIVE_DATA_DIR, MODEL_DIR, PROCESSED_DATA_DIR
from src.features import build_supervised

FEATURE_COLS_DEFAULT = [
    "harga_t", "lag_1", "lag_2", "lag_7",
    "roll_mean_7", "roll_std_7", "roll_mean_14", "roll_std_14",
    "selisih_1", "dow", "month", "month_sin", "month_cos", "dekat_hari_raya",
]


def build_latest_feature_row(df_daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp, float]:
    """Bangun 1 baris fitur terakhir (hari t) dari deret harga harian kontinu."""
    df = df_daily[["tanggal", "harga"]].copy()
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)

    # build_supervised menggeser y = p.shift(-1), jadi baris terakhir memiliki y=NaN namun fitur lengkap
    sup = build_supervised(df, horizon=1)
    latest = sup.iloc[[-1]].copy()
    feat_cols = [c for c in FEATURE_COLS_DEFAULT if c in latest.columns]
    if latest[feat_cols].isna().any().any():
        raise ValueError(
            "Deret historis terlalu pendek atau mengandung NaN untuk membangun fitur lag/rolling 14 hari."
        )
    last_date = pd.to_datetime(latest["tanggal"].iloc[0])
    last_price = float(latest["harga_t"].iloc[0])
    return latest[feat_cols], last_date, last_price


def predict_next_day(
    df_daily: pd.DataFrame,
    model_dir: Path = MODEL_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Hasilkan prediksi harga besok (t+1) untuk semua model yang tersedia."""
    X_latest_df, last_date, last_price = build_latest_feature_row(df_daily)
    X_unscaled = X_latest_df.to_numpy()

    preds: dict[str, float] = {"Naif": round(last_price, 2)}
    notes: list[str] = []

    # 1. Model 1 (Ridge) — butuh x_scaler
    m1_path = model_dir / "model1_baseline.joblib"
    x_scaler_path = model_dir / "x_scaler.joblib"
    if m1_path.exists() and x_scaler_path.exists():
        m1 = joblib.load(m1_path)
        x_scaler = joblib.load(x_scaler_path)
        X_scaled = x_scaler.transform(X_latest_df)
        preds["Ridge (selisih)"] = round(float(m1.predict(X_scaled)[0] + last_price), 2)
    else:
        notes.append("Model 1 (model1_baseline.joblib / x_scaler.joblib) belum tersedia di models/.")

    # 2. Model 2 (XGBoost Tuned, mode selisih)
    m2_path = model_dir / "model2_advanced_tuned.joblib"
    if not m2_path.exists():
        m2_path = model_dir / "model2_advanced.joblib"
    if m2_path.exists():
        m2 = joblib.load(m2_path)
        preds["XGBoost Tuned (selisih)"] = round(float(m2.predict(X_unscaled)[0] + last_price), 2)
    else:
        notes.append("Model 2 (model2_advanced_tuned.joblib) belum tersedia di models/.")

    # 3. Model 3 (LSTM Final) — butuh model3_lstm_best.keras & y_scaler + train.csv untuk h_scaler
    m3_path = model_dir / "model3_lstm_best.keras"
    y_scaler_path = model_dir / "y_scaler.joblib"
    train_path = processed_dir / "train.csv"
    if m3_path.exists() and y_scaler_path.exists() and train_path.exists() and len(df_daily) >= 14:
        from sklearn.preprocessing import MinMaxScaler
        from tensorflow import keras

        y_scaler = joblib.load(y_scaler_path)
        tr_df = pd.read_csv(train_path)
        h_scaler = MinMaxScaler().fit(tr_df[["harga"]].rename(columns={"harga": "harga_t"}))
        win_vals = h_scaler.transform(
            df_daily.sort_values("tanggal")[["harga"]].tail(14).rename(columns={"harga": "harga_t"})
        ).astype("float32")
        X_lstm = win_vals.reshape(1, 14, 1)
        m3 = keras.models.load_model(m3_path)
        pred_scaled = m3.predict(X_lstm, verbose=0)
        preds["LSTM Final"] = round(float(y_scaler.inverse_transform(pred_scaled).ravel()[0]), 2)
    else:
        notes.append("Model 3 (model3_lstm_best.keras / scaler) belum tersedia di models/.")

    target_date = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return {
        "tanggal_terakhir": last_date.strftime("%Y-%m-%d"),
        "tanggal_prediksi": target_date,
        "harga_terakhir": last_price,
        "prediksi": preds,
        "catatan": notes,
    }


def log_live_prediction(result: dict[str, Any], log_path: Path | None = None) -> Path:
    """Simpan hasil prediksi harian ke data/live/riwayat_prediksi.csv (deduplikasi per tanggal_prediksi)."""
    out_path = log_path or (LIVE_DATA_DIR / "riwayat_prediksi.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "tanggal_terakhir": result["tanggal_terakhir"],
        "tanggal_prediksi": result["tanggal_prediksi"],
        "harga_terakhir": result["harga_terakhir"],
        **{f"pred_{k}": v for k, v in result["prediksi"].items()},
    }
    df_new = pd.DataFrame([row])
    if out_path.exists():
        df_old = pd.read_csv(out_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=["tanggal_prediksi"], keep="last")
    else:
        df_all = df_new
    df_all.to_csv(out_path, index=False)
    return out_path
