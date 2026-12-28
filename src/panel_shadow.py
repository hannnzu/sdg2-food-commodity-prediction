"""Shadow evaluation harian untuk sistem prediksi H+1 panel 10x6.

Setiap run harian (cron agent) menarik data live terbaru dari API
agregator PIHPS (``src.panel_live``), mencatat prediksi ``calibrated_hard``
secara append-only ke ``reports/shadow_predictions.csv``, lalu mengevaluasi
prediksi lama yang tanggal targetnya kini sudah teramati ke
``reports/shadow_evaluations.csv``. Kunci unik kedua berkas adalah
``(basis_date, target_date, commodity, province)`` sehingga run berulang
pada hari yang sama idempoten: tidak ada duplikasi dan data lama tidak
pernah dihapus/diubah.

Ini evaluasi periode baru yang jujur: model dilatih hanya s.d. 2025-07-02,
prediksi dicatat sebelum aktualnya diketahui, dan evaluasi hanya memakai
harga aktual yang benar-benar teramati (``is_observed``) pada tanggal
target. Pemetaan varian komoditas adalah asumsi terdokumentasi di
``src.panel_live``; cabai merah menunjukkan selisih level besar vs dataset
Kaggle (lihat reports/panel_stage10_summary.md) sehingga hasil shadow
komoditas itu harus dibaca dengan caveat tersebut.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.panel_data import DEFAULT_REPORTS_DIR
from src.panel_live import SOURCE_ATTRIBUTION

KEY_COLS = ["basis_date", "target_date", "commodity", "province"]
PREDICTION_COLS = KEY_COLS + [
    "price_t",
    "prob_change_calibrated",
    "gate_active",
    "pred_price",
    "pred_change_pct",
    "lower_80",
    "upper_80",
    "lower_90",
    "upper_90",
    "model",
    "recorded_at_utc",
    "sumber",
]
EVALUATION_COLS = KEY_COLS + [
    "price_t",
    "pred_price",
    "actual_price",
    "abs_error_model",
    "abs_error_naive",
    "improvement_pct",
    "hit_80",
    "hit_90",
    "gate_active",
    "evaluated_at_utc",
]

DEFAULT_PREDICTIONS_PATH = DEFAULT_REPORTS_DIR / "shadow_predictions.csv"
DEFAULT_EVALUATIONS_PATH = DEFAULT_REPORTS_DIR / "shadow_evaluations.csv"
DEFAULT_SUMMARY_PATH = DEFAULT_REPORTS_DIR / "shadow_summary.md"
STAGE10_PREDICTIONS_PATH = DEFAULT_REPORTS_DIR / "stage10_live_predictions.csv"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _key_tuples(df: pd.DataFrame) -> set[tuple]:
    return set(map(tuple, df[KEY_COLS].astype(str).to_numpy()))


def normalize_predictions(
    pred: pd.DataFrame, recorded_at_utc: str | None = None
) -> pd.DataFrame:
    """Map predict_next_day / stage10 output onto the shadow schema."""
    df = pred.copy()
    if "basis_date" not in df.columns:
        for alias in ("data_basis_date", "base_date"):
            if alias in df.columns:
                df["basis_date"] = df[alias]
                break
    missing = [c for c in PREDICTION_COLS if c not in df.columns and c not in ("recorded_at_utc", "sumber")]
    if missing:
        raise ValueError(f"Kolom prediksi shadow hilang: {missing}")
    if "recorded_at_utc" not in df.columns:
        df["recorded_at_utc"] = recorded_at_utc or _utc_now()
    if "sumber" not in df.columns:
        df["sumber"] = SOURCE_ATTRIBUTION
    out = df[PREDICTION_COLS].copy()
    for col in ("basis_date", "target_date"):
        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    out["gate_active"] = out["gate_active"].astype(bool)
    return out.sort_values(KEY_COLS).reset_index(drop=True)


def _read_csv_or_empty(path: Path, cols: list[str]) -> pd.DataFrame:
    if Path(path).exists():
        df = pd.read_csv(path, dtype={"basis_date": str, "target_date": str})
        return df.reindex(columns=cols)
    return pd.DataFrame(columns=cols)


def _append_unique(path: Path, new: pd.DataFrame, cols: list[str]) -> int:
    """Append rows whose key is not yet recorded; return rows added."""
    path = Path(path)
    existing = _read_csv_or_empty(path, cols)
    known = _key_tuples(existing) if len(existing) else set()
    fresh = new.loc[[k not in known for k in _key_tuples(new)]] if len(new) else new
    # Also dedupe within the incoming batch itself, keeping the first.
    fresh = fresh.drop_duplicates(subset=KEY_COLS, keep="first")
    if len(fresh):
        path.parent.mkdir(parents=True, exist_ok=True)
        combined = (
            fresh.copy()
            if existing.empty
            else pd.concat([existing, fresh], ignore_index=True)
        )
        combined = combined.sort_values(KEY_COLS).reset_index(drop=True)
        tmp = path.with_suffix(".csv.tmp")
        combined.to_csv(tmp, index=False)
        tmp.replace(path)
    elif not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=cols).to_csv(path, index=False)
    return len(fresh)


def append_predictions(path: Path, pred: pd.DataFrame) -> int:
    return _append_unique(Path(path), normalize_predictions(pred), PREDICTION_COLS)


def load_predictions(path: Path = DEFAULT_PREDICTIONS_PATH) -> pd.DataFrame:
    return _read_csv_or_empty(Path(path), PREDICTION_COLS)


def load_evaluations(path: Path = DEFAULT_EVALUATIONS_PATH) -> pd.DataFrame:
    return _read_csv_or_empty(Path(path), EVALUATION_COLS)


def seed_from_stage10(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    stage10_path: Path = STAGE10_PREDICTIONS_PATH,
) -> int:
    """Seed the ledger with the Stage 10 live predictions, if present."""
    if not Path(stage10_path).exists():
        return 0
    seed = pd.read_csv(stage10_path)
    return append_predictions(Path(predictions_path), seed)


def evaluate_predictions(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    evaluated_at_utc: str | None = None,
) -> pd.DataFrame:
    """Evaluate recorded predictions whose target date is now observed.

    ``panel`` is the live long panel (date, commodity, province, price,
    is_observed). Only rows with ``is_observed`` on the target date count
    as actuals; forward-filled days never fabricate an evaluation.
    """
    if predictions.empty:
        return pd.DataFrame(columns=EVALUATION_COLS)
    actuals = panel.loc[panel["is_observed"]].copy()
    actuals["target_date"] = pd.to_datetime(actuals["date"]).dt.strftime("%Y-%m-%d")
    actuals = actuals[["target_date", "commodity", "province", "price"]].rename(
        columns={"price": "actual_price"}
    )
    merged = predictions.merge(
        actuals, on=["target_date", "commodity", "province"], how="inner"
    )
    if merged.empty:
        return pd.DataFrame(columns=EVALUATION_COLS)
    merged["abs_error_model"] = (merged["actual_price"] - merged["pred_price"]).abs()
    merged["abs_error_naive"] = (merged["actual_price"] - merged["price_t"]).abs()
    naive = merged["abs_error_naive"].to_numpy(dtype=float)
    model = merged["abs_error_model"].to_numpy(dtype=float)
    improvement = np.where(
        naive > 0,
        (naive - model) / np.where(naive > 0, naive, 1.0) * 100.0,
        np.where(model == 0, 0.0, np.nan),
    )
    merged["improvement_pct"] = improvement
    merged["hit_80"] = (
        (merged["actual_price"] >= merged["lower_80"])
        & (merged["actual_price"] <= merged["upper_80"])
    )
    merged["hit_90"] = (
        (merged["actual_price"] >= merged["lower_90"])
        & (merged["actual_price"] <= merged["upper_90"])
    )
    merged["gate_active"] = merged["gate_active"].astype(bool)
    merged["evaluated_at_utc"] = evaluated_at_utc or _utc_now()
    return (
        merged[EVALUATION_COLS]
        .sort_values(KEY_COLS)
        .reset_index(drop=True)
    )


def append_evaluations(path: Path, evaluations: pd.DataFrame) -> int:
    if evaluations.empty:
        # Still ensure the ledger file exists with its header.
        return _append_unique(Path(path), evaluations, EVALUATION_COLS)
    return _append_unique(Path(path), evaluations, EVALUATION_COLS)


def _series_stats(evals: pd.DataFrame) -> pd.DataFrame:
    grouped = evals.groupby(["commodity", "province"]).agg(
        n=("actual_price", "size"),
        mae_model=("abs_error_model", "mean"),
        mae_naive=("abs_error_naive", "mean"),
    )
    grouped["improvement_pct"] = np.where(
        grouped["mae_naive"] > 0,
        (grouped["mae_naive"] - grouped["mae_model"])
        / grouped["mae_naive"].where(grouped["mae_naive"] > 0, 1.0)
        * 100.0,
        np.where(grouped["mae_model"] == 0, 0.0, np.nan),
    )
    return grouped.reset_index()


def build_summary_md(
    predictions: pd.DataFrame, evaluations: pd.DataFrame
) -> str:
    lines = [
        "# Shadow Evaluation — Periode Baru (Live)",
        "",
        "Prediksi H+1 `calibrated_hard` dicatat append-only sebelum aktualnya",
        "diketahui, lalu dievaluasi terhadap harga teramati dari API agregator",
        "PIHPS. Model dilatih hanya s.d. **2025-07-02** (train+validation",
        "observed; test tidak dipakai training). Pemetaan varian komoditas",
        "adalah asumsi terdokumentasi di `src/panel_live.py`; **cabai merah**",
        "menunjukkan selisih level besar vs dataset Kaggle sehingga hasil",
        "shadow komoditas itu dibaca dengan caveat tersebut. Sumber primer:",
        f"{SOURCE_ATTRIBUTION}. Prototipe riset, bukan rekomendasi jual/beli.",
        "",
    ]
    if predictions.empty:
        lines += ["Belum ada prediksi tercatat.", ""]
        return "\n".join(lines)
    lines += [
        f"- Prediksi tercatat: **{len(predictions)} baris**, basis "
        f"{predictions['basis_date'].min()} s.d. {predictions['basis_date'].max()}, "
        f"target terakhir {predictions['target_date'].max()}.",
    ]
    if evaluations.empty:
        lines += [
            "- Hari terevaluasi: **0** (aktual tanggal target belum teramati).",
            "",
            "Ringkasan akurasi muncul setelah aktual pertama masuk.",
            "",
        ]
        return "\n".join(lines)

    series = _series_stats(evaluations)
    wins = int((series["mae_model"] < series["mae_naive"]).sum())
    mae_model = float(evaluations["abs_error_model"].mean())
    mae_naive = float(evaluations["abs_error_naive"].mean())
    mean_imp = (mae_naive - mae_model) / mae_naive * 100.0 if mae_naive > 0 else float("nan")
    median_imp = float(series["improvement_pct"].median())
    days = evaluations["target_date"].nunique()
    lines += [
        f"- Hari terevaluasi: **{days}** tanggal target "
        f"({evaluations['target_date'].min()} s.d. {evaluations['target_date'].max()}), "
        f"{len(evaluations)} baris deret-hari.",
        f"- Improvement MAE agregat (mean): **{mean_imp:+.2f}%** vs naif "
        f"(MAE model Rp{mae_model:,.0f} vs naif Rp{mae_naive:,.0f}).",
        f"- Improvement median per deret: **{median_imp:+.2f}%**.",
        f"- Deret menang (MAE model < naif): **{wins}/{len(series)}**.",
        f"- Coverage interval 80%: **{evaluations['hit_80'].mean() * 100:.1f}%**; "
        f"90%: **{evaluations['hit_90'].mean() * 100:.1f}%**.",
        f"- Gate aktif pada baris terevaluasi: "
        f"{int(evaluations['gate_active'].astype(bool).sum())}/{len(evaluations)}.",
        "",
        "## Per komoditas",
        "",
        "| Komoditas | Baris | MAE model | MAE naif | Improvement | Coverage 80 | Coverage 90 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_commodity = evaluations.groupby("commodity").agg(
        n=("actual_price", "size"),
        mae_model=("abs_error_model", "mean"),
        mae_naive=("abs_error_naive", "mean"),
        cov80=("hit_80", "mean"),
        cov90=("hit_90", "mean"),
    )
    for commodity, row in by_commodity.iterrows():
        imp = (
            (row["mae_naive"] - row["mae_model"]) / row["mae_naive"] * 100.0
            if row["mae_naive"] > 0
            else float("nan")
        )
        lines.append(
            f"| {commodity} | {int(row['n'])} | Rp{row['mae_model']:,.0f} | "
            f"Rp{row['mae_naive']:,.0f} | {imp:+.2f}% | "
            f"{row['cov80'] * 100:.1f}% | {row['cov90'] * 100:.1f}% |"
        )
    lines += [
        "",
        "Catatan: sampel shadow awal kecil; angka di atas deskriptif sampai",
        "terkumpul beberapa minggu. Hari tanpa survei PIHPS tidak dievaluasi",
        "(aktual hanya dari hari teramati).",
        "",
    ]
    return "\n".join(lines)


def write_summary(
    predictions: pd.DataFrame,
    evaluations: pd.DataFrame,
    path: Path = DEFAULT_SUMMARY_PATH,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_summary_md(predictions, evaluations), encoding="utf-8")
    return path
