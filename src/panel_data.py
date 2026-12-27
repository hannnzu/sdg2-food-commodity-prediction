"""Reusable module for Stage 1: loading the 10x6 Java traditional market panel
and computing the leakage-free naive baseline on the validation split only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

COMMODITY_SLUGS: tuple[str, ...] = (
    "beras",
    "gula_pasir",
    "minyak_goreng",
    "daging_sapi",
    "daging_ayam",
    "telur_ayam",
    "bawang_merah",
    "bawang_putih",
    "cabai_merah",
    "cabai_rawit",
)

JAVA_PROVINCES: tuple[str, ...] = (
    "Banten",
    "DKI Jakarta",
    "Jawa Barat",
    "Jawa Tengah",
    "DI Yogyakarta",
    "Jawa Timur",
)

DATE_COL = "Date_Param"
START_DATE = pd.Timestamp("2022-01-01")
END_DATE = pd.Timestamp("2026-02-12")
EXPECTED_CALENDAR_DAYS = 1504
EXPECTED_SERIES_COUNT = 60
EXPECTED_TOTAL_ROWS = EXPECTED_SERIES_COUNT * EXPECTED_CALENDAR_DAYS

TRAIN_END = pd.Timestamp("2024-11-18")
VAL_START = pd.Timestamp("2024-11-19")
VAL_END = pd.Timestamp("2025-07-02")
TEST_START = pd.Timestamp("2025-07-03")
EXPECTED_VAL_CALENDAR_DAYS = 226

EXPECTED_SOURCE_ROWS: dict[str, int] = {
    "beras": 1415,
    "gula_pasir": 1415,
    "minyak_goreng": 1415,
    "daging_sapi": 1415,
    "daging_ayam": 1415,
    "telur_ayam": 1415,
    "bawang_merah": 1415,
    "bawang_putih": 1415,
    "cabai_merah": 1417,
    "cabai_rawit": 1417,
}

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = (
    ROOT_DIR
    / "data"
    / "raw"
    / "data_komoditas_pangan"
    / "pasar_tradisional"
    / "Cleaned_After_Imputation"
)
DEFAULT_PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "panel_10x6.csv"
DEFAULT_REPORTS_DIR = ROOT_DIR / "reports"


@dataclass(frozen=True)
class Stage1Result:
    panel_df: pd.DataFrame
    audit_df: pd.DataFrame
    naive_val_df: pd.DataFrame


def expected_filename(commodity: str) -> str:
    return f"final_komoditas_tradisional_{commodity}_2022_2026.csv"


def load_single_commodity_source(
    raw_dir: Path,
    commodity: str,
    provinces: Iterable[str] = JAVA_PROVINCES,
    start_date: pd.Timestamp = START_DATE,
    end_date: pd.Timestamp = END_DATE,
    expected_rows: int | None = None,
    validate_audit: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load and strictly validate one traditional-market commodity CSV."""
    provinces_tuple = tuple(provinces)
    source_name = expected_filename(commodity)
    file_path = Path(raw_dir) / source_name
    if not file_path.exists():
        raise FileNotFoundError(
            f"File sumber tidak ditemukan pada path persis: {file_path}"
        )

    df = pd.read_csv(file_path)
    required_cols = [DATE_COL, *provinces_tuple]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom wajib hilang pada {file_path}: {missing_cols}"
        )

    df = df[required_cols].copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="raise")

    dup_count = int(df[DATE_COL].duplicated().sum())
    if dup_count > 0:
        raise ValueError(
            f"Ditemukan {dup_count} tanggal duplikat pada {file_path}"
        )

    df = df.sort_values(DATE_COL).reset_index(drop=True)

    if validate_audit:
        exp_n = expected_rows if expected_rows is not None else EXPECTED_SOURCE_ROWS[commodity]
        if len(df) != exp_n:
            raise AssertionError(
                f"Jumlah baris sumber {commodity} ({len(df)}) tidak sesuai fakta audit ({exp_n})."
            )
        actual_min = df[DATE_COL].min()
        actual_max = df[DATE_COL].max()
        if actual_min != start_date or actual_max != end_date:
            raise AssertionError(
                f"Rentang tanggal {commodity} ({actual_min.date()} s.d. {actual_max.date()}) "
                f"tidak sesuai ({start_date.date()} s.d. {end_date.date()})."
            )

    for prov in provinces_tuple:
        vals = pd.to_numeric(df[prov], errors="raise")
        df[prov] = vals
        na_cnt = int(vals.isna().sum())
        if na_cnt > 0:
            raise ValueError(
                f"Ditemukan {na_cnt} nilai kosong pada kolom '{prov}' di {file_path}"
            )
        nonpos_cnt = int((vals <= 0).sum())
        if nonpos_cnt > 0:
            raise ValueError(
                f"Ditemukan {nonpos_cnt} nilai <= 0 pada kolom '{prov}' di {file_path}"
            )

    return df, source_name


def build_panel_and_audit(
    raw_dir: Path = DEFAULT_RAW_DIR,
    commodities: Iterable[str] = COMMODITY_SLUGS,
    provinces: Iterable[str] = JAVA_PROVINCES,
    start_date: pd.Timestamp = START_DATE,
    end_date: pd.Timestamp = END_DATE,
    val_end: pd.Timestamp = VAL_END,
    validate_audit: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the continuous daily long panel and per-series audit table.

    Forward-fill is strictly performed inside each (commodity, province) series
    using past observations only. No interpolation or backfill is applied.
    """
    commodities_tuple = tuple(commodities)
    provinces_tuple = tuple(provinces)
    calendar_idx = pd.date_range(start_date, end_date, freq="D", name="date")
    expected_cal_days = len(calendar_idx)

    if validate_audit and expected_cal_days != EXPECTED_CALENDAR_DAYS:
        raise AssertionError(
            f"Kalender kontinu harus {EXPECTED_CALENDAR_DAYS} hari, ditemukan {expected_cal_days}."
        )

    panel_parts: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    for commodity in commodities_tuple:
        src_df, source_name = load_single_commodity_source(
            raw_dir=raw_dir,
            commodity=commodity,
            provinces=provinces_tuple,
            start_date=start_date,
            end_date=end_date,
            validate_audit=validate_audit,
        )
        src_rows = len(src_df)
        src_date_min = src_df[DATE_COL].min()
        src_date_max = src_df[DATE_COL].max()
        dup_dates = int(src_df[DATE_COL].duplicated().sum())
        src_indexed = src_df.set_index(DATE_COL)

        for province in provinces_tuple:
            raw_series = src_indexed[province].astype(float)
            observed_mask = calendar_idx.isin(raw_series.index)
            reindexed = raw_series.reindex(calendar_idx)

            # Strictly forward-fill within this single series from past values only
            filled = reindexed.ffill()

            missing_after_ffill = int(filled.isna().sum())
            if missing_after_ffill > 0:
                raise AssertionError(
                    f"Masih terdapat {missing_after_ffill} NaN setelah forward-fill pada "
                    f"{commodity} - {province}."
                )

            nonpositive_count = int((filled <= 0).sum())
            if nonpositive_count > 0:
                raise AssertionError(
                    f"Terdapat {nonpositive_count} harga <= 0 pada {commodity} - {province}."
                )

            cal_rows = len(filled)
            if validate_audit and cal_rows != EXPECTED_CALENDAR_DAYS:
                raise AssertionError(
                    f"Baris deret {commodity} - {province} ({cal_rows}) != {EXPECTED_CALENDAR_DAYS}."
                )

            obs_rows = int(observed_mask.sum())
            ffilled_rows = cal_rows - obs_rows
            ffilled_pct = round(100.0 * ffilled_rows / cal_rows, 4)

            # Audit metrics strictly on observed rows (and <= val_end for price stats)
            fractional_count = int(((raw_series % 1.0) != 0).sum())
            train_val_obs = raw_series.loc[raw_series.index <= val_end]
            if train_val_obs.empty:
                raise AssertionError(
                    f"Tidak ada baris observed hingga {val_end.date()} pada {commodity} - {province}."
                )

            series_df = pd.DataFrame(
                {
                    "date": calendar_idx,
                    "commodity": commodity,
                    "province": province,
                    "price": filled.to_numpy(dtype=float),
                    "is_observed": observed_mask.astype(bool),
                }
            )
            panel_parts.append(series_df)

            audit_rows.append(
                {
                    "commodity": commodity,
                    "province": province,
                    "source_file": source_name,
                    "source_rows": src_rows,
                    "calendar_rows": cal_rows,
                    "observed_rows": obs_rows,
                    "ffilled_rows": ffilled_rows,
                    "ffilled_pct": ffilled_pct,
                    "date_min": src_date_min.strftime("%Y-%m-%d"),
                    "date_max": src_date_max.strftime("%Y-%m-%d"),
                    "duplicate_dates": dup_dates,
                    "missing_after_ffill": missing_after_ffill,
                    "nonpositive_count": nonpositive_count,
                    "fractional_value_count": fractional_count,
                    "price_min_train_val": float(train_val_obs.min()),
                    "price_median_train_val": float(train_val_obs.median()),
                    "price_max_train_val": float(train_val_obs.max()),
                }
            )

    panel_df = pd.concat(panel_parts, ignore_index=True)
    audit_df = pd.DataFrame(audit_rows)

    n_series = int(panel_df[["commodity", "province"]].drop_duplicates().shape[0])
    if validate_audit:
        if n_series != EXPECTED_SERIES_COUNT:
            raise AssertionError(
                f"Jumlah deret harus tepat {EXPECTED_SERIES_COUNT}, ditemukan {n_series}."
            )
        if len(panel_df) != EXPECTED_TOTAL_ROWS:
            raise AssertionError(
                f"Total baris panel harus tepat {EXPECTED_TOTAL_ROWS}, ditemukan {len(panel_df)}."
            )

    return panel_df, audit_df


def evaluate_naive_validation(
    panel_df: pd.DataFrame,
    val_start: pd.Timestamp = VAL_START,
    val_end: pd.Timestamp = VAL_END,
    validate_val_days: bool = True,
) -> pd.DataFrame:
    """Compute naive baseline metrics strictly on the validation split (target_date).

    Test dates (> val_end) are never used or evaluated.
    Naive prediction for target_date = d is price(d - 1 day) within the same series.
    """
    df = panel_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Drop test period immediately so test targets are never touched in evaluation
    df = df.loc[df["date"] <= val_end].sort_values(["commodity", "province", "date"]).reset_index(drop=True)

    df["y_pred"] = df.groupby(["commodity", "province"], sort=False)["price"].shift(1)
    df["prev_date"] = df.groupby(["commodity", "province"], sort=False)["date"].shift(1)

    val_df = df.loc[(df["date"] >= val_start) & (df["date"] <= val_end)].copy()
    if val_df.empty:
        raise ValueError("Tidak ada baris pada rentang validation.")

    # Verify strict 1-day continuity for every validation prediction
    day_diff = (val_df["date"] - val_df["prev_date"]).dt.days
    if val_df["y_pred"].isna().any() or not (day_diff == 1).all():
        raise AssertionError(
            "Prediksi naif validation tidak kontinu 1 hari penuh terhadap hari sebelumnya."
        )

    rows: list[dict[str, object]] = []
    for (commodity, province), grp in val_df.groupby(["commodity", "province"], sort=False):
        n_cal = int(len(grp))
        if validate_val_days and n_cal != EXPECTED_VAL_CALENDAR_DAYS:
            raise AssertionError(
                f"Jumlah hari validation kalender untuk {commodity} - {province} "
                f"harus {EXPECTED_VAL_CALENDAR_DAYS}, ditemukan {n_cal}."
            )

        obs_grp = grp.loc[grp["is_observed"]]
        n_obs = int(len(obs_grp))
        n_ffill = n_cal - n_obs
        if n_obs == 0:
            raise AssertionError(
                f"Tidak ada target validation observed pada {commodity} - {province}."
            )

        err_cal = grp["price"] - grp["y_pred"]
        abs_err_cal = err_cal.abs()
        mae_cal = float(abs_err_cal.mean())
        mape_cal = float((abs_err_cal / grp["price"]).mean() * 100.0)

        # bias = mean(y_pred - y)
        err_obs_pred_minus_y = obs_grp["y_pred"] - obs_grp["price"]
        abs_err_obs = (obs_grp["price"] - obs_grp["y_pred"]).abs()
        mae_obs = float(abs_err_obs.mean())
        mape_obs = float((abs_err_obs / obs_grp["price"]).mean() * 100.0)
        med_abs_obs = float(abs_err_obs.median())
        bias_obs = float(err_obs_pred_minus_y.mean())
        pct_zero_obs = float((obs_grp["price"] == obs_grp["y_pred"]).mean() * 100.0)

        rows.append(
            {
                "commodity": commodity,
                "province": province,
                "n_val_calendar": n_cal,
                "n_val_observed_target": n_obs,
                "n_val_ffilled_target": n_ffill,
                "mae_calendar": mae_cal,
                "mape_calendar_pct": mape_cal,
                "mae_observed": mae_obs,
                "mape_observed_pct": mape_obs,
                "median_abs_error_observed": med_abs_obs,
                "bias_observed": bias_obs,
                "pct_zero_change_observed": pct_zero_obs,
            }
        )

    return pd.DataFrame(rows)


def run_stage1(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_panel_path: Path = DEFAULT_PROCESSED_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    validate_audit: bool = True,
) -> Stage1Result:
    """Run full Stage 1 pipeline: panel construction, audit, and naive validation."""
    panel_df, audit_df = build_panel_and_audit(
        raw_dir=raw_dir,
        validate_audit=validate_audit,
    )
    naive_val_df = evaluate_naive_validation(
        panel_df=panel_df,
        validate_val_days=validate_audit,
    )

    output_panel_path = Path(output_panel_path)
    output_panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel_out = panel_df.copy()
    panel_out["date"] = pd.to_datetime(panel_out["date"]).dt.strftime("%Y-%m-%d")
    panel_out.to_csv(output_panel_path, index=False)

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(reports_dir / "panel_audit.csv", index=False)
    naive_val_df.to_csv(reports_dir / "naive_val_scores.csv", index=False)

    return Stage1Result(panel_df=panel_df, audit_df=audit_df, naive_val_df=naive_val_df)
