"""Reusable module for Stage 2: leakage-free feature engineering on the 10x6 panel.

Builds strictly causal features up to feature_date = t (plus deterministic
calendar features on target_date = t + 1 day) and strictly excludes test rows
(target_date > 2025-07-02).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import dekat_hari_raya
from src.panel_data import (
    COMMODITY_SLUGS,
    DEFAULT_PROCESSED_PATH,
    DEFAULT_RAW_DIR,
    DEFAULT_REPORTS_DIR,
    END_DATE,
    EXPECTED_CALENDAR_DAYS,
    EXPECTED_SERIES_COUNT,
    EXPECTED_TOTAL_ROWS,
    JAVA_PROVINCES,
    START_DATE,
    TRAIN_END,
    VAL_END,
    VAL_START,
    build_panel_and_audit,
)

FEATURE_START_MIN = pd.Timestamp("2022-01-31")
TARGET_START_MIN = pd.Timestamp("2022-02-01")
DEFAULT_MAX_TARGET_DATE = VAL_END  # 2025-07-02 (hard ceiling before test split)

EXPECTED_TRAIN_ROWS_PER_SERIES = 1022
EXPECTED_VAL_ROWS_PER_SERIES = 226
EXPECTED_TOTAL_ROWS_PER_SERIES = EXPECTED_TRAIN_ROWS_PER_SERIES + EXPECTED_VAL_ROWS_PER_SERIES
EXPECTED_FEATURE_PANEL_ROWS = EXPECTED_SERIES_COUNT * EXPECTED_TOTAL_ROWS_PER_SERIES

DEFAULT_FEATURES_OUTPUT_PATH = DEFAULT_PROCESSED_PATH.parent / "panel_features_10x6.csv"

FEATURE_COLUMNS: tuple[str, ...] = (
    # A. Dasar (9)
    "price_t",
    "lag_1",
    "lag_2",
    "lag_7",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_std_14",
    "diff_1",
    # B. Relatif / skala-bebas (6)
    "ratio_roll_mean_7",
    "ratio_roll_mean_14",
    "pct_change_1",
    "pct_change_7",
    "rel_roll_std_7",
    "rel_roll_std_14",
    # C. Persistensi (7)
    "unchanged_streak_days",
    "last_nonzero_change_pct",
    "zero_change_share_7",
    "zero_change_share_14",
    "zero_change_share_30",
    "gap_days_since_observed",
    "is_observed_t",
    # D. Spasial (2)
    "price_ratio_other_provinces",
    "other_provinces_pct_change_1",
    # E. Kalender target_date (5)
    "dow_target",
    "month_target",
    "month_sin_target",
    "month_cos_target",
    "dekat_hari_raya_target",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "commodity",
    "province",
)

METADATA_COLUMNS: tuple[str, ...] = (
    "feature_date",
    "target_date",
    "split",
    "is_observed_target",
    "y_price",
    "y_diff",
)

# Assert zero overlap among feature, categorical, and metadata lists
assert len(FEATURE_COLUMNS) == 29
assert len(CATEGORICAL_COLUMNS) == 2
assert len(METADATA_COLUMNS) == 6
assert set(FEATURE_COLUMNS).isdisjoint(CATEGORICAL_COLUMNS)
assert set(FEATURE_COLUMNS).isdisjoint(METADATA_COLUMNS)
assert set(CATEGORICAL_COLUMNS).isdisjoint(METADATA_COLUMNS)


FEATURE_METADATA_SPEC: tuple[dict[str, object], ...] = (
    {"feature": "price_t", "group": "A_dasar", "definition": "Harga panel pada hari t (Rp/kg)", "window_days": 1, "information_up_to": "t", "dtype": "float64"},
    {"feature": "lag_1", "group": "A_dasar", "definition": "Harga panel pada t-1", "window_days": 2, "information_up_to": "t", "dtype": "float64"},
    {"feature": "lag_2", "group": "A_dasar", "definition": "Harga panel pada t-2", "window_days": 3, "information_up_to": "t", "dtype": "float64"},
    {"feature": "lag_7", "group": "A_dasar", "definition": "Harga panel pada t-7", "window_days": 8, "information_up_to": "t", "dtype": "float64"},
    {"feature": "roll_mean_7", "group": "A_dasar", "definition": "Rata-rata bergerak harga 7 hari berakhir di t (inklusif)", "window_days": 7, "information_up_to": "t", "dtype": "float64"},
    {"feature": "roll_std_7", "group": "A_dasar", "definition": "Simpangan baku bergerak harga 7 hari (ddof=1) berakhir di t", "window_days": 7, "information_up_to": "t", "dtype": "float64"},
    {"feature": "roll_mean_14", "group": "A_dasar", "definition": "Rata-rata bergerak harga 14 hari berakhir di t (inklusif)", "window_days": 14, "information_up_to": "t", "dtype": "float64"},
    {"feature": "roll_std_14", "group": "A_dasar", "definition": "Simpangan baku bergerak harga 14 hari (ddof=1) berakhir di t", "window_days": 14, "information_up_to": "t", "dtype": "float64"},
    {"feature": "diff_1", "group": "A_dasar", "definition": "Selisih harga harian price_t - price_{t-1}", "window_days": 2, "information_up_to": "t", "dtype": "float64"},
    {"feature": "ratio_roll_mean_7", "group": "B_relatif", "definition": "Rasio price_t / roll_mean_7", "window_days": 7, "information_up_to": "t", "dtype": "float64"},
    {"feature": "ratio_roll_mean_14", "group": "B_relatif", "definition": "Rasio price_t / roll_mean_14", "window_days": 14, "information_up_to": "t", "dtype": "float64"},
    {"feature": "pct_change_1", "group": "B_relatif", "definition": "Perubahan relatif harian (price_t - price_{t-1}) / price_{t-1}", "window_days": 2, "information_up_to": "t", "dtype": "float64"},
    {"feature": "pct_change_7", "group": "B_relatif", "definition": "Perubahan relatif mingguan (price_t - price_{t-7}) / price_{t-7}", "window_days": 8, "information_up_to": "t", "dtype": "float64"},
    {"feature": "rel_roll_std_7", "group": "B_relatif", "definition": "Volatilitas relatif 7 hari (roll_std_7 / roll_mean_7)", "window_days": 7, "information_up_to": "t", "dtype": "float64"},
    {"feature": "rel_roll_std_14", "group": "B_relatif", "definition": "Volatilitas relatif 14 hari (roll_std_14 / roll_mean_14)", "window_days": 14, "information_up_to": "t", "dtype": "float64"},
    {"feature": "unchanged_streak_days", "group": "C_persistensi", "definition": "Jumlah hari berturut-turut hingga t tanpa perubahan harga (0 jika berubah)", "window_days": 1, "information_up_to": "t", "dtype": "int64"},
    {"feature": "last_nonzero_change_pct", "group": "C_persistensi", "definition": "pct_change_1 pada hari perubahan harga terakhir <= t (0.0 jika belum pernah berubah)", "window_days": 1, "information_up_to": "t", "dtype": "float64"},
    {"feature": "zero_change_share_7", "group": "C_persistensi", "definition": "Proporsi perubahan harian bernilai 0 pada 7 perubahan terakhir hingga t", "window_days": 8, "information_up_to": "t", "dtype": "float64"},
    {"feature": "zero_change_share_14", "group": "C_persistensi", "definition": "Proporsi perubahan harian bernilai 0 pada 14 perubahan terakhir hingga t", "window_days": 15, "information_up_to": "t", "dtype": "float64"},
    {"feature": "zero_change_share_30", "group": "C_persistensi", "definition": "Proporsi perubahan harian bernilai 0 pada 30 perubahan terakhir hingga t", "window_days": 31, "information_up_to": "t", "dtype": "float64"},
    {"feature": "gap_days_since_observed", "group": "C_persistensi", "definition": "Jumlah hari sejak tanggal observed terakhir <= t (0 jika is_observed_t=1)", "window_days": 1, "information_up_to": "t", "dtype": "int64"},
    {"feature": "is_observed_t", "group": "C_persistensi", "definition": "Flag apakah harga pada hari t berasal dari tanggal sumber (1) atau ffill (0)", "window_days": 1, "information_up_to": "t", "dtype": "int64"},
    {"feature": "price_ratio_other_provinces", "group": "D_spasial", "definition": "Rasio price_t terhadap rata-rata harga komoditas sama di 5 provinsi lain pada hari t", "window_days": 1, "information_up_to": "t", "dtype": "float64"},
    {"feature": "other_provinces_pct_change_1", "group": "D_spasial", "definition": "Perubahan persen rata-rata harga 5 provinsi lain dari t-1 ke t", "window_days": 2, "information_up_to": "t", "dtype": "float64"},
    {"feature": "dow_target", "group": "E_kalender_target", "definition": "Hari dalam minggu target_date (0=Senin .. 6=Minggu)", "window_days": 0, "information_up_to": "target_date (calendar only)", "dtype": "int64"},
    {"feature": "month_target", "group": "E_kalender_target", "definition": "Bulan kalender target_date (1..12)", "window_days": 0, "information_up_to": "target_date (calendar only)", "dtype": "int64"},
    {"feature": "month_sin_target", "group": "E_kalender_target", "definition": "Transformasi sinus siklik bulan target_date", "window_days": 0, "information_up_to": "target_date (calendar only)", "dtype": "float64"},
    {"feature": "month_cos_target", "group": "E_kalender_target", "definition": "Transformasi kosinus siklik bulan target_date", "window_days": 0, "information_up_to": "target_date (calendar only)", "dtype": "float64"},
    {"feature": "dekat_hari_raya_target", "group": "E_kalender_target", "definition": "Indikator jarak <= 7 hari dari hari raya pada target_date (src/features.py)", "window_days": 0, "information_up_to": "target_date (calendar only)", "dtype": "int64"},
    {"feature": "commodity", "group": "F_kategorikal", "definition": "Slug komoditas pangan (belum di-encode)", "window_days": 0, "information_up_to": "t", "dtype": "str"},
    {"feature": "province", "group": "F_kategorikal", "definition": "Nama provinsi Pulau Jawa (belum di-encode)", "window_days": 0, "information_up_to": "t", "dtype": "str"},
)


@dataclass(frozen=True)
class Stage2Result:
    features_df: pd.DataFrame
    dictionary_df: pd.DataFrame
    audit_df: pd.DataFrame
    warmup_dropped_per_series: int


def load_or_build_panel(
    panel_path: Path = DEFAULT_PROCESSED_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    validate_panel: bool = True,
) -> pd.DataFrame:
    """Load Stage 1 panel CSV or rebuild via Stage 1 function if missing."""
    panel_path = Path(panel_path)
    if panel_path.exists():
        df = pd.read_csv(panel_path)
    else:
        df, _ = build_panel_and_audit(raw_dir=raw_dir, validate_audit=validate_panel)

    required_cols = ["date", "commodity", "province", "price", "is_observed"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom panel Tahap 1 tidak lengkap, hilang: {missing}")

    df = df[required_cols].copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["price"] = pd.to_numeric(df["price"], errors="raise").astype(float)
    if df["is_observed"].dtype == object:
        df["is_observed"] = df["is_observed"].map({"True": True, "False": False, True: True, False: False})
    df["is_observed"] = df["is_observed"].astype(bool)

    if df.isna().any().any():
        raise AssertionError("Panel Tahap 1 mengandung NaN.")
    if (df["price"] <= 0).any():
        raise AssertionError("Panel Tahap 1 mengandung harga <= 0.")

    if validate_panel:
        n_series = int(df[["commodity", "province"]].drop_duplicates().shape[0])
        if n_series != EXPECTED_SERIES_COUNT:
            raise AssertionError(f"Panel input harus tepat {EXPECTED_SERIES_COUNT} deret, ditemukan {n_series}.")
        if len(df) != EXPECTED_TOTAL_ROWS:
            raise AssertionError(f"Panel input harus tepat {EXPECTED_TOTAL_ROWS} baris, ditemukan {len(df)}.")
        if df["date"].min() != START_DATE or df["date"].max() != END_DATE:
            raise AssertionError("Rentang tanggal panel input tidak sesuai 2022-01-01 s.d. 2026-02-12.")

    return df


def _compute_persistence_arrays(
    dates: np.ndarray,
    prices: np.ndarray,
    is_observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal streak, last nonzero pct change, and gap days since observed."""
    n = len(prices)
    streak = np.zeros(n, dtype=np.int64)
    last_nz_pct = np.zeros(n, dtype=np.float64)
    gap_days = np.zeros(n, dtype=np.int64)

    cur_streak = 0
    cur_nz_pct = 0.0
    last_obs_day = None

    # Convert numpy datetime64 to integer days since epoch for exact day differences
    days_int = dates.astype("datetime64[D]").astype(np.int64)

    for i in range(n):
        if i > 0:
            if prices[i] == prices[i - 1]:
                cur_streak += 1
            else:
                cur_streak = 0
                cur_nz_pct = (prices[i] - prices[i - 1]) / prices[i - 1]
        streak[i] = cur_streak
        last_nz_pct[i] = cur_nz_pct

        if is_observed[i]:
            last_obs_day = days_int[i]
            gap_days[i] = 0
        else:
            if last_obs_day is None:
                raise AssertionError("Baris awal deret harus observed sebelum gap.")
            gap_days[i] = int(days_int[i] - last_obs_day)

    return streak, last_nz_pct, gap_days


def _build_features_core(
    panel_df: pd.DataFrame,
    max_target_date: pd.Timestamp,
    train_end: pd.Timestamp = TRAIN_END,
    val_start: pd.Timestamp = VAL_START,
    val_end: pd.Timestamp = VAL_END,
) -> tuple[pd.DataFrame, int]:
    """Internal shared builder for causal features up to max_target_date."""
    # Truncate panel at max_target_date so dates after max_target_date are never touched
    work = panel_df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.loc[work["date"] <= pd.Timestamp(max_target_date)].sort_values(
        ["commodity", "province", "date"]
    ).reset_index(drop=True)

    # Precompute commodity x date totals across provinces for exact leave-one-out spatial mean on day t
    group_stats = (
        work.groupby(["commodity", "date"], sort=False)["price"]
        .agg(sum_price="sum", count_prov="count")
        .reset_index()
    )
    work = work.merge(group_stats, on=["commodity", "date"], how="left", validate="many_to_one")
    if (work["count_prov"] < 2).any():
        raise AssertionError("Fitur spasial membutuhkan minimal 2 provinsi per komoditas per hari.")
    work["other_mean_t"] = (work["sum_price"] - work["price"]) / (work["count_prov"] - 1)

    feature_frames: list[pd.DataFrame] = []
    warmup_dropped_counts: list[int] = []

    for (commodity, province), grp in work.groupby(["commodity", "province"], sort=False):
        grp = grp.sort_values("date").reset_index(drop=True)
        # Verify continuous 1-day spacing before lag/rolling/shift
        diffs_days = grp["date"].diff().dropna().dt.days
        if not (diffs_days == 1).all():
            raise AssertionError(f"Deret {commodity} - {province} tidak kontinu 1 hari.")

        d = grp["date"]
        p = grp["price"].astype(float)
        obs = grp["is_observed"].to_numpy(dtype=bool)
        other_mean = grp["other_mean_t"].astype(float)

        df_s = pd.DataFrame(
            {
                "feature_date": d,
                "target_date": d.shift(-1),
                "commodity": commodity,
                "province": province,
                "y_price": p.shift(-1),
                "is_observed_target": grp["is_observed"].shift(-1),
            }
        )
        df_s["y_diff"] = df_s["y_price"] - p

        # A. Dasar
        df_s["price_t"] = p
        df_s["lag_1"] = p.shift(1)
        df_s["lag_2"] = p.shift(2)
        df_s["lag_7"] = p.shift(7)
        df_s["roll_mean_7"] = p.rolling(7).mean()
        df_s["roll_std_7"] = p.rolling(7).std(ddof=1)
        df_s["roll_mean_14"] = p.rolling(14).mean()
        df_s["roll_std_14"] = p.rolling(14).std(ddof=1)
        df_s["diff_1"] = p.diff(1)

        # B. Relatif / skala-bebas
        df_s["ratio_roll_mean_7"] = p / df_s["roll_mean_7"]
        df_s["ratio_roll_mean_14"] = p / df_s["roll_mean_14"]
        df_s["pct_change_1"] = (p - df_s["lag_1"]) / df_s["lag_1"]
        df_s["pct_change_7"] = (p - df_s["lag_7"]) / df_s["lag_7"]
        df_s["rel_roll_std_7"] = df_s["roll_std_7"] / df_s["roll_mean_7"]
        df_s["rel_roll_std_14"] = df_s["roll_std_14"] / df_s["roll_mean_14"]

        # C. Persistensi
        streak, last_nz_pct, gap_days = _compute_persistence_arrays(
            d.to_numpy(), p.to_numpy(dtype=np.float64), obs
        )
        df_s["unchanged_streak_days"] = streak
        df_s["last_nonzero_change_pct"] = last_nz_pct

        is_zero_chg = (df_s["diff_1"] == 0).where(df_s["diff_1"].notna()).astype(float)
        df_s["zero_change_share_7"] = is_zero_chg.rolling(7).mean()
        df_s["zero_change_share_14"] = is_zero_chg.rolling(14).mean()
        df_s["zero_change_share_30"] = is_zero_chg.rolling(30).mean()
        df_s["gap_days_since_observed"] = gap_days
        df_s["is_observed_t"] = obs.astype(np.int64)

        # D. Spasial
        df_s["price_ratio_other_provinces"] = p / other_mean
        df_s["other_provinces_pct_change_1"] = (other_mean - other_mean.shift(1)) / other_mean.shift(1)

        # Filter out last row (where target_date is NaT / > max_target_date) and warm-up (< 30 daily changes)
        valid_mask = df_s["target_date"].notna() & df_s["zero_change_share_30"].notna()
        warmup_dropped = int((df_s["target_date"].notna() & ~df_s["zero_change_share_30"].notna()).sum())
        warmup_dropped_counts.append(warmup_dropped)

        df_s = df_s.loc[valid_mask].copy().reset_index(drop=True)
        df_s["is_observed_target"] = df_s["is_observed_target"].astype(bool)

        # E. Kalender target_date (diketahui sebelumnya)
        td = pd.to_datetime(df_s["target_date"])
        df_s["dow_target"] = td.dt.dayofweek.astype(np.int64)
        df_s["month_target"] = td.dt.month.astype(np.int64)
        df_s["month_sin_target"] = np.sin(2.0 * np.pi * df_s["month_target"] / 12.0)
        df_s["month_cos_target"] = np.cos(2.0 * np.pi * df_s["month_target"] / 12.0)
        df_s["dekat_hari_raya_target"] = dekat_hari_raya(td).astype(np.int64)

        df_s["split"] = np.where(
            td <= pd.Timestamp(train_end),
            "train",
            np.where(td <= pd.Timestamp(val_end), "validation", "test"),
        )
        feature_frames.append(df_s)

    features_df = pd.concat(feature_frames, ignore_index=True)

    # Order columns cleanly: metadata + categorical + 29 numeric features
    ordered_cols = list(METADATA_COLUMNS) + list(CATEGORICAL_COLUMNS) + list(FEATURE_COLUMNS)
    features_df = features_df[ordered_cols].copy()

    if not ((features_df["target_date"] - features_df["feature_date"]).dt.days == 1).all():
        raise AssertionError("Ditemukan baris dengan target_date != feature_date + 1 hari.")

    num_mat = features_df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    if np.isnan(num_mat).any():
        raise AssertionError("Ditemukan NaN pada fitur numerik.")
    if not np.isfinite(num_mat).all():
        raise AssertionError("Ditemukan +/-inf pada fitur numerik.")
    if features_df[list(CATEGORICAL_COLUMNS) + list(METADATA_COLUMNS)].isna().any().any():
        raise AssertionError("Ditemukan NaN pada kolom kategorikal atau metadata.")

    for forbidden in ("is_observed_target", "y_price", "y_diff", "feature_date", "target_date", "split"):
        if forbidden in FEATURE_COLUMNS or forbidden in CATEGORICAL_COLUMNS:
            raise AssertionError(f"Kolom metadata '{forbidden}' bocor ke daftar fitur.")

    warmup_per_series = int(warmup_dropped_counts[0]) if warmup_dropped_counts else 0
    return features_df, warmup_per_series


def build_stage2_features(
    panel_df: pd.DataFrame,
    max_target_date: pd.Timestamp = DEFAULT_MAX_TARGET_DATE,
    train_end: pd.Timestamp = TRAIN_END,
    val_start: pd.Timestamp = VAL_START,
    val_end: pd.Timestamp = VAL_END,
    validate_counts: bool = True,
) -> Stage2Result:
    """Build leakage-free Stage 2 feature table up to max_target_date (no test rows)."""
    if pd.Timestamp(max_target_date) > val_end:
        raise ValueError(
            f"Tahap 2 melarang pembuatan baris test: max_target_date ({pd.Timestamp(max_target_date).date()}) > {val_end.date()}."
        )

    features_df, warmup_per_series = _build_features_core(
        panel_df=panel_df,
        max_target_date=pd.Timestamp(max_target_date),
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
    )

    # Mandatory hard assertions
    if (features_df["target_date"] > pd.Timestamp(val_end)).any():
        raise AssertionError("Terdapat baris target_date > 2025-07-02 (kebocoran periode test).")
    if (features_df["split"] == "test").any():
        raise AssertionError("Terdapat baris berlabel split='test' pada Tahap 2.")

    if validate_counts:
        if features_df["feature_date"].min() != FEATURE_START_MIN:
            raise AssertionError(
                f"feature_date paling awal ({features_df['feature_date'].min().date()}) != {FEATURE_START_MIN.date()}."
            )
        if features_df["target_date"].min() != TARGET_START_MIN:
            raise AssertionError(
                f"target_date paling awal ({features_df['target_date'].min().date()}) != {TARGET_START_MIN.date()}."
            )
        counts = features_df.groupby(["commodity", "province", "split"]).size().unstack(fill_value=0)
        if len(counts) != EXPECTED_SERIES_COUNT:
            raise AssertionError(f"Jumlah deret fitur harus {EXPECTED_SERIES_COUNT}, ditemukan {len(counts)}.")
        if not (counts["train"] == EXPECTED_TRAIN_ROWS_PER_SERIES).all():
            raise AssertionError(
                f"Jumlah baris train per deret harus {EXPECTED_TRAIN_ROWS_PER_SERIES}, ditemukan {counts['train'].unique()}."
            )
        if not (counts["validation"] == EXPECTED_VAL_ROWS_PER_SERIES).all():
            raise AssertionError(
                f"Jumlah baris validation per deret harus {EXPECTED_VAL_ROWS_PER_SERIES}, ditemukan {counts['validation'].unique()}."
            )
        if len(features_df) != EXPECTED_FEATURE_PANEL_ROWS:
            raise AssertionError(
                f"Total baris panel fitur harus {EXPECTED_FEATURE_PANEL_ROWS}, ditemukan {len(features_df)}."
            )

    dictionary_df = build_feature_dictionary()
    audit_df = build_feature_audit(features_df)

    return Stage2Result(
        features_df=features_df,
        dictionary_df=dictionary_df,
        audit_df=audit_df,
        warmup_dropped_per_series=warmup_per_series,
    )


def build_full_panel_features(
    panel_df: pd.DataFrame,
    max_target_date: pd.Timestamp = END_DATE,
    train_end: pd.Timestamp = TRAIN_END,
    val_start: pd.Timestamp = VAL_START,
    val_end: pd.Timestamp = VAL_END,
    validate_counts: bool = True,
) -> pd.DataFrame:
    """Build full causal feature table (train + validation + test) for Stage 4 only."""
    features_df, _ = _build_features_core(
        panel_df=panel_df,
        max_target_date=pd.Timestamp(max_target_date),
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
    )

    if validate_counts:
        counts = features_df.groupby(["commodity", "province", "split"]).size().unstack(fill_value=0)
        if len(counts) != EXPECTED_SERIES_COUNT:
            raise AssertionError(f"Jumlah deret fitur lengkap harus {EXPECTED_SERIES_COUNT}, ditemukan {len(counts)}.")
        if not (counts["train"] == EXPECTED_TRAIN_ROWS_PER_SERIES).all():
            raise AssertionError("Jumlah baris train per deret di fitur lengkap tidak sesuai 1022.")
        if not (counts["validation"] == EXPECTED_VAL_ROWS_PER_SERIES).all():
            raise AssertionError("Jumlah baris validation per deret di fitur lengkap tidak sesuai 226.")
        if not (counts["test"] == 225).all():
            raise AssertionError(f"Jumlah baris test per deret harus 225, ditemukan {counts['test'].unique()}.")

    return features_df


def build_feature_dictionary() -> pd.DataFrame:
    df = pd.DataFrame(FEATURE_METADATA_SPEC)
    expected = list(FEATURE_COLUMNS) + list(CATEGORICAL_COLUMNS)
    if list(df["feature"]) != expected:
        raise AssertionError("Daftar fitur di feature_dictionary_stage2 tidak cocok dengan FEATURE_COLUMNS + CATEGORICAL_COLUMNS.")
    return df[["feature", "group", "definition", "window_days", "information_up_to", "dtype"]]


def build_feature_audit(features_df: pd.DataFrame) -> pd.DataFrame:
    """Audit numeric features: missing on train/val and distribution strictly on train only."""
    tr = features_df.loc[features_df["split"] == "train"]
    va = features_df.loc[features_df["split"] == "validation"]

    rows: list[dict[str, object]] = []
    for col in FEATURE_COLUMNS:
        s_tr = tr[col]
        s_va = va[col]
        n_uniq = int(s_tr.nunique(dropna=True))
        rows.append(
            {
                "feature": col,
                "n_missing_train": int(s_tr.isna().sum()),
                "n_missing_val": int(s_va.isna().sum()),
                "min_train": float(s_tr.min()),
                "median_train": float(s_tr.median()),
                "max_train": float(s_tr.max()),
                "n_unique_train": n_uniq,
                "is_constant_train": bool(n_uniq <= 1),
            }
        )
    return pd.DataFrame(rows)


def run_stage2(
    panel_path: Path = DEFAULT_PROCESSED_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_features_path: Path = DEFAULT_FEATURES_OUTPUT_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    validate_counts: bool = True,
) -> Stage2Result:
    """Run full Stage 2 pipeline and write panel_features_10x6.csv + reports."""
    panel_df = load_or_build_panel(
        panel_path=panel_path,
        raw_dir=raw_dir,
        validate_panel=validate_counts,
    )
    res = build_stage2_features(
        panel_df=panel_df,
        max_target_date=DEFAULT_MAX_TARGET_DATE,
        validate_counts=validate_counts,
    )

    output_features_path = Path(output_features_path)
    output_features_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = res.features_df.copy()
    out_df["feature_date"] = pd.to_datetime(out_df["feature_date"]).dt.strftime("%Y-%m-%d")
    out_df["target_date"] = pd.to_datetime(out_df["target_date"]).dt.strftime("%Y-%m-%d")
    out_df.to_csv(output_features_path, index=False)

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    res.dictionary_df.to_csv(reports_dir / "feature_dictionary_stage2.csv", index=False)
    res.audit_df.to_csv(reports_dir / "feature_audit_stage2.csv", index=False)

    return res
