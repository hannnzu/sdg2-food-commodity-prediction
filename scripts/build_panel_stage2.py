"""Entry point for Stage 2: build leakage-free 10x6 feature panel and audit reports."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.panel_data import DEFAULT_PROCESSED_PATH, DEFAULT_RAW_DIR, DEFAULT_REPORTS_DIR  # noqa: E402
from src.panel_features import (  # noqa: E402
    CATEGORICAL_COLUMNS,
    DEFAULT_FEATURES_OUTPUT_PATH,
    DEFAULT_MAX_TARGET_DATE,
    EXPECTED_FEATURE_PANEL_ROWS,
    EXPECTED_SERIES_COUNT,
    EXPECTED_TOTAL_ROWS_PER_SERIES,
    EXPECTED_TRAIN_ROWS_PER_SERIES,
    EXPECTED_VAL_ROWS_PER_SERIES,
    FEATURE_COLUMNS,
    FEATURE_START_MIN,
    METADATA_COLUMNS,
    TARGET_START_MIN,
    TRAIN_END,
    VAL_START,
    run_stage2,
)


def write_stage2_summary(
    reports_dir: Path,
    features_df: pd.DataFrame,
    dictionary_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    warmup_dropped: int,
    output_path: Path,
) -> Path:
    summary_path = reports_dir / "panel_stage2_summary.md"

    n_train = int((features_df["split"] == "train").sum())
    n_val = int((features_df["split"] == "validation").sum())
    n_total = int(len(features_df))
    n_series = int(features_df[["commodity", "province"]].drop_duplicates().shape[0])

    n_missing_total = int(audit_df["n_missing_train"].sum() + audit_df["n_missing_val"].sum())
    const_feats = audit_df.loc[audit_df["is_constant_train"], "feature"].tolist()

    group_counts = (
        dictionary_df.groupby("group", sort=False)
        .agg(jumlah_fitur=("feature", "count"), info_sampai=("information_up_to", "first"))
        .reset_index()
    )

    lines = [
        "# Ringkasan Tahap 2 — Feature Engineering Panel 10x6 (Anti-Leakage)",
        "",
        "## 1. Reproducibility & Environment",
        "- Perintah menjalankan ulang: `python scripts/build_panel_stage2.py`",
        f"- Python: `{platform.python_version()}`",
        f"- pandas: `{pd.__version__}`",
        f"- NumPy: `{np.__version__}`",
        "",
        "## 2. Konfirmasi Dimensi, Warm-Up, & Split",
        f"- Jumlah deret komoditas-provinsi: **{n_series}** (ekspektasi: {EXPECTED_SERIES_COUNT})",
        f"- Baris warm-up yang dibuang per deret (`feature_date` `2022-01-01` s.d. `2022-01-30`): **{warmup_dropped}** hari "
        f"(total {warmup_dropped * n_series:,} baris) karena fitur terpanjang `zero_change_share_30` memerlukan 30 perubahan harian.",
        f"- Rentang `feature_date`: `{FEATURE_START_MIN.strftime('%Y-%m-%d')}` s.d. `2025-07-01`",
        f"- Rentang `target_date`: `{TARGET_START_MIN.strftime('%Y-%m-%d')}` s.d. `{DEFAULT_MAX_TARGET_DATE.strftime('%Y-%m-%d')}`",
        f"- Train (`target_date` `2022-02-01` s.d. `{TRAIN_END.strftime('%Y-%m-%d')}`): **{EXPECTED_TRAIN_ROWS_PER_SERIES:,}** baris/deret "
        f"(total **{n_train:,}** baris)",
        f"- Validation (`target_date` `{VAL_START.strftime('%Y-%m-%d')}` s.d. `{DEFAULT_MAX_TARGET_DATE.strftime('%Y-%m-%d')}`): "
        f"**{EXPECTED_VAL_ROWS_PER_SERIES:,}** baris/deret (total **{n_val:,}** baris)",
        f"- Total panel fitur: **{EXPECTED_TOTAL_ROWS_PER_SERIES:,}** baris/deret (**{n_total:,}** baris, ekspektasi: {EXPECTED_FEATURE_PANEL_ROWS:,})",
        f"- Path panel fitur (gitignored): `{output_path.relative_to(ROOT_DIR).as_posix() if output_path.is_relative_to(ROOT_DIR) else output_path}`",
        "",
        "## 3. Daftar Grup Fitur & Metadata",
        f"- Total fitur: **{len(FEATURE_COLUMNS)}** fitur numerik + **{len(CATEGORICAL_COLUMNS)}** kategorikal (`commodity`, `province`) "
        f"+ **{len(METADATA_COLUMNS)}** kolom metadata terpisah (`{', '.join(METADATA_COLUMNS)}`).",
        "",
        "| Grup Fitur | Jumlah Fitur | Batas Informasi (`information_up_to`) |",
        "|---|---:|---|",
    ]
    for _, r in group_counts.iterrows():
        lines.append(f"| `{r['group']}` | {int(r['jumlah_fitur'])} | `{r['info_sampai']}` |")

    lines += [
        "",
        "## 4. Asumsi Fitur Spasial",
        "- Untuk fitur `price_ratio_other_provinces` dan `other_provinces_pct_change_1`, **diasumsikan harga komoditas yang sama di 5 provinsi Jawa lainnya pada hari `t` sudah tersedia pada saat prediksi harga `t + 1` dibuat**.",
        "",
        "## 5. Audit Fitur & Kepatuhan Tahap 2",
        f"- Total missing values pada fitur numerik (train + validation): **{n_missing_total}**",
        f"- Fitur konstan pada split train (`n_unique_train <= 1`): **{const_feats if const_feats else 'Tidak ada (0 fitur)'}**",
        "- **Baris periode test (`target_date > 2025-07-02`) TIDAK dibuat sama sekali** pada tahap ini.",
        "- **Tidak ada scaling, encoding kategorikal, korelasi fitur-target, seleksi fitur berbasis performa, maupun pelatihan/tuning model** pada Tahap 2.",
        "- **Tidak ada fitur cuaca** (sesuai arahan auditor) dan nilai pecahan sumber dibiarkan apa adanya tanpa pembulatan.",
        "- **Catatan untuk Tahap 3:** kolom kategorikal `commodity` dan `province` disimpan sebagai string mentah (belum di-encode); "
        "encoding (mis. one-hot / target / categorical split) dan scaling fitur numerik akan diputuskan di Tahap 3 berdasarkan split `train` saja.",
    ]

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tahap 2: Membangun fitur anti-leakage untuk panel 10x6 (train + validation)."
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help="Path CSV panel Tahap 1 (default: data/processed/panel_10x6.csv).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Direktori raw fallback bila panel_10x6.csv belum ada.",
    )
    parser.add_argument(
        "--output-features",
        type=Path,
        default=DEFAULT_FEATURES_OUTPUT_PATH,
        help="Path output CSV panel fitur (default: data/processed/panel_features_10x6.csv).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Direktori output laporan Tahap 2.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_stage2(
        panel_path=args.panel_path,
        raw_dir=args.raw_dir,
        output_features_path=args.output_features,
        reports_dir=args.reports_dir,
        validate_counts=True,
    )
    summary_path = write_stage2_summary(
        reports_dir=args.reports_dir,
        features_df=res.features_df,
        dictionary_df=res.dictionary_df,
        audit_df=res.audit_df,
        warmup_dropped=res.warmup_dropped_per_series,
        output_path=args.output_features,
    )
    n_tr = int((res.features_df["split"] == "train").sum())
    n_va = int((res.features_df["split"] == "validation").sum())
    print(f"Feature panel rows : {len(res.features_df):,} (train={n_tr:,}, val={n_va:,})")
    print(f"Numeric features   : {len(FEATURE_COLUMNS)} | Categorical: {len(CATEGORICAL_COLUMNS)}")
    print(f"Summary            : {summary_path}")


if __name__ == "__main__":
    main()
