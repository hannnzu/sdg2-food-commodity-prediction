"""Entry point for Stage 1: build the 10x6 daily panel and naive validation baseline."""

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

from src.panel_data import (  # noqa: E402
    DEFAULT_PROCESSED_PATH,
    DEFAULT_RAW_DIR,
    DEFAULT_REPORTS_DIR,
    END_DATE,
    EXPECTED_CALENDAR_DAYS,
    EXPECTED_SERIES_COUNT,
    EXPECTED_TOTAL_ROWS,
    START_DATE,
    TEST_START,
    TRAIN_END,
    VAL_END,
    VAL_START,
    run_stage1,
)


def write_stage1_summary(
    reports_dir: Path,
    panel_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    naive_df: pd.DataFrame,
    panel_path: Path,
) -> Path:
    summary_path = reports_dir / "panel_stage1_summary.md"

    n_series = int(len(audit_df))
    total_rows = int(len(panel_df))
    date_min = pd.to_datetime(panel_df["date"]).min().strftime("%Y-%m-%d")
    date_max = pd.to_datetime(panel_df["date"]).max().strftime("%Y-%m-%d")

    ffill_per_comm = (
        audit_df.groupby("commodity", sort=False)
        .agg(
            source_rows=("source_rows", "first"),
            observed_rows=("observed_rows", "first"),
            ffilled_rows_per_series=("ffilled_rows", "first"),
            ffilled_rows_total_6prov=("ffilled_rows", "sum"),
            ffilled_pct=("ffilled_pct", "first"),
            fractional_values_6prov=("fractional_value_count", "sum"),
        )
        .reset_index()
    )

    med_mape_all = float(naive_df["mape_observed_pct"].median())
    min_row = naive_df.loc[naive_df["mape_observed_pct"].idxmin()]
    max_row = naive_df.loc[naive_df["mape_observed_pct"].idxmax()]

    comm_mape = (
        naive_df.groupby("commodity", sort=False)
        .agg(
            median_mape_observed_pct=("mape_observed_pct", "median"),
            min_mape_observed_pct=("mape_observed_pct", "min"),
            max_mape_observed_pct=("mape_observed_pct", "max"),
            median_mae_observed_rp=("mae_observed", "median"),
        )
        .reset_index()
        .sort_values("median_mape_observed_pct")
    )

    lines = [
        "# Ringkasan Tahap 1 — Panel Data 10x6 & Baseline Naif (Validation)",
        "",
        "## 1. Reproducibility & Environment",
        "- Perintah menjalankan ulang: `python scripts/build_panel_stage1.py`",
        f"- Python: `{platform.python_version()}`",
        f"- pandas: `{pd.__version__}`",
        f"- NumPy: `{np.__version__}`",
        "",
        "## 2. Konfirmasi Panel 10x6",
        f"- Jumlah deret komoditas-provinsi: **{n_series}** (ekspektasi: {EXPECTED_SERIES_COUNT})",
        f"- Jumlah hari kalender kontinu per deret: **{EXPECTED_CALENDAR_DAYS}** (`{START_DATE.strftime('%Y-%m-%d')}` s.d. `{END_DATE.strftime('%Y-%m-%d')}`)",
        f"- Total baris panel: **{total_rows:,}** (ekspektasi: {EXPECTED_TOTAL_ROWS:,})",
        f"- Rentang tanggal aktual panel: `{date_min}` s.d. `{date_max}`",
        f"- Path panel (gitignored): `{panel_path.relative_to(ROOT_DIR).as_posix() if panel_path.is_relative_to(ROOT_DIR) else panel_path}`",
        "- Split kronologis berbasis `target_date`:",
        f"  - Train: `{START_DATE.strftime('%Y-%m-%d')}` s.d. `{TRAIN_END.strftime('%Y-%m-%d')}`",
        f"  - Validation: `{VAL_START.strftime('%Y-%m-%d')}` s.d. `{VAL_END.strftime('%Y-%m-%d')}` (226 hari kalender)",
        f"  - Test: `{TEST_START.strftime('%Y-%m-%d')}` s.d. `{END_DATE.strftime('%Y-%m-%d')}` (**DIKUNCI / tidak dievaluasi**)",
        "",
        "## 3. Ringkasan Baris Forward-Fill per Komoditas",
        "| Komoditas | Baris Sumber | Observed / Deret | Ffill / Deret | Total Ffill (6 Prov) | Ffill (%) | Nilai Pecahan Sumber (6 Prov) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in ffill_per_comm.iterrows():
        lines.append(
            f"| `{r['commodity']}` | {int(r['source_rows'])} | {int(r['observed_rows'])} | "
            f"{int(r['ffilled_rows_per_series'])} | {int(r['ffilled_rows_total_6prov'])} | "
            f"{r['ffilled_pct']:.2f}% | {int(r['fractional_values_6prov'])} |"
        )

    lines += [
        "",
        "## 4. Ringkasan Baseline Naif Validation (Versi `observed`)",
        f"- Median MAPE observed antar-60 deret: **{med_mape_all:.4f}%**",
        f"- Rentang MAPE observed antar-60 deret: **{min_row['mape_observed_pct']:.4f}%** s.d. **{max_row['mape_observed_pct']:.4f}%**",
        f"- Deret termudah (MAPE observed terendah): **`{min_row['commodity']}` — `{min_row['province']}`** "
        f"(MAPE `{min_row['mape_observed_pct']:.4f}%`, MAE `Rp {min_row['mae_observed']:,.2f}`)",
        f"- Deret tersulit (MAPE observed tertinggi): **`{max_row['commodity']}` — `{max_row['province']}`** "
        f"(MAPE `{max_row['mape_observed_pct']:.4f}%`, MAE `Rp {max_row['mae_observed']:,.2f}`)",
        "",
        "### Median MAPE Observed per Komoditas (Diurutkan Termudah -> Tersulit)",
        "| Komoditas | Median MAPE (%) | Min MAPE (%) | Max MAPE (%) | Median MAE (Rp/kg) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in comm_mape.iterrows():
        lines.append(
            f"| `{r['commodity']}` | {r['median_mape_observed_pct']:.4f}% | "
            f"{r['min_mape_observed_pct']:.4f}% | {r['max_mape_observed_pct']:.4f}% | "
            f"{r['median_mae_observed_rp']:,.2f} |"
        )

    lines += [
        "",
        "## 5. Caveat Kualitas Data (`Cleaned_After_Imputation`)",
        f"- Seluruh 10 file sumber berasal dari folder `Cleaned_After_Imputation` dan seluruhnya mengandung nilai pecahan "
        f"({int(ffill_per_comm['fractional_values_6prov'].min())} s.d. {int(ffill_per_comm['fractional_values_6prov'].max())} "
        f"entri pecahan per komoditas di 6 provinsi Jawa, total {int(audit_df['fractional_value_count'].sum()):,} entri pecahan). "
        "Hal ini mengindikasikan sebagian nilai di file sumber kemungkinan telah diimputasi sebelumnya oleh penyedia dataset dengan metode yang tidak terdokumentasi.",
        "- Data sumber ini **tidak boleh diklaim sebagai data mentah murni**; nilai `is_observed = True` berarti tanggal tersebut tercatat "
        "di file `Cleaned_After_Imputation`, sedangkan `is_observed = False` menandai hari kalender tambahan hasil `reindex` + `forward-fill` internal.",
        "",
        "## 6. Pernyataan Kepatuhan Tahap 1",
        "- **Metrik test set TIDAK dihitung** dan data periode test (`2025-07-03` s.d. `2026-02-12`) tidak digunakan untuk keputusan apa pun.",
        "- **Tidak ada model ML/DL yang dilatih**, tidak ada feature engineering, scaling, encoding, interpolasi, atau backfill pada tahap ini.",
        "- **Anomali / catatan:** pada sebagian deret komoditas stabil (seperti `beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`), "
        "`pct_zero_change_observed` tinggi dan nilai pecahan sumber sudah muncul sebelum `forward-fill`. Perlakuan/validitas statistik terhadap "
        "nilai pecahan tersebut menunggu arahan auditor sebelum memasuki Tahap 2.",
    ]

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tahap 1: Membangun panel 10x6 dan menghitung baseline naif validation."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Direktori sumber 10 CSV pasar tradisional Cleaned_After_Imputation.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Direktori output laporan (panel_audit.csv, naive_val_scores.csv, panel_stage1_summary.md).",
    )
    parser.add_argument(
        "--output-panel",
        type=Path,
        default=DEFAULT_PROCESSED_PATH,
        help="Path output CSV panel panjang (default: data/processed/panel_10x6.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_stage1(
        raw_dir=args.raw_dir,
        output_panel_path=args.output_panel,
        reports_dir=args.reports_dir,
        validate_audit=True,
    )
    summary_path = write_stage1_summary(
        reports_dir=args.reports_dir,
        panel_df=result.panel_df,
        audit_df=result.audit_df,
        naive_df=result.naive_val_df,
        panel_path=args.output_panel,
    )
    med_mape = float(result.naive_val_df["mape_observed_pct"].median())
    print(f"Panel rows : {len(result.panel_df):,}")
    print(f"Series     : {len(result.audit_df)}")
    print(f"Median MAPE (observed val): {med_mape:.4f}%")
    print(f"Summary    : {summary_path}")


if __name__ == "__main__":
    main()
