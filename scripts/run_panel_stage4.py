"""Entry point for Stage 4: one-time test set evaluation of all pre-registered strategies."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.panel_data import DEFAULT_PROCESSED_PATH, DEFAULT_REPORTS_DIR  # noqa: E402
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH  # noqa: E402
from src.panel_test import (  # noqa: E402
    DEFAULT_FIGURES_DIR,
    DEFAULT_FULL_FEATURES_PATH,
    DEFAULT_STAGE3_CONFIG_PATH,
    DEFAULT_TEST_PREDICTIONS_PATH,
    HYBRID_COMMODITIES,
    PRIMARY_STRATEGY,
    Stage4Result,
    run_stage4,
)


def write_stage4_summary(
    reports_dir: Path,
    res: Stage4Result,
    full_features_path: Path,
    test_pred_path: Path,
) -> Path:
    summary_path = reports_dir / "panel_stage4_summary.md"
    comp = res.comparison_test_df
    summ = res.summary_df.sort_values(
        ["median_improvement_pct", "n_beats_naive", "median_mape_pct"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    comm_pivot = (
        comp.pivot_table(
            index="commodity",
            columns="strategy",
            values="improvement_pct",
            aggfunc="median",
        )
        .reset_index()
    )

    lines = [
        "# Ringkasan Tahap 4 — Evaluasi Final Test Set (Satu Kali)",
        "",
        "## 1. Protokol Pra-Registrasi & Reproducibility",
        "- Perintah menjalankan ulang: `python scripts/run_panel_stage4.py`",
        f"- Python `{platform.python_version()}`, pandas `{pd.__version__}`, NumPy `{np.__version__}`, "
        f"scikit-learn `{sklearn.__version__}`, XGBoost `{xgboost.__version__}`",
        f"- Runtime total Tahap 4: **{res.runtime_sec:.2f} detik**",
        f"- Strategi utama (dipilih dari Tahap 3): **`{PRIMARY_STRATEGY}`**",
        f"- Strategi sekunder pra-terdaftar: **`selective_hybrid`** (`global_xgb` hanya untuk "
        f"`{', '.join(HYBRID_COMMODITIES)}`; 6 komoditas lain memakai `naive = price_t`).",
        "- Konfigurasi seluruh strategi dimuat persis dari `reports/model_configs_stage3.json` (commit `200e674`) tanpa tuning ulang.",
        f"- Keputusan protokol pra-tetap: seluruh model final di-refit pada **train+validation observed** "
        f"(`target_date <= 2025-07-02` & `is_observed_target=True`, total **{res.n_train_val_observed:,}** baris) "
        f"dengan `n_jobs=1` dan `random_state=42` agar deterministik lintas mesin.",
        f"- Evaluasi test dilakukan **satu kali saja** pada periode `2025-07-03` s.d. `2026-02-12` (`is_observed_target=True`: "
        f"**{res.n_test_observed_per_series}** baris/deret, total **{res.n_test_observed:,}** baris dari `13,500` baris kalender).",
        f"- Fitur lengkap (gitignored): `{full_features_path.relative_to(ROOT_DIR).as_posix() if full_features_path.is_relative_to(ROOT_DIR) else full_features_path}`",
        f"- Prediksi test per baris (gitignored): `{test_pred_path.relative_to(ROOT_DIR).as_posix() if test_pred_path.is_relative_to(ROOT_DIR) else test_pred_path}`",
        "",
        "## 2. Tabel Agregat Performa Test Set (60 Deret Observed)",
        "| Strategi | Median Perbaikan vs Naif (%) | Mean Perbaikan (%) | Deret Menang / 60 | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summ.iterrows():
        lines.append(
            f"| `{r['strategy']}` | **{r['median_improvement_pct']:+.2f}%** | {r['mean_improvement_pct']:+.2f}% | "
            f"{int(r['n_beats_naive'])} / {int(r['n_series'])} | {r['median_mae']:,.2f} | "
            f"{r['median_mape_pct']:.4f}% | {r['median_mase']:.4f} |"
        )

    lines += [
        "",
        "## 3. Median Perbaikan MAE vs Naif (%) per Komoditas di Test Set",
        "| Komoditas | `per_commodity_xgb` | `selective_hybrid` | `global_xgb` | `local_xgb` | `global_ridge` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in comm_pivot.iterrows():
        lines.append(
            f"| `{r['commodity']}` | {r.get('per_commodity_xgb', float('nan')):+.2f}% | "
            f"{r.get('selective_hybrid', float('nan')):+.2f}% | "
            f"{r.get('global_xgb', float('nan')):+.2f}% | "
            f"{r.get('local_xgb', float('nan')):+.2f}% | "
            f"{r.get('global_ridge', float('nan')):+.2f}% |"
        )

    lines += [
        "",
        "## 4. Analisis Error (Hari Raya & Perubahan Harga)",
        "| Strategi | Kondisi | Jumlah Baris | MAE (Rp/kg) | Median Abs Error | MAPE (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in res.error_analysis_df.iterrows():
        lines.append(
            f"| `{r['strategy']}` | `{r['condition']}` | {int(r['n_rows']):,} | "
            f"{r['mae']:,.2f} | {r['median_abs_error']:,.2f} | {r['mape_pct']:.4f}% |"
        )

    lines += [
        "",
        "### 10 Error Absolut Terbesar (`per_commodity_xgb`)",
        "| Komoditas | Provinsi | Tanggal Target | Aktual (Rp) | Prediksi (Rp) | Abs Error (Rp) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for _, r in res.top10_errors_df.iterrows():
        td_str = pd.to_datetime(r["target_date"]).strftime("%Y-%m-%d")
        lines.append(
            f"| `{r['commodity']}` | `{r['province']}` | `{td_str}` | "
            f"{r['y_price']:,.2f} | {r['y_pred']:,.2f} | {r['abs_error']:,.2f} |"
        )

    lines += [
        "",
        "## 5. Top-10 Feature Importance (`global_xgb` Final — Gain)",
        "| Peringkat | Fitur | Gain | Porsi Gain (%) |",
        "|---:|---|---:|---:|",
    ]
    for idx, r in res.feature_importance_df.head(10).iterrows():
        lines.append(
            f"| {idx + 1} | `{r['feature']}` | {r['gain']:.6f} | {r['gain_share_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 6. Figur Artikel (300 DPI)",
        "- `reports/figures/fig_heatmap_improvement_per_commodity.png`",
        "- `reports/figures/fig_heatmap_improvement_hybrid.png`",
        "- `reports/figures/fig_median_improvement_by_commodity.png`",
        "",
        "## 7. Caveat & Pernyataan Kepatuhan Tahap 4",
        "- **Persistensi tinggi komoditas stabil:** pada komoditas dengan *zero-change* tinggi (`beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`), "
        "model kompleks masih cenderung seri atau sedikit kalah dari `naive`, sementara keunggulan konsisten muncul di komoditas volatil.",
        "- **Refit train+validation:** model final di-fit pada gabungan `train + validation observed` setelah seluruh hyperparameter dibekukan di Tahap 3.",
        "- **Selective hybrid:** pilihan 4 komoditas (`cabai_merah`, `cabai_rawit`, `telur_ayam`, `bawang_merah`) ditetapkan di muka dari validation Tahap 3 sebelum test dibuka.",
        "- **Asumsi spasial & kualitas sumber:** fitur spasial mengasumsikan harga 5 provinsi lain pada hari `t` tersedia saat prediksi `t+1`; file sumber `Cleaned_After_Imputation` mengandung nilai pecahan dari sumber.",
        "- **Test set dievaluasi tepat satu kali** dalam satu eksekusi tanpa tuning ulang atau seleksi strategi berbasis hasil test.",
    ]

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tahap 4: Evaluasi final test set (sekali) untuk seluruh strategi pra-terdaftar."
    )
    parser.add_argument("--panel-path", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--stage2-features-path", type=Path, default=DEFAULT_FEATURES_OUTPUT_PATH)
    parser.add_argument("--full-features-path", type=Path, default=DEFAULT_FULL_FEATURES_PATH)
    parser.add_argument("--stage3-config-path", type=Path, default=DEFAULT_STAGE3_CONFIG_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--output-test-pred", type=Path, default=DEFAULT_TEST_PREDICTIONS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_stage4(
        panel_path=args.panel_path,
        stage2_features_path=args.stage2_features_path,
        full_features_path=args.full_features_path,
        stage3_config_path=args.stage3_config_path,
        reports_dir=args.reports_dir,
        figures_dir=args.figures_dir,
        output_test_pred_path=args.output_test_pred,
        validate_counts=True,
    )
    summary_path = write_stage4_summary(
        reports_dir=args.reports_dir,
        res=res,
        full_features_path=args.full_features_path,
        test_pred_path=args.output_test_pred,
    )
    print(f"Train+Val observed : {res.n_train_val_observed:,}")
    print(f"Test observed      : {res.n_test_observed:,} ({res.n_test_observed_per_series}/series)")
    print(f"Total runtime      : {res.runtime_sec:.2f}s")
    print(f"Summary            : {summary_path}")


if __name__ == "__main__":
    main()
