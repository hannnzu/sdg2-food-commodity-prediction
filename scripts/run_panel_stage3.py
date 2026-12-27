"""Entry point for Stage 3: train-CV tuning and validation strategy comparison."""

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

from src.panel_data import DEFAULT_REPORTS_DIR  # noqa: E402
from src.panel_features import DEFAULT_FEATURES_OUTPUT_PATH  # noqa: E402
from src.panel_models import (  # noqa: E402
    DEFAULT_VAL_PREDICTIONS_PATH,
    Stage3Result,
    run_stage3,
)


def write_stage3_summary(
    reports_dir: Path,
    res: Stage3Result,
    val_pred_path: Path,
) -> Path:
    summary_path = reports_dir / "panel_stage3_summary.md"
    comp = res.comparison_val_df
    summ = res.summary_df.sort_values(
        ["median_improvement_pct", "n_beats_naive", "median_mape_pct"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    rec_strat = res.recommended_strategy
    rec_sub = comp.loc[comp["strategy"] == rec_strat]
    best_series = rec_sub.loc[rec_sub["improvement_pct"].idxmax()]
    worst_series = rec_sub.loc[rec_sub["improvement_pct"].idxmin()]

    comm_pivot = (
        comp.pivot_table(
            index="commodity",
            columns="strategy",
            values="improvement_pct",
            aggfunc="median",
        )
        .reset_index()
    )

    n_tr = int(res.configs_dict["n_train_observed_total"])
    n_va = int(res.configs_dict["n_val_observed_total"])

    lines = [
        "# Ringkasan Tahap 3 — Perbandingan Strategi Model (Validation Observed)",
        "",
        "## 1. Reproducibility & Protokol",
        "- Perintah menjalankan ulang: `python scripts/run_panel_stage3.py`",
        f"- Python `{platform.python_version()}`, pandas `{pd.__version__}`, NumPy `{np.__version__}`, "
        f"scikit-learn `{sklearn.__version__}`, XGBoost `{xgboost.__version__}`",
        f"- Runtime total Tahap 3: **{res.runtime_sec:.2f} detik**",
        f"- Jumlah baris latih (`split='train'` & `is_observed_target=True`): **{n_tr:,}** baris total "
        f"(**{n_tr // 60}** baris per deret, identik untuk semua 4 strategi).",
        f"- Jumlah baris evaluasi validation (`split='validation'` & `is_observed_target=True`): **{n_va:,}** baris total "
        f"(**{n_va // 60}** baris per deret).",
        "- Tuning dilakukan **hanya** menggunakan 3-fold chronological `TimeSeriesSplit` berbasis `target_date` di dalam `train` observed "
        "dengan kriteria seleksi: median antar-60 deret dari `(MAE CV model / MAE CV naif)`.",
        f"- Prediksi per baris validation disimpan (gitignored) di: `{val_pred_path.relative_to(ROOT_DIR).as_posix() if val_pred_path.is_relative_to(ROOT_DIR) else val_pred_path}`",
        "",
        "## 2. Konfigurasi Terpilih per Strategi (dari CV Train)",
        "| Strategi | Target | Jumlah Model | Parameter Terpilih | CV Median Ratio vs Naif |",
        "|---|---|---:|---|---:|",
    ]
    for _, r in summ.iterrows():
        s_name = str(r["strategy"])
        s_cfg = res.configs_dict["strategies"][s_name]  # type: ignore[index]
        lines.append(
            f"| `{s_name}` | `{s_cfg['target']}` | {s_cfg['n_models']} | "
            f"`{r['selected_config']}` | {r['cv_median_mae_ratio_vs_naive']:.5f} |"
        )

    lines += [
        "",
        "## 3. Tabel Agregat Performa Validation (60 Deret Observed)",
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
        "## 4. Median Perbaikan MAE vs Naif (%) per Komoditas",
        "| Komoditas | `local_xgb` | `global_xgb` | `per_commodity_xgb` | `global_ridge` |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in comm_pivot.iterrows():
        lines.append(
            f"| `{r['commodity']}` | {r.get('local_xgb', float('nan')):+.2f}% | "
            f"{r.get('global_xgb', float('nan')):+.2f}% | "
            f"{r.get('per_commodity_xgb', float('nan')):+.2f}% | "
            f"{r.get('global_ridge', float('nan')):+.2f}% |"
        )

    lines += [
        "",
        "## 5. Rekomendasi Strategi & Analisis Deret Terbaik/Terburuk",
        f"- **Rekomendasi strategi (berdasarkan kriteria prategas):** **`{rec_strat}`** "
        f"(median perbaikan `{summ.loc[0, 'median_improvement_pct']:+.2f}%`, menang di "
        f"`{int(summ.loc[0, 'n_beats_naive'])} / 60` deret, median MAPE `{summ.loc[0, 'median_mape_pct']:.4f}%`). "
        "*Keputusan akhir strategi untuk Tahap 4 tetap berada di auditor.*",
        f"- **Deret terbaik (`{rec_strat}`):** `{best_series['commodity']}` — `{best_series['province']}` "
        f"(perbaikan `{best_series['improvement_pct']:+.2f}%`, MAE `{best_series['mae']:,.2f}` vs Naif `{best_series['naive_mae']:,.2f}`).",
        f"- **Deret terburuk (`{rec_strat}`):** `{worst_series['commodity']}` — `{worst_series['province']}` "
        f"(perbaikan `{worst_series['improvement_pct']:+.2f}%`, MAE `{worst_series['mae']:,.2f}` vs Naif `{worst_series['naive_mae']:,.2f}`).",
        "",
        "## 6. Caveat & Kepatuhan Tahap 3",
        "- **Persistensi komoditas stabil:** pada komoditas dengan *zero-change* sangat tinggi (`beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`), "
        "model regresi cenderung seri atau sedikit kalah dari naif karena variasi harian hampir nol.",
        "- **Target `y_pct` untuk pooling:** diperlukan agar komoditas berskala Rp 13 rb/kg dan Rp 140 rb/kg dapat di-pool dalam satu model global/per-komoditas tanpa didominasi komoditas berharga tinggi.",
        "- **Asumsi spasial & nilai pecahan:** fitur spasial mengasumsikan harga 5 provinsi lain pada hari `t` tersedia saat prediksi `t+1`; nilai pecahan `Cleaned_After_Imputation` dibiarkan apa adanya.",
        "- **Periode test (`2025-07-03` s.d. `2026-02-12`) TIDAK disentuh sama sekali**, tuning hanya memakai CV di `train`, dan validation hanya dievaluasi satu kali per strategi.",
    ]

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tahap 3: Perbandingan 4 strategi model pada validation observed."
    )
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_OUTPUT_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--output-val-pred", type=Path, default=DEFAULT_VAL_PREDICTIONS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_stage3(
        features_path=args.features_path,
        naive_scores_path=args.reports_dir / "naive_val_scores.csv",
        reports_dir=args.reports_dir,
        output_val_pred_path=args.output_val_pred,
        validate_stage1_match=True,
    )
    summary_path = write_stage3_summary(
        reports_dir=args.reports_dir,
        res=res,
        val_pred_path=args.output_val_pred,
    )
    print(f"Recommended strategy : {res.recommended_strategy}")
    print(f"Total runtime        : {res.runtime_sec:.2f}s")
    print(f"Summary              : {summary_path}")


if __name__ == "__main__":
    main()
