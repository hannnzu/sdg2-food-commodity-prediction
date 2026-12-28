"""Entry point for Stage 6 experiment: two-stage change-detection gating.

Validation-only experiment. The locked test period is never built, evaluated,
or used for any selection decision.
"""

from __future__ import annotations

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
from src.panel_two_stage import (  # noqa: E402
    DEFAULT_VAL_PREDICTIONS_PATH,
    VARIANTS,
    Stage6Result,
    run_stage6,
)


def write_stage6_summary(reports_dir: Path, res: Stage6Result) -> Path:
    cfg = res.config_dict
    overall = res.summary_df.loc[res.summary_df["level"] == "overall"].set_index(
        "variant"
    )
    comp = res.comparators_df.set_index("strategy")
    metrics = res.classifier_metrics_df.loc[
        res.classifier_metrics_df["section"] == "metrics"
    ].set_index("split")
    err = res.error_analysis_df.pivot(
        index="strategy", columns="day_type", values="mae"
    )
    curve = res.cv_threshold_df
    any_success = any(res.success.values())

    lines = [
        "# Ringkasan Tahap 6 (Eksperimen) — Model Dua Tahap Deteksi Perubahan",
        "",
        "## 1. Hipotesis",
        "Model regresi mengalahkan naif pada hari harga berubah tetapi membayar error "
        "kecil pada hari harga tidak berubah. Eksperimen ini menggeneralisasi hybrid "
        "selektif Tahap 4 dari level komoditas ke level hari: klasifikator global "
        "memprediksi probabilitas harga berubah besok; regresor `global_xgb` hanya "
        "dipakai bila probabilitas mencapai threshold terpilih, selain itu prediksi "
        "naif (harga besok = harga hari ini).",
        "",
        "## 2. Protokol (pra-terdaftar)",
        "- Perintah menjalankan ulang: `python scripts/run_panel_stage6.py`",
        f"- Python `{platform.python_version()}`, pandas `{pd.__version__}`, NumPy "
        f"`{np.__version__}`, scikit-learn `{sklearn.__version__}`, XGBoost "
        f"`{xgboost.__version__}`",
        f"- Runtime total: **{res.runtime_sec:.2f} detik**",
        f"- Training hanya train observed (**{cfg['n_train_observed']:,}** baris); "
        f"evaluasi hanya validation observed (**{cfg['n_val_observed']:,}** baris, "
        "217/deret), dievaluasi satu kali setelah konfigurasi dan threshold terkunci.",
        "- Fitur klasifikator dan regresor identik daftar fitur `global_xgb` Tahap 3 "
        "(20 fitur relatif/persistensi/spasial/kalender + one-hot commodity/province); "
        "tidak ada fitur baru.",
        "- Regresor memakai konfigurasi `global_xgb` persis dari "
        "`reports/model_configs_stage3.json`, dilatih pada seluruh train observed.",
        f"- Klasifikator terpilih dari Brier score out-of-fold CV kronologis di train: "
        f"`{cfg['classifier']['selected_params']}` (grid max_depth [2,3] × "
        "learning_rate [0,03,0,05]); `scale_pos_weight` dihitung per fold training, "
        f"nilai final {cfg['classifier']['scale_pos_weight_final']:.4f}.",
        f"- Threshold terpilih **{cfg['threshold_selected']:.2f}** dari grid "
        "0,05–0,95 berdasarkan mean improvement antar-60 deret pada prediksi "
        "out-of-fold CV di train (seri dimenangkan threshold lebih tinggi).",
        "- Seed 42, `n_jobs=1` untuk semua fit XGBoost.",
        f"- **Test tidak disentuh**: tidak ada baris test yang dibuat/dievaluasi; "
        f"`target_date` maksimum yang diproses {cfg['max_target_date_processed']}. "
        "Hasil test Tahap 4 tidak dipakai untuk memilih konfigurasi/threshold/varian.",
        "",
        "## 3. Kurva Threshold Out-of-Fold (CV di Train)",
        "| Threshold | Mean Improvement (%) | Median Improvement (%) | Deret Menang | Aktivasi Gate |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, r in curve.iterrows():
        marker = " ← terpilih" if float(r["threshold"]) == cfg["threshold_selected"] else ""
        lines.append(
            f"| {r['threshold']:.2f}{marker} | {r['mean_improvement_pct']:+.2f} | "
            f"{r['median_improvement_pct']:+.2f} | {int(r['n_series_beats_naive'])}/60 | "
            f"{r['gate_activation_rate'] * 100:.1f}% |"
        )

    lines += [
        "",
        "## 4. Hasil Validation (Observed, 60 Deret)",
        "| Strategi | Median Improvement (%) | Mean Improvement (%) | Deret Menang | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE | Aktivasi Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("naive", "global_xgb", "per_commodity_xgb", "selective_hybrid"):
        r = comp.loc[name]
        lines.append(
            f"| {name} | {r['median_improvement_pct']:+.2f} | "
            f"{r['mean_improvement_pct']:+.2f} | {int(r['n_beats_naive'])}/60 | "
            f"{r['median_mae']:.2f} | {r['median_mape_pct']:.4f} | "
            f"{r['median_mase']:.4f} | — |"
        )
    for variant in VARIANTS:
        r = overall.loc[variant]
        lines.append(
            f"| {variant} | {r['median_improvement_pct']:+.2f} | "
            f"{r['mean_improvement_pct']:+.2f} | {int(r['n_beats_naive'])}/60 | "
            f"{r['median_mae']:.2f} | {r['median_mape_pct']:.4f} | "
            f"{r['median_mase']:.4f} | {r['gate_activation_rate'] * 100:.1f}% |"
        )
    lines += [
        "",
        "Pembanding naive/global/per-commodity/hybrid berasal dari artefak Tahap 3 "
        "ter-commit; hybrid diturunkan persis dari aturan pra-terdaftarnya "
        "(global hanya cabai_merah, cabai_rawit, telur_ayam, bawang_merah).",
        "",
        "### Aktivasi gate dan improvement median per komoditas",
        "| Komoditas | two_stage_global aktivasi | two_stage_global median imp. (%) | two_stage_hybrid_scope aktivasi | two_stage_hybrid_scope median imp. (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    comm = res.summary_df.loc[res.summary_df["level"] == "commodity"]
    for commodity in comm["commodity"].unique():
        g = comm.loc[
            (comm["variant"] == "two_stage_global") & (comm["commodity"] == commodity)
        ].iloc[0]
        h = comm.loc[
            (comm["variant"] == "two_stage_hybrid_scope")
            & (comm["commodity"] == commodity)
        ].iloc[0]
        lines.append(
            f"| {commodity} | {g['gate_activation_rate'] * 100:.1f}% | "
            f"{g['median_improvement_pct']:+.2f} | "
            f"{h['gate_activation_rate'] * 100:.1f}% | "
            f"{h['median_improvement_pct']:+.2f} |"
        )

    lines += [
        "",
        "## 5. Metrik Klasifikator",
        "| Split | Brier Score | Log Loss | AUC | Prevalensi Berubah | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("cv_oof", "validation"):
        r = metrics.loc[split_name]
        lines.append(
            f"| {split_name} | {r['brier_score']:.4f} | {r['log_loss']:.4f} | "
            f"{r['auc']:.4f} | {r['prevalence_change'] * 100:.1f}% | {int(r['n']):,} |"
        )
    lines += [
        "",
        "Kalibrasi per desil probabilitas di validation tersedia di "
        "`reports/two_stage_classifier_metrics.csv` (section "
        "`calibration_validation`).",
        "",
        "## 6. Error Analysis Hari Berubah vs Tidak Berubah (Validation Observed)",
        "| Strategi | MAE Hari Berubah (Rp/kg) | MAE Hari Tidak Berubah (Rp/kg) |",
        "|---|---:|---:|",
    ]
    for name in ("naive", "selective_hybrid", "two_stage_global", "two_stage_hybrid_scope"):
        lines.append(
            f"| {name} | {err.loc[name, 'price_changed']:.2f} | "
            f"{err.loc[name, 'price_unchanged']:.2f} |"
        )

    crit = cfg["success_criteria"]
    lines += [
        "",
        "## 7. Kriteria Keberhasilan (Ditetapkan Sebelum Jalan)",
        f"Syarat: mean improvement > hybrid ({crit['mean_improvement_gt_hybrid_pct']:+.2f}%), "
        f"menang >= {crit['n_beats_naive_gte']}/60 deret, dan median improvement "
        f">= hybrid ({crit['median_improvement_gte_hybrid_pct']:+.2f}%).",
        "",
    ]
    for variant in VARIANTS:
        verdict = "TERPENUHI" if res.success[variant] else "TIDAK terpenuhi"
        lines.append(f"- `{variant}`: **{verdict}**.")
    lines += [
        "",
        (
            "**Kesimpulan: eksperimen berhasil menguatkan artikel** pada level "
            "validation sesuai kriteria pra-terdaftar."
            if any_success
            else "**Kesimpulan: eksperimen TIDAK memenuhi kriteria keberhasilan** "
            "pra-terdaftar di validation. Hasil ini dilaporkan apa adanya; tidak ada "
            "pencarian threshold/konfigurasi baru di luar protokol, dan model inti "
            "artikel tetap hybrid selektif Tahap 4."
        ),
        "",
        "## 8. Caveat",
        "- Klaim eksperimen ini hanya sebatas validation observed; test tidak "
        "dievaluasi, sehingga tidak ada klaim performa test untuk model dua tahap.",
        "- Threshold dan konfigurasi dipilih dari CV di dalam train; validation "
        "dipakai satu kali untuk evaluasi, bukan seleksi.",
        "- Regresor final dilatih ulang dengan `n_jobs=1`; angka global/hybrid "
        "pembanding tetap artefak Tahap 3, sehingga selisih kecil akibat "
        "determinisme lintas mesin mungkin ada pada error analysis per baris.",
        "- Asumsi fitur spasial sama seperti Tahap 2–4: harga provinsi Jawa lain "
        "pada hari t diasumsikan tersedia saat memprediksi t+1.",
        "- Dataset berasal dari folder `Cleaned_After_Imputation` dengan metode "
        "imputasi penyedia yang tidak terdokumentasi; caveat Tahap 1–4 tetap berlaku.",
        "",
    ]

    summary_path = Path(reports_dir) / "panel_stage6_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def main() -> None:
    res = run_stage6()
    summary_path = write_stage6_summary(DEFAULT_REPORTS_DIR, res)
    overall = res.summary_df.loc[res.summary_df["level"] == "overall"]
    print(overall.to_string(index=False))
    print(f"Success by variant: {res.success}")
    print(f"Summary written to {summary_path}")
    print(f"Validation predictions (gitignored): {DEFAULT_VAL_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
