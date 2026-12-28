"""Entry point for Stage 7 experiment: two-stage gating refinements.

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
from src.panel_stage7 import (  # noqa: E402
    DEFAULT_VAL_PREDICTIONS_PATH,
    VARIANTS,
    Stage7Result,
    run_stage7,
)


def write_stage7_summary(reports_dir: Path, res: Stage7Result) -> Path:
    cfg = res.config_dict
    choices = cfg["choices"]
    overall = res.summary_df.loc[res.summary_df["level"] == "overall"].set_index("variant")
    comp = res.comparators_df.set_index("strategy")
    metrics = res.classifier_metrics_df.set_index(["split", "probability"])
    err = res.error_analysis_df.pivot(index="strategy", columns="day_type", values="mae")
    sel = res.oof_selection_df
    any_success = any(res.success.values())
    crit = cfg["success_criteria"]

    lines = [
        "# Ringkasan Tahap 7 (Eksperimen) — Penyempurnaan Model Dua Tahap",
        "",
        "## 1. Hipotesis",
        "Gate biner Tahap 6 dapat disempurnakan empat arah: (1) soft gating "
        "mencampur prediksi regresor sebanding probabilitas berubah "
        "(eksponen gamma), (2) regresor dilatih hanya pada hari berubah, "
        "(3) regresor diberi bobot sampel lebih besar pada hari berubah, "
        "(4) probabilitas klasifikator dikalibrasi isotonic. Semua varian "
        "dilaporkan apa adanya, termasuk yang kalah.",
        "",
        "## 2. Protokol (pra-terdaftar)",
        "- Perintah menjalankan ulang: `python scripts/run_panel_stage7.py`",
        f"- Python `{platform.python_version()}`, pandas `{pd.__version__}`, NumPy "
        f"`{np.__version__}`, scikit-learn `{sklearn.__version__}`, XGBoost "
        f"`{xgboost.__version__}`",
        f"- Runtime total: **{res.runtime_sec:.2f} detik**",
        f"- Training hanya train observed (**{cfg['n_train_observed']:,}** baris; "
        f"hari berubah {cfg['n_train_changed_observed']:,}); evaluasi hanya "
        f"validation observed (**{cfg['n_val_observed']:,}** baris, 217/deret), "
        "dievaluasi satu kali setelah semua pilihan terkunci.",
        "- Klasifikator memakai konfigurasi terpilih Tahap 6 persis "
        "(max_depth=3, learning_rate=0,05); regresor memakai konfigurasi "
        "`global_xgb` Tahap 3 persis. Tidak ada tuning ulang.",
        "- Semua seleksi (gamma, threshold, bobot hari berubah) hanya dari "
        "prediksi out-of-fold CV kronologis 3-fold di dalam train, berdasarkan "
        "mean improvement antar-60 deret; seri threshold dimenangkan nilai "
        "lebih tinggi. Kalibrasi isotonic di-fit hanya dari probabilitas/label "
        "OOF train.",
        f"- Pilihan OOF: gamma=**{choices['gamma_selected']:g}**, threshold "
        f"changed-only=**{choices['changed_only_threshold_selected']:.2f}**, "
        f"bobot hari berubah=**{choices['weight_selected']:g}** dengan threshold "
        f"**{choices['weighted_threshold_selected']:.2f}**, threshold "
        f"terkalibrasi=**{choices['calibrated_threshold_selected']:.2f}**.",
        "- Seed 42, `n_jobs=1` untuk semua fit XGBoost.",
        f"- **Test tidak disentuh**: `target_date` maksimum yang diproses "
        f"{cfg['max_target_date_processed']}. Hasil test Tahap 4 tidak dipakai "
        "untuk memilih varian/hyperparameter apa pun.",
        "",
        "## 3. Seleksi Out-of-Fold (CV di Train)",
        "| Varian | Pilihan | Nilai | Mean Improvement OOF (%) | Median OOF (%) | Deret Menang OOF |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in sel.iterrows():
        lines.append(
            f"| {r['variant']} | {r['choice']} | {r['value']:g} | "
            f"{r['mean_improvement_pct']:+.2f} | {r['median_improvement_pct']:+.2f} | "
            f"{int(r['n_series_beats_naive'])}/60 |"
        )

    lines += [
        "",
        "## 4. Hasil Validation (Observed, 60 Deret)",
        "Mean gate weight: untuk gate hard = aktivasi gate; untuk soft = "
        "rata-rata bobot campuran p^gamma.",
        "",
        "| Strategi | Median Improvement (%) | Mean Improvement (%) | Deret Menang | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE | Mean Gate Weight |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("selective_hybrid", "two_stage_global"):
        r = comp.loc[name]
        gw = "—" if pd.isna(r["mean_gate_weight"]) else f"{r['mean_gate_weight'] * 100:.1f}%"
        lines.append(
            f"| {name} (pembanding) | {r['median_improvement_pct']:+.2f} | "
            f"{r['mean_improvement_pct']:+.2f} | {int(r['n_beats_naive'])}/60 | "
            f"{r['median_mae']:.2f} | {r['median_mape_pct']:.4f} | "
            f"{r['median_mase']:.4f} | {gw} |"
        )
    for variant in VARIANTS:
        r = overall.loc[variant]
        lines.append(
            f"| {variant} | {r['median_improvement_pct']:+.2f} | "
            f"{r['mean_improvement_pct']:+.2f} | {int(r['n_beats_naive'])}/60 | "
            f"{r['median_mae']:.2f} | {r['median_mape_pct']:.4f} | "
            f"{r['median_mase']:.4f} | {r['mean_gate_weight'] * 100:.1f}% |"
        )
    lines += [
        "",
        "Pembanding selective_hybrid dan two_stage_global berasal dari artefak "
        "Tahap 3/6 ter-commit (nilai eksak, bukan pembulatan).",
        "",
        "## 5. Metrik Klasifikator: Mentah vs Terkalibrasi Isotonic",
        "| Split | Probabilitas | Brier Score | Log Loss | AUC | n |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split_name in ("cv_oof", "validation"):
        for prob_name in ("raw", "isotonic_calibrated"):
            r = metrics.loc[(split_name, prob_name)]
            lines.append(
                f"| {split_name} | {prob_name} | {r['brier_score']:.4f} | "
                f"{r['log_loss']:.4f} | {r['auc']:.4f} | {int(r['n']):,} |"
            )
    lines += [
        "",
        "Catatan: metrik OOF terkalibrasi bersifat in-sample terhadap kalibrator "
        "(di-fit dari OOF yang sama) sehingga optimistis; metrik validation "
        "adalah bukti kalibrasi yang jujur.",
        "",
        "## 6. Error Analysis Hari Berubah vs Tidak Berubah (Validation Observed)",
        "| Strategi | MAE Hari Berubah (Rp/kg) | MAE Hari Tidak Berubah (Rp/kg) |",
        "|---|---:|---:|",
        f"| naive | {err.loc['naive', 'price_changed']:.2f} | "
        f"{err.loc['naive', 'price_unchanged']:.2f} |",
    ]
    for variant in VARIANTS:
        lines.append(
            f"| {variant} | {err.loc[variant, 'price_changed']:.2f} | "
            f"{err.loc[variant, 'price_unchanged']:.2f} |"
        )

    lines += [
        "",
        "## 7. Kriteria Keberhasilan (Ditetapkan Sebelum Jalan)",
        f"Syarat per varian: mean improvement > two_stage_global Tahap 6 "
        f"({crit['mean_improvement_gt_two_stage_global_pct']:+.2f}%), menang >= "
        f"{crit['n_beats_naive_gte']}/60 deret, dan median improvement >= "
        f"{crit['median_improvement_gte_pct']:+.2f}%.",
        "",
    ]
    for variant in VARIANTS:
        verdict = "TERPENUHI" if res.success[variant] else "TIDAK terpenuhi"
        lines.append(f"- `{variant}`: **{verdict}**.")
    lines += [
        "",
        (
            "**Kesimpulan: minimal satu varian penyempurnaan memenuhi kriteria "
            "pra-terdaftar di validation.** Varian lain yang tidak memenuhi tetap "
            "dilaporkan apa adanya; klaim tetap sebatas validation sampai diuji "
            "di periode yang belum dibuka."
            if any_success
            else "**Kesimpulan: tidak ada varian yang memenuhi seluruh kriteria "
            "pra-terdaftar di validation.** Hasil dilaporkan apa adanya tanpa "
            "tuning ulang; two_stage_global Tahap 6 tetap kandidat terbaik."
        ),
        "",
        "## 8. Caveat",
        "- Klaim hanya sebatas validation observed; test tidak dievaluasi, "
        "sehingga tidak ada klaim performa test untuk varian Tahap 7.",
        "- Kalibrasi isotonic bersifat monoton, sehingga gate hard terkalibrasi "
        "hampir identik dengan gate Tahap 6 (threshold terkalibrasi 0,65 "
        "setara kasar threshold mentah 0,75); keunggulan mean-nya sangat "
        "kecil dan tidak boleh dibaca sebagai lompatan performa. Nilai utama "
        "kalibrasi ada pada probabilitas yang lebih jujur (Brier validation "
        "membaik), bukan pada gate-nya.",
        "- Delapan varian dibandingkan pada validation yang sama; varian terbaik "
        "di validation berisiko optimisme seleksi antar-varian dan harus "
        "dikonfirmasi di periode baru sebelum diklaim unggul.",
        "- Asumsi fitur spasial dan caveat `Cleaned_After_Imputation` sama "
        "seperti Tahap 1–6.",
        "",
    ]

    summary_path = Path(reports_dir) / "panel_stage7_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def main() -> None:
    res = run_stage7()
    summary_path = write_stage7_summary(DEFAULT_REPORTS_DIR, res)
    overall = res.summary_df.loc[res.summary_df["level"] == "overall"]
    print(overall.to_string(index=False))
    print(f"Success by variant: {res.success}")
    print(f"Summary written to {summary_path}")
    print(f"Validation predictions (gitignored): {DEFAULT_VAL_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
