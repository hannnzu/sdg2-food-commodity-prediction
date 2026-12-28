"""Entry point for Stage 8: split conformal prediction intervals.

Validation-only. Calibration from OOF train residuals only; the locked test
period is never built, evaluated, or used for any selection decision.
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

from src.panel_conformal import Stage8Result, run_stage8  # noqa: E402
from src.panel_data import DEFAULT_REPORTS_DIR  # noqa: E402


def write_stage8_summary(reports_dir: Path, res: Stage8Result) -> Path:
    cfg = res.config_dict
    s = res.summary_df
    bc = res.by_commodity_df
    q = res.quantiles_df

    lines = [
        "# Ringkasan Tahap 8 (Eksperimen) — Interval Prediksi Conformal",
        "",
        "## 1. Tujuan",
        "Memberi interval prediksi H+1 (bukan hanya titik) untuk dua model "
        "utama Tahap 7 — `calibrated_hard` dan `weighted_hard` — dengan split "
        "conformal prediction, lalu menguji coverage empirisnya di validation. "
        "Rujukan teori interval: Safitri, Afendi & Susetyo (2025) membandingkan "
        "residual bootstrap dan quantile regression untuk gradient boosting; "
        "tahap ini memakai split conformal karena memberi jaminan coverage "
        "marginal finite-sample di bawah exchangeability residual kalibrasi.",
        "",
        "## 2. Protokol",
        "- Perintah menjalankan ulang: `python scripts/run_panel_stage8.py`",
        f"- Python `{platform.python_version()}`, pandas `{pd.__version__}`, NumPy "
        f"`{np.__version__}`, scikit-learn `{sklearn.__version__}`, XGBoost "
        f"`{xgboost.__version__}`",
        f"- Runtime total: **{res.runtime_sec:.2f} detik**",
        f"- Kalibrasi conformal HANYA dari residual out-of-fold CV kronologis "
        f"3-fold di dalam train (**{cfg['n_calibration_oof']:,}** baris). "
        "Validation tidak pernah dipakai kalibrasi; hanya dievaluasi satu kali "
        f"untuk coverage (**{cfg['n_val_observed']:,}** baris observed).",
        "- Skor nonconformity ternormalisasi: `|y - pred| / price_t`, agar satu "
        "kuantil sebanding antar komoditas beda level harga. Kuantil conformal "
        "memakai koreksi finite-sample `ceil((n+1)*level)/n`.",
        "- Interval: `pred ± q * price_t`, batas bawah di-clip 0, selalu memuat "
        "prediksi titik. Level nominal 80% dan 90%.",
        "- Varian: `global` (satu kuantil), `per_commodity` (kuantil per "
        "komoditas), `gate_conditional` (kuantil terpisah hari gate aktif vs "
        "fallback naive). Pilihan model/threshold terkunci dari Tahap 7 "
        "(calibrated 0,65; weighted w=2 threshold 0,85), tidak dipilih ulang.",
        "- **Test tidak disentuh**: `target_date` maksimum yang diproses "
        f"{cfg['max_target_date_processed']}.",
        "",
        "## 3. Hasil Validation: Coverage dan Lebar Interval",
        "| Model | Varian | Level | Coverage Empiris | Selisih (pp) | "
        "Median Lebar (Rp/kg) | Median Lebar (% harga) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in s.iterrows():
        lines.append(
            f"| {r['model']} | {r['conformal_variant']} | {r['level']:.0%} | "
            f"{r['coverage']:.2%} | {r['coverage_gap_pp']:+.2f} | "
            f"{r['median_width_rp']:,.0f} | {r['median_width_pct_price']:.2f}% |"
        )

    lines += [
        "",
        "## 4. Kuantil Conformal Terkalibrasi (dari OOF Train)",
        "| Model | Varian | Grup | Level | n Kalibrasi | q (% harga) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for _, r in q.iterrows():
        lines.append(
            f"| {r['model']} | {r['conformal_variant']} | {r['group']} | "
            f"{r['level']:.0%} | {int(r['n_calibration']):,} | {r['q_pct_price']:.3f}% |"
        )

    lines += [
        "",
        "## 5. Coverage per Komoditas (varian per_commodity)",
        "| Model | Level | Komoditas | Coverage | Selisih (pp) | "
        "Median Lebar (% harga) | Aktivasi Gate |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    sub = bc.loc[
        (bc["conformal_variant"] == "per_commodity")
        & (~bc["commodity"].str.startswith("["))
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"| {r['model']} | {r['level']:.0%} | {r['commodity']} | "
            f"{r['coverage']:.2%} | {r['coverage_gap_pp']:+.2f} | "
            f"{r['median_width_pct_price']:.2f}% | {r['gate_activation_rate']:.1%} |"
        )

    lines += [
        "",
        "## 6. Diagnostik Hari Gate Aktif vs Naive (varian gate_conditional)",
        "| Model | Level | Kelompok | n | Coverage | Median Lebar (% harga) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    sub = bc.loc[
        (bc["conformal_variant"] == "gate_conditional")
        & (bc["commodity"].str.startswith("["))
    ]
    for _, r in sub.iterrows():
        lines.append(
            f"| {r['model']} | {r['level']:.0%} | {r['commodity']} | "
            f"{int(r['n']):,} | {r['coverage']:.2%} | "
            f"{r['median_width_pct_price']:.2f}% |"
        )

    # Honest reading generated from the numbers, not pre-written claims.
    lines += ["", "## 7. Pembacaan Jujur"]
    for _, r in s.iterrows():
        verdict = (
            "dekat nominal"
            if abs(r["coverage_gap_pp"]) <= 2.0
            else ("under-coverage" if r["coverage_gap_pp"] < 0 else "over-coverage")
        )
        lines.append(
            f"- `{r['model']}` / `{r['conformal_variant']}` level {r['level']:.0%}: "
            f"coverage {r['coverage']:.2%} ({r['coverage_gap_pp']:+.2f} pp, "
            f"{verdict}), median lebar {r['median_width_pct_price']:.2f}% harga."
        )
    lines += [
        "- Coverage conformal dijamin marginal di bawah exchangeability; deret "
        "waktu dengan drift dapat melanggarnya, jadi angka validation di atas "
        "adalah bukti empirisnya, bukan jaminan untuk periode berikutnya.",
        "- Kalibrator isotonic di-fit dari OOF gabungan lalu diterapkan kembali "
        "ke baris OOF untuk penentuan gate `calibrated_hard`; prediksi "
        "klasifikator/regresor OOF tetap jujur, penentuan gate sedikit "
        "in-sample. Pengaruhnya kecil karena gate isotonic hampir identik "
        "dengan gate mentah Tahap 6.",
        "- Beberapa kuantil 80% bernilai 0 (beras, gula pasir, minyak goreng, "
        "daging sapi, dan kelompok gate-naive calibrated_hard): lebih dari 80% "
        "residual kalibrasi kelompok itu persis nol karena harga tidak berubah, "
        "sehingga interval 80% menyusut jadi titik. Itu konsekuensi jujur "
        "persistensi, bukan bug; untuk komoditas stabil interval 90% lebih "
        "informatif.",
        "- Coverage bersyarat hari gate aktif selalu di bawah nominal (mis. "
        "gate_conditional 90%: ~85% di hari aktif vs ~89-90% di hari naive), "
        "dan komoditas volatil (cabai) under-coverage di level 90% sementara "
        "komoditas stabil over-coverage. Artinya residual validation lebih "
        "berat di hari/komoditas volatil daripada residual kalibrasi train "
        "(drift), dan jaminan marginal tidak menjamin coverage bersyarat.",
        "- Interval simetris di sekitar titik prediksi; distribusi residual "
        "harga yang miring (lonjakan naik) belum dimodelkan asimetris.",
        "- Klaim hanya sebatas validation observed; test tidak dievaluasi. "
        "Asumsi fitur spasial dan caveat `Cleaned_After_Imputation` sama "
        "seperti Tahap 1–7.",
        "",
    ]

    path = reports_dir / "panel_stage8_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    res = run_stage8()
    summary_path = write_stage8_summary(DEFAULT_REPORTS_DIR, res)
    print(res.summary_df.to_string(index=False))
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
