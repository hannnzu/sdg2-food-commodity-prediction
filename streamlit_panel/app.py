"""Results Explorer Dashboard untuk Pengembangan Panel 10x6 (60 Deret Komoditas-Provinsi).

Membaca murni artefak laporan yang ter-commit di `reports/` dan figur di `reports/figures/`.
Tidak membaca dataset mentah/processed yang di-gitignore dan tidak menjalankan inferensi live produksi.

Jalankan:
    streamlit run streamlit_panel/app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Panel 10x6 · Evaluasi Prediksi Harga Pangan",
    page_icon="📊",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

COMMODITY_LABELS: dict[str, str] = {
    "beras": "Beras",
    "gula_pasir": "Gula Pasir",
    "minyak_goreng": "Minyak Goreng",
    "daging_sapi": "Daging Sapi",
    "daging_ayam": "Daging Ayam",
    "telur_ayam": "Telur Ayam",
    "bawang_merah": "Bawang Merah",
    "bawang_putih": "Bawang Putih",
    "cabai_merah": "Cabai Merah",
    "cabai_rawit": "Cabai Rawit Merah",
}

STRATEGY_LABELS: dict[str, str] = {
    "selective_hybrid": "Selective Hybrid (Sekunder Pra-Terdaftar)",
    "naive": "Baseline Naif (harga_t)",
    "per_commodity_xgb": "Per-Commodity XGBoost (Utama)",
    "local_xgb": "Local XGBoost (60 Model)",
    "global_xgb": "Global XGBoost (1 Model)",
    "global_ridge": "Global Ridge (1 Model)",
}

HYBRID_COMMODITIES = {"cabai_merah", "cabai_rawit", "telur_ayam", "bawang_merah"}


def fmt_rp(val: float, decimals: int = 2) -> str:
    s = f"{val:,.{decimals}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"Rp {s}"


def fmt_pct(val: float, decimals: int = 2, signed: bool = False) -> str:
    fmt = f"{val:+.{decimals}f}%" if signed else f"{val:.{decimals}f}%"
    return fmt.replace(".", ",")


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


test_summary = load_csv("model_comparison_test_summary.csv")
test_detail = load_csv("model_comparison_test.csv")
val_summary = load_csv("model_comparison_summary.csv")
error_df = load_csv("error_analysis_stage4.csv")
feat_imp_df = load_csv("global_feature_importance_stage4.csv")

# Sidebar
st.sidebar.title("📊 Panel 10×6 (60 Deret)")
st.sidebar.caption("Results Explorer — Tahap 1–4 (Branch `feature/panel-10x6`)")
st.sidebar.info(
    "**Ruang Lingkup Dashboard:**\n"
    "- Menampilkan hasil evaluasi historis *test set* (`2025-07-03` s.d. `2026-02-12`, 217 hari *observed*/deret).\n"
    "- Tidak menampilkan prediksi live produksi karena model biner & data live tidak disimpan di repo."
)

menu = st.sidebar.radio(
    "Navigasi",
    [
        "1. Ringkasan Hasil Test",
        "2. Penjelajah Komoditas & Provinsi",
        "3. Heatmap & Grafik Lintas Komoditas",
        "4. Analisis Error & Feature Importance",
        "5. Protokol & Caveat Penelitian",
    ],
)

if menu == "1. Ringkasan Hasil Test":
    st.title("Ringkasan Hasil Evaluasi Test Set — Panel 10×6")
    st.caption(
        "Evaluasi satu kali pada 60 deret komoditas-provinsi Pulau Jawa (`is_observed_target = True`, "
        "13.020 baris evaluasi test; model di-refit pada 70.224 baris train+validation observed)."
    )

    if test_summary is None:
        st.warning("File `reports/model_comparison_test_summary.csv` tidak ditemukan.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        hyb = test_summary.loc[test_summary["strategy"] == "selective_hybrid"].iloc[0]
        prim = test_summary.loc[test_summary["strategy"] == "per_commodity_xgb"].iloc[0]
        glob = test_summary.loc[test_summary["strategy"] == "global_xgb"].iloc[0]
        naif = test_summary.loc[test_summary["strategy"] == "naive"].iloc[0]

        c1.metric(
            "Selective Hybrid (Sekunder)",
            fmt_pct(float(hyb["median_improvement_pct"]), 2, signed=True),
            delta=f"Mean {fmt_pct(float(hyb['mean_improvement_pct']), 2, signed=True)} | {int(hyb['n_beats_naive'])}/60 menang",
        )
        c2.metric(
            "Per-Commodity XGBoost (Utama)",
            fmt_pct(float(prim["median_improvement_pct"]), 2, signed=True),
            delta=f"Mean {fmt_pct(float(prim['mean_improvement_pct']), 2, signed=True)} | {int(prim['n_beats_naive'])}/60 menang",
        )
        c3.metric(
            "Global XGBoost",
            fmt_pct(float(glob["median_improvement_pct"]), 2, signed=True),
            delta=f"{int(glob['n_beats_naive'])}/60 deret menang (terbanyak)",
        )
        c4.metric(
            "Median MAPE Naif Test",
            fmt_pct(float(naif["median_mape_pct"]), 2),
            delta=f"Median MAE {fmt_rp(float(naif['median_mae']))}",
        )

        st.subheader("Tabel Agregat Perbandingan Strategi (Test Set)")
        disp = test_summary.sort_values(
            ["median_improvement_pct", "n_beats_naive", "median_mape_pct"],
            ascending=[False, False, True],
        ).copy()
        disp["Strategi"] = disp["strategy"].map(lambda s: STRATEGY_LABELS.get(s, s))
        disp["Median Perbaikan vs Naif"] = disp["median_improvement_pct"].map(lambda v: fmt_pct(v, 2, signed=True))
        disp["Mean Perbaikan"] = disp["mean_improvement_pct"].map(lambda v: fmt_pct(v, 2, signed=True))
        disp["Deret Menang / 60"] = disp.apply(lambda r: f"{int(r['n_beats_naive'])} / {int(r['n_series'])}", axis=1)
        disp["Median MAE"] = disp["median_mae"].map(fmt_rp)
        disp["Median MAPE"] = disp["median_mape_pct"].map(lambda v: fmt_pct(v, 2))
        disp["Median MASE"] = disp["median_mase"].map(lambda v: f"{v:.4f}".replace(".", ","))

        st.dataframe(
            disp[
                [
                    "Strategi",
                    "Median Perbaikan vs Naif",
                    "Mean Perbaikan",
                    "Deret Menang / 60",
                    "Median MAE",
                    "Median MAPE",
                    "Median MASE",
                ]
            ],
            hide_index=True,
            width="stretch",
        )

        if val_summary is not None:
            st.subheader("Pembanding Skor Validation (Tahap 3 — Dasar Pemilihan Strategi)")
            vs = val_summary.copy()
            vs["Strategi"] = vs["strategy"].map(lambda s: STRATEGY_LABELS.get(s, s))
            vs["Median Perbaikan Val"] = vs["median_improvement_pct"].map(lambda v: fmt_pct(v, 2, signed=True))
            vs["Deret Menang / 60"] = vs.apply(lambda r: f"{int(r['n_beats_naive'])} / {int(r['n_series'])}", axis=1)
            vs["Median MAPE Val"] = vs["median_mape_pct"].map(lambda v: fmt_pct(v, 2))
            vs["Median MASE Val"] = vs["median_mase"].map(lambda v: f"{v:.4f}".replace(".", ","))
            st.dataframe(
                vs[["Strategi", "Median Perbaikan Val", "Deret Menang / 60", "Median MAPE Val", "Median MASE Val"]],
                hide_index=True,
                width="stretch",
            )

elif menu == "2. Penjelajah Komoditas & Provinsi":
    st.title("Penjelajah Deret Komoditas × Provinsi (Evaluasi Test Historis)")
    if test_detail is None:
        st.warning("File `reports/model_comparison_test.csv` tidak ditemukan.")
    else:
        comm_keys = list(COMMODITY_LABELS.keys())
        col_a, col_b = st.columns(2)
        sel_comm = col_a.selectbox(
            "Pilih Komoditas",
            comm_keys,
            format_func=lambda k: COMMODITY_LABELS.get(k, k),
        )
        provs = sorted(test_detail["province"].unique().tolist())
        sel_prov = col_b.selectbox("Pilih Provinsi", provs)

        is_hybrid = sel_comm in HYBRID_COMMODITIES
        if is_hybrid:
            st.success(
                f"**{COMMODITY_LABELS[sel_comm]}** termasuk dalam **4 komoditas Selective Hybrid pra-terdaftar** "
                "(memakai prediksi `global_xgb` berdasarkan aturan validation Tahap 3)."
            )
        else:
            st.info(
                f"**{COMMODITY_LABELS[sel_comm]}** **tidak** termasuk dalam 4 komoditas Selective Hybrid "
                "(komoditas stabil/persisten — aturan hybrid memakai prediksi baseline `naive = price_t`)."
            )

        sub = test_detail.loc[
            (test_detail["commodity"] == sel_comm) & (test_detail["province"] == sel_prov)
        ].sort_values("improvement_pct", ascending=False).copy()

        sub["Strategi"] = sub["strategy"].map(lambda s: STRATEGY_LABELS.get(s, s))
        sub["MAE Test"] = sub["mae"].map(fmt_rp)
        sub["MAE Naif Test"] = sub["naive_mae"].map(fmt_rp)
        sub["MAPE (%)"] = sub["mape_pct"].map(lambda v: fmt_pct(v, 2))
        sub["MASE"] = sub["mase"].map(lambda v: f"{v:.4f}".replace(".", ","))
        sub["Perbaikan vs Naif"] = sub["improvement_pct"].map(lambda v: fmt_pct(v, 2, signed=True))
        sub["Menang dari Naif"] = sub["beats_naive"].map(lambda b: "Ya" if b else "Tidak")

        st.subheader(f"Metrik Test Set: {COMMODITY_LABELS[sel_comm]} — {sel_prov} (217 Hari Observed)")
        st.dataframe(
            sub[["Strategi", "MAE Test", "MAE Naif Test", "MAPE (%)", "MASE", "Perbaikan vs Naif", "Menang dari Naif"]],
            hide_index=True,
            width="stretch",
        )

        fig = px.bar(
            sub,
            x="Strategi",
            y="improvement_pct",
            color="beats_naive",
            color_discrete_map={True: "#2f855a", False: "#c53030"},
            title=f"Perbaikan MAE vs Naif (%) — {COMMODITY_LABELS[sel_comm]} ({sel_prov})",
            labels={"improvement_pct": "Perbaikan MAE vs Naif (%)", "beats_naive": "Menang dari Naif"},
        )
        fig.add_hline(y=0.0, line_dash="dash", line_color="black")
        st.plotly_chart(fig, width="stretch")

elif menu == "3. Heatmap & Grafik Lintas Komoditas":
    st.title("Visualisasi Perbandingan Test Set (60 Deret)")

    fig_files = [
        ("Heatmap Perbaikan — Selective Hybrid", "fig_heatmap_improvement_hybrid.png"),
        ("Heatmap Perbaikan — Per-Commodity XGBoost (Utama)", "fig_heatmap_improvement_per_commodity.png"),
        ("Median Perbaikan per Komoditas (Per-Commodity vs Global vs Hybrid)", "fig_median_improvement_by_commodity.png"),
    ]
    for title, fname in fig_files:
        fpath = FIGURES_DIR / fname
        st.subheader(title)
        if fpath.exists():
            st.image(str(fpath), width="stretch")
        else:
            st.info(f"Figur `reports/figures/{fname}` belum tersedia di repo.")

    if test_detail is not None:
        st.subheader("Tabel Median Perbaikan MAE vs Naif (%) per Komoditas di Test Set")
        piv = test_detail.pivot_table(
            index="commodity", columns="strategy", values="improvement_pct", aggfunc="median"
        ).reindex(list(COMMODITY_LABELS.keys()))
        piv.index = [COMMODITY_LABELS[c] for c in piv.index]
        cols_order = [c for c in ["selective_hybrid", "per_commodity_xgb", "global_xgb", "local_xgb", "global_ridge"] if c in piv.columns]
        st.dataframe(piv[cols_order].style.format(lambda v: fmt_pct(v, 2, signed=True)), width="stretch")

elif menu == "4. Analisis Error & Feature Importance":
    st.title("Analisis Error & Feature Importance Global")

    st.subheader("Analisis Error pada Test Set (Hari Raya vs Hari Biasa & Hari Berubah vs Tidak)")
    if error_df is None:
        st.warning("File `reports/error_analysis_stage4.csv` tidak ditemukan.")
    else:
        ed = error_df.copy()
        ed["Strategi"] = ed["strategy"].map(lambda s: STRATEGY_LABELS.get(s, s))
        ed["MAE"] = ed["mae"].map(fmt_rp)
        ed["Median Abs Error"] = ed["median_abs_error"].map(fmt_rp)
        ed["MAPE (%)"] = ed["mape_pct"].map(lambda v: fmt_pct(v, 2))
        st.dataframe(
            ed[["Strategi", "condition", "n_rows", "MAE", "Median Abs Error", "MAPE (%)"]].rename(
                columns={"condition": "Kondisi", "n_rows": "Jumlah Baris"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Catatan: pada hari tanpa perubahan harga (`y_diff == 0`, 8.946 baris), baseline `naive` memiliki galat Rp 0,00; "
            "keunggulan model ML muncul pada hari harga bergerak (`y_diff != 0`, 4.074 baris) dan periode dekat hari raya."
        )

    st.subheader("10 Fitur Terpenting — Model Global XGBoost Final (Gain)")
    if feat_imp_df is None:
        st.warning("File `reports/global_feature_importance_stage4.csv` tidak ditemukan.")
    else:
        top10 = feat_imp_df.head(10).copy()
        fig_imp = px.bar(
            top10.iloc[::-1],
            x="gain_share_pct",
            y="feature",
            orientation="h",
            title="Top-10 Feature Importance Global XGBoost (% Porsi Gain)",
            labels={"gain_share_pct": "Porsi Gain (%)", "feature": "Fitur"},
        )
        st.plotly_chart(fig_imp, width="stretch")
        top10_disp = top10.copy()
        top10_disp["Porsi Gain (%)"] = top10_disp["gain_share_pct"].map(lambda v: fmt_pct(v, 2))
        st.dataframe(
            top10_disp[["feature", "gain", "Porsi Gain (%)"]].rename(columns={"feature": "Fitur", "gain": "Gain"}),
            hide_index=True,
            width="stretch",
        )

elif menu == "5. Protokol & Caveat Penelitian":
    st.title("Protokol Metodologi & Caveat Penelitian")
    st.markdown(
        """
### Protokol Eksperimen Anti-Leakage
1. **Panel 10×6:** 10 komoditas pasar tradisional × 6 provinsi Pulau Jawa (`2022-01-01` s.d. `2026-02-12`, 1.504 hari kalender/deret = 90.240 baris) dengan *forward-fill* terisolasi per deret dari masa lalu saja.
2. **Split Kronologis Berbasis `target_date` ($t+1$):**
   - **Train:** `2022-02-01` s.d. `2024-11-18` (setelah *warm-up* 30 hari; 57.204 baris *observed*).
   - **Validation:** `2024-11-19` s.d. `2025-07-02` (217 hari *observed*/deret = 13.020 baris). Dipakai **hanya** untuk membandingkan strategi dan mendaftarkan aturan hybrid.
   - **Test:** `2025-07-03` s.d. `2026-02-12` (217 hari *observed*/deret = 13.020 baris). Dievaluasi **tepat satu kali** pada Tahap 4.
3. **Pra-Registrasi & Refit:** Strategi utama (`per_commodity_xgb`) dan strategi sekunder (`selective_hybrid` untuk `cabai_merah`, `cabai_rawit`, `telur_ayam`, `bawang_merah`) dikunci di Tahap 3 sebelum test dibuka, lalu di-refit pada gabungan `train + validation observed` (70.224 baris) dengan `n_jobs=1` dan `random_state=42`.

### Caveat Penting
- **Kualitas Sumber (`Cleaned_After_Imputation`):** File sumber mengandung nilai pecahan dari penyedia dataset dengan metode imputasi yang tidak terdokumentasi sehingga tidak diklaim sebagai data mentah murni.
- **Persistensi Komoditas Stabil:** Komoditas seperti beras, gula pasir, minyak goreng, dan daging sapi memiliki persentase perubahan nol harian yang tinggi, sehingga baseline `naive` sangat sulit dikalahkan oleh model regresi penuh.
- **Asumsi Spasial:** Fitur rasio dan perubahan harga provinsi lain mengasumsikan harga 5 provinsi Jawa lainnya pada hari `t` sudah tersedia saat prediksi `t + 1` dibuat.
"""
    )
