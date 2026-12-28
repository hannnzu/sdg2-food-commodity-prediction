"""Dashboard Prediksi H+1 Panel 10x6 (Tahap 9-10) — terpisah dari Results Explorer.

Mode LIVE (Tahap 10): membaca ``reports/stage10_live_predictions.csv``
(hasil ``scripts/predict_live.py`` dari API agregator PIHPS
harga-pangan.fly.dev) bila ada. Fallback DEMO (Tahap 9): artefak
``reports/stage9_demo_predictions.csv`` dari data historis lokal.
Menampilkan probabilitas berubah terkalibrasi, status gate, interval
conformal 80%/90%, dan peringatan dini. Explorer lama (``app.py``) tidak diubah.

Jalankan:
    python scripts/predict_live.py
    streamlit run streamlit_panel/app_live.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"

COMMODITY_LABELS: dict[str, str] = {
    "beras": "Beras", "gula_pasir": "Gula Pasir", "minyak_goreng": "Minyak Goreng",
    "daging_sapi": "Daging Sapi", "daging_ayam": "Daging Ayam",
    "telur_ayam": "Telur Ayam", "bawang_merah": "Bawang Merah",
    "bawang_putih": "Bawang Putih", "cabai_merah": "Cabai Merah",
    "cabai_rawit": "Cabai Rawit Merah",
}

st.set_page_config(
    page_title="Panel 10x6 · Prediksi H+1",
    page_icon="🌶️",
    layout="wide",
)


def fmt_rp(val: float) -> str:
    s = f"{val:,.0f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"Rp {s}"


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


st.title("Prediksi Harga Pangan H+1 — Panel 10×6")
st.caption(
    "Model dua tahap `calibrated_hard` (gate probabilitas berubah terkalibrasi ≥ 0,65; "
    "di bawahnya prediksi naif). Dilatih train+validation observed s.d. 2025-07-02; "
    "periode test tidak dipakai training. Bukti performa sebatas validation Tahap 6–8."
)

pred = load_csv("stage10_live_predictions.csv")
is_live = pred is not None
if pred is None:
    pred = load_csv("stage9_demo_predictions.csv")
if pred is None:
    st.warning(
        "Artefak prediksi belum ada. Jalankan dulu:\n\n"
        "```bash\npython scripts/predict_live.py\n```"
    )
    st.stop()

base_date = str(pred["data_basis_date"].iloc[0]) if "data_basis_date" in pred else str(pred["base_date"].iloc[0])
target_date = str(pred["target_date"].iloc[0])
if is_live:
    sumber = str(pred["sumber"].iloc[0]) if "sumber" in pred else "PIHPS Bank Indonesia"
    st.success(
        f"**LIVE — basis data:** {base_date} → **target prediksi:** {target_date}. "
        f"Sumber: {sumber}. Agregator tidak resmi, bukan produk resmi Bank "
        "Indonesia/Bapanas; prediksi prototipe riset, bukan rekomendasi jual/beli. "
        "Pemetaan varian komoditas adalah asumsi terdokumentasi; evaluasi shadow "
        "periode baru belum berjalan."
    )
else:
    st.info(
        f"**DEMO — basis data:** {base_date} → **target prediksi:** {target_date}. "
        "Label jujur: ini demo dari data historis terakhir yang tersedia lokal, "
        "bukan umpan harga live. Jalankan `python scripts/predict_live.py` untuk mode live."
    )

# --- Sidebar filter ---
st.sidebar.title("Filter & Peringatan Dini")
commodities = st.sidebar.multiselect(
    "Komoditas",
    options=sorted(pred["commodity"].unique()),
    default=sorted(pred["commodity"].unique()),
    format_func=lambda c: COMMODITY_LABELS.get(c, c),
)
provinces = st.sidebar.multiselect(
    "Provinsi",
    options=sorted(pred["province"].unique()),
    default=sorted(pred["province"].unique()),
)
warning_threshold = st.sidebar.slider(
    "Ambang peringatan dini (kenaikan prediksi, %)", 0.0, 10.0, 2.0, step=0.5
)
only_gate = st.sidebar.checkbox("Hanya gate aktif", value=False)
only_warning = st.sidebar.checkbox("Hanya peringatan dini", value=False)

view = pred.loc[pred["commodity"].isin(commodities) & pred["province"].isin(provinces)].copy()
view["early_warning"] = view["gate_active"] & (view["pred_change_pct"] > warning_threshold)
if only_gate:
    view = view.loc[view["gate_active"]]
if only_warning:
    view = view.loc[view["early_warning"]]

# --- Ringkasan ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Deret ditampilkan", f"{len(view)}/60")
c2.metric("Gate aktif", f"{int(view['gate_active'].sum())}")
c3.metric("Peringatan dini", f"{int(view['early_warning'].sum())}")
c4.metric(
    "Probabilitas berubah (median)",
    f"{view['prob_change_calibrated'].median() * 100:.1f}%" if len(view) else "—",
)

warnings = view.loc[view["early_warning"]].sort_values("pred_change_pct", ascending=False)
if len(warnings):
    st.subheader("⚠️ Peringatan Dini: gate aktif & prediksi naik di atas ambang")
    for row in warnings.itertuples(index=False):
        st.warning(
            f"**{COMMODITY_LABELS.get(row.commodity, row.commodity)} — {row.province}**: "
            f"{fmt_rp(row.price_t)} → {fmt_rp(row.pred_price)} "
            f"({row.pred_change_pct:+.2f}%), P(berubah) {row.prob_change_calibrated * 100:.0f}%, "
            f"interval 90% {fmt_rp(row.lower_90)}–{fmt_rp(row.upper_90)}."
        )
else:
    st.success("Tidak ada peringatan dini pada filter/ambang saat ini.")

# --- Tabel prediksi ---
st.subheader("Tabel Prediksi H+1 (60 Deret)")
table = view.copy()
table["Komoditas"] = table["commodity"].map(lambda c: COMMODITY_LABELS.get(c, c))
table["Harga hari ini"] = table["price_t"].map(fmt_rp)
table["P(berubah)"] = (table["prob_change_calibrated"] * 100).round(1).astype(str) + "%"
table["Gate"] = table["gate_active"].map({True: "Aktif (model)", False: "Naif"})
table["Prediksi besok"] = table["pred_price"].map(fmt_rp)
table["Δ prediksi"] = table["pred_change_pct"].map(lambda v: f"{v:+.2f}%")
table["Interval 80%"] = table.apply(
    lambda r: f"{fmt_rp(r['lower_80'])} – {fmt_rp(r['upper_80'])}", axis=1
)
table["Interval 90%"] = table.apply(
    lambda r: f"{fmt_rp(r['lower_90'])} – {fmt_rp(r['upper_90'])}", axis=1
)
table["Peringatan"] = table["early_warning"].map({True: "⚠️", False: ""})
st.dataframe(
    table[[
        "Komoditas", "province", "Harga hari ini", "P(berubah)", "Gate",
        "Prediksi besok", "Δ prediksi", "Interval 80%", "Interval 90%", "Peringatan",
    ]].rename(columns={"province": "Provinsi"}),
    use_container_width=True,
    hide_index=True,
)

# --- Grafik probabilitas ---
if len(view):
    st.subheader("Probabilitas Harga Berubah per Deret")
    chart_df = view.copy()
    chart_df["deret"] = chart_df["commodity"].map(
        lambda c: COMMODITY_LABELS.get(c, c)
    ) + " — " + chart_df["province"]
    fig = px.bar(
        chart_df.sort_values("prob_change_calibrated"),
        x="prob_change_calibrated", y="deret", color="gate_active",
        orientation="h", height=max(400, 22 * len(chart_df)),
        labels={"prob_change_calibrated": "P(berubah) terkalibrasi", "deret": "",
                "gate_active": "Gate aktif"},
    )
    fig.add_vline(x=0.65, line_dash="dash", annotation_text="threshold 0,65")
    st.plotly_chart(fig, use_container_width=True)

# --- Monitoring ---
monitoring = load_csv("stage9_monitoring.csv")
if monitoring is not None:
    st.subheader("Simulasi Monitoring Drift (Walk-Forward Historis)")
    st.caption(
        "Model dilatih hanya sebelum jendela 90 hari terakhir validation, lalu "
        "dibandingkan dengan naif per deret. Ini simulasi historis, bukan monitoring live."
    )
    summary = (
        monitoring.groupby("model")
        .agg(
            deret_drift=("drift_flag", "sum"),
            median_improvement=("improvement_pct", "median"),
            mean_improvement=("improvement_pct", "mean"),
        )
        .reset_index()
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    flagged = monitoring.loc[monitoring["drift_flag"]].sort_values("improvement_pct")
    if len(flagged):
        st.caption(f"{len(flagged)} baris deret-model kalah dari naif pada jendela simulasi (flag drift):")
        st.dataframe(
            flagged[["model", "commodity", "province", "mae_model", "mae_naive",
                     "improvement_pct", "gate_activation_rate"]],
            use_container_width=True, hide_index=True,
        )

st.caption(
    "Caveat: data sumber `Cleaned_After_Imputation` (imputasi penyedia tidak "
    "terdokumentasi); fitur spasial mengasumsikan harga provinsi lain hari ini "
    "tersedia; interval conformal per komoditas dari residual OOF training pool."
)
