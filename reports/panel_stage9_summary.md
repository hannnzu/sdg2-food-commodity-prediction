# Ringkasan Tahap 9 — Sistem Prediksi H+1 Panel 10×6

## 1. Tujuan
Mengubah model dua tahap Tahap 6–8 menjadi sistem yang bisa dipakai:
training final, inferensi H+1 untuk 60 deret, CLI, dashboard prediksi,
dan simulasi monitoring drift. Bukan klaim performa baru.

## 2. Arsitektur
- `src/panel_predict.py` — training, validasi input, fitur inferensi
  (pipeline Tahap 2 persis), prediksi, peringatan dini, monitoring.
- `scripts/run_panel_stage9.py` — latih sistem final + artefak demo/monitoring.
- `scripts/predict_next_day.py` — CLI prediksi dari direktori CSV mentah
  per komoditas atau panel long CSV (`--demo`, `--model`, `--retrain`).
- `streamlit_panel/app_live.py` — dashboard prediksi H+1 (terpisah;
  Results Explorer `app.py` tidak diubah).
- Artefak model lokal gitignored: `data/processed/models_stage9/`
  (`system.pkl` + `metadata.json`), tidak di-commit.

## 3. Model & Protokol Training
- Model utama `calibrated_hard`: klasifikator XGBoost (depth 3, lr 0,05)
  + kalibrasi isotonic dari OOF + gate probabilitas terkalibrasi ≥ 0,65 +
  regresor `global_xgb` konfigurasi Tahap 3. Satu-satunya varian yang
  memenuhi kriteria pra-terdaftar Tahap 7 (validation mean +1,86%,
  menang 31/60).
- Model sekunder `weighted_hard`: gate probabilitas mentah ≥ 0,85 +
  regresor berbobot hari berubah w=2 (validation mean +2,09%, menang 24/60).
- Pool training: train+validation observed, **70.224 baris**,
  `target_date ≤ 2025-07-02`. **Periode test tidak dipakai training** agar
  klaim test satu kali Tahap 4 tidak terkontaminasi; bukti performa model
  dua tahap tetap sebatas validation Tahap 6–8.
- Kalibrasi isotonic dan kuantil conformal per komoditas (80%/90%) dari
  residual out-of-fold CV kronologis 3-fold di dalam pool training
  (52.644 baris OOF). Coverage validation Tahap 8 (varian per-komoditas):
  81,74%/90,15% untuk `calibrated_hard`.
- Seed 42, `n_jobs=1`. Runtime Tahap 9 penuh ≈ 39 detik.

## 4. Inferensi & Validasi Input
Input diterima sebagai direktori CSV mentah per komoditas (format sumber
asli) atau panel long. Validasi ketat sebelum prediksi: tepat 60 deret
(10 komoditas × 6 provinsi Jawa), kalender harian kontinu, tanggal
terakhir konsisten antar-deret, riwayat ≥ 40 hari, tanpa NaN, harga > 0.
Output per deret: harga hari ini, probabilitas berubah mentah &
terkalibrasi, status gate, prediksi harga besok, perubahan prediksi (%),
interval conformal 80%/90%, flag peringatan dini (gate aktif dan kenaikan
prediksi > ambang, default 2%).

## 5. Demo (Data Historis Terakhir, Bukan Live)
`reports/stage9_demo_predictions.csv`: basis data **2026-02-12** →
target **2026-02-13**, 60 deret, model `calibrated_hard`.
Gate aktif **19/60** (cabai merah 4, cabai rawit 4, bawang merah 3,
daging ayam 3, telur ayam 3, bawang putih 2; beras/gula pasir/minyak
goreng/daging sapi 0). Kenaikan prediksi terbesar +0,94%
(bawang merah–Jawa Tengah), sehingga **peringatan dini 0** pada ambang 2%.
Ini demo dari data historis terakhir yang tersedia lokal, bukan umpan
harga live dan bukan evaluasi performa.

## 6. Simulasi Monitoring Drift
`reports/stage9_monitoring.csv`: sistem monitoring dilatih hanya sebelum
jendela 90 hari terakhir validation (target 2025-04-04 s.d. 2025-07-02,
86 hari observed/deret), lalu MAE per deret dibandingkan dengan naif.
- `calibrated_hard`: drift flag (kalah naif) **5/60** deret, menang 28/60,
  median improvement 0,00%, mean +1,63%.
- `weighted_hard`: drift flag **10/60** deret, menang 18/60,
  median improvement 0,00%, mean +1,30%.
Ini simulasi walk-forward pada data historis validation, bukan monitoring
live; flag drift adalah sinyal untuk meninjau/menonaktifkan gate per deret,
bukan bukti degradasi produksi.

## 7. Cara Menjalankan
```bash
python scripts/run_panel_stage9.py          # latih + demo + monitoring
python scripts/predict_next_day.py --demo   # prediksi dari data lokal
python scripts/predict_next_day.py --input-dir <dir_csv_mentah> --output prediksi.csv
streamlit run streamlit_panel/app_live.py   # dashboard prediksi H+1
streamlit run streamlit_panel/app.py        # Results Explorer lama (tetap jalan)
```

## 8. Caveat
- Belum ada umpan data live; input masih file CSV yang diperbarui manual.
- Asumsi fitur spasial dan caveat `Cleaned_After_Imputation` sama seperti
  Tahap 1–8. Interval 80% komoditas sangat stabil dapat menyusut jadi titik
  (persistensi), interval 90% lebih informatif.
- Dashboard diverifikasi sintaks/logika; streamlit tidak terpasang di venv
  eksperimen, jadi render visual belum diuji di lingkungan ini.
