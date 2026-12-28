# Prediksi Harga Harian Komoditas Pangan Strategis dengan Machine Learning

Proyek ML berbasis **SDG 2 (Tanpa Kelaparan)**, **Target 2.c**: memperkirakan harga eceran harian komoditas pangan strategis (cabai rawit merah) dari data historis, dengan tiga model: baseline, advanced, dan deep learning.

> **Status:** Minggu 6 [P] Predict & Evaluate (Evaluasi *test set* selesai; finalisasi laporan & video).
> Seluruh 9 notebook (`01`–`06`) telah dieksekusi dengan 0 error. Model terbaik pada *test set* (225 hari) adalah **XGBoost Tuned (`selisih`)** dengan MAE **688,62 Rp/kg** (unggul **8,67%** atas baseline Naif `753,99 Rp/kg`).

## Informasi Proyek

| Komponen | Isian |
|---|---|
| Nama / NIM | Muhammad Raufa Hafid Widodo / 244311052 & Raihan Firdaus Alfaritsi / 244311055 |
| Program Studi | D4 - TRPL |
| Mata Kuliah | Data Science |
| Dosen Pengampu | Gus Nanang Syaifuddiin |
| Tahun Akademik | 2026/2027 |
| SDG | SDG 2: Tanpa Kelaparan |
| Target SDG | Target 2.c (indikator 2.c.1: indikator anomali harga pangan) |
| Link Proposal | [Proposal proyek (Google Docs)](https://docs.google.com/document/d/1CpmrUSJtKF-bzT2bKn79GwzQz6rLENhJYhV4S2uIjug/edit?tab=t.3chb62tavuk4#heading=h.h8q3abq7kmms) |
| Link Video Pembahasan | [ ... ] |

## 1. Ringkasan

Harga pangan seperti cabai dan beras sering berubah tajam akibat musim, cuaca, dan distribusi. Proyek ini membangun model forecasting time series untuk memperkirakan **harga hari berikutnya**, lalu membandingkan tiga pendekatan model dengan protokol evaluasi yang ketat (split kronologis, tanpa data leakage, test set dipakai sekali).

Hasil model diposisikan sebagai **perkiraan**, bukan kepastian, sehingga dapat membantu informasi pasar jangka pendek bagi konsumen, pedagang, dan pemerintah daerah.

**Temuan akhir (*test set* 225 hari, dievaluasi sekali):** karena harga sangat persisten (autokorelasi lag 1 = 0,995), prediksi naif (harga kemarin) sulit dikalahkan. **XGBoost Tuned (`selisih`)** menjadi satu-satunya model yang mengungguli prediksi naif (`688,62` vs `753,99 Rp/kg`, **-8,67%**). Lihat Bab 8.

## 2. Keterkaitan dengan SDGs

| Komponen | Isi |
|---|---|
| SDG | SDG 2: Tanpa Kelaparan |
| Target | Target 2.c: menjamin pasar komoditas pangan berfungsi baik dan informasi pasar tersedia tepat waktu untuk membatasi volatilitas harga pangan yang ekstrem |
| Masalah nyata | Lonjakan harga cabai dan beras merugikan rumah tangga berpenghasilan rendah, petani dan pedagang kecil, serta pemerintah daerah |
| Peran ML | Mempelajari tren, musiman, dan ketergantungan antar-hari untuk memperkirakan harga berikutnya |
| Kontribusi | Tidak langsung, lewat informasi harga yang lebih terukur |

## 3. Learning Problem

| Komponen | Isi |
|---|---|
| **Target** | Harga eceran harian cabai rawit merah (Rp/kg) pada hari berikutnya. Regresi / forecasting time series satu langkah ke depan |
| **Objective** | Meminimalkan MSE. Metrik utama: MAE. Pelengkap: RMSE dan MAPE. Pembanding: prediksi naif (harga kemarin) |
| **Data** | Time series harian dari PIHPS Nasional & Open-Meteo Weather API: 1.504 hari kalender kontinu (1 Januari 2022 s.d. 12 Februari 2026), difokuskan pada 6 provinsi di Pulau Jawa (Banten, DKI Jakarta, Jawa Barat, Jawa Tengah, DI Yogyakarta, Jawa Timur) dengan target harga agregat rata-rata Jawa. Data berurutan waktu dan non-i.i.d. |

> Catatan cakupan: komoditas yang dimodelkan saat ini adalah **cabai rawit merah**. Cadangan beras medium tidak termasuk dalam pipeline yang sudah dikerjakan.

## 4. Dataset

| Sumber | Tautan | Catatan |
|---|---|---|
| PIHPS Nasional (Bank Indonesia) | https://www.bi.go.id/hargapangan | Sumber resmi harga pangan strategis. Pencacahan pada hari kerja, jadi akhir pekan kosong |
| Open-Meteo Weather API | https://open-meteo.com | Data temperatur harian rata-rata (°C) untuk 6 provinsi di Pulau Jawa periode 2022–2026. Diambil lewat `src/data_loader.py` |
| Kaggle: Indonesia Commodity Price (PIHPS) | https://www.kaggle.com/datasets/muhyusuf1112/indonesia-commodity-price-based-piphs-source | CSV, harga ritel harian 10 komoditas pangan strategis di 34 provinsi, bersumber dari PIHPS Bank Indonesia. Periode 1 Januari 2022 s.d. 12 Februari 2026 (~1.460 hari), lebih dari 500.000 titik data. **Sumber utama proyek ini** |
| WFP Indonesia Food Prices (HDX) | https://data.humdata.org/dataset/wfp-food-prices-for-indonesia | CSV, periode 2007 sampai Mei 2024, sumber BPS dan PIHPS. Dipertimbangkan sebagai pembanding, tidak dipakai dalam pipeline |

Dataset **tidak diunggah** ke repository (lihat `.gitignore`). Unduh sendiri dan simpan di `data/raw/`.

Cek ukuran dan rentang data (sesuaikan nama file dan kolom):

```python
import pandas as pd

df = pd.read_csv("data/raw/nama_file.csv")
print(df.shape)
df.info()
print(df.head())

# contoh: rentang tanggal dan nilai hilang (sesuaikan nama kolom)
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# print(df["date"].min(), df["date"].max())
# print(df.isna().sum())
```

## 5. Rencana dan Status Tiga Model

| Model | Pilihan | Alasan awal | Status |
|---|---|---|---|
| 1. Baseline | Linear Regression, Ridge, dan ElasticNet pada lag harga dan fitur turunan. Pembanding: prediksi naif | Sederhana dan mudah dijelaskan | Didesain dan di-*tuning* (Minggu 3–4) |
| 2. Advanced | XGBoost pada lag, statistik bergulir, hari dalam minggu, dan bulan | Menangkap hubungan non-linear dan musiman dari fitur tabular | Didesain dan di-*tuning* dengan `RandomizedSearchCV` (Minggu 3–4) |
| 3. Deep learning | LSTM pada jendela 14 hari, minimal 10 epoch | Mempelajari ketergantungan sekuensial tanpa fitur lag manual | Desain awal (v0) dan optimasi final (50 epoch, best@49) selesai (Minggu 4–5) |

## 6. Alur Lifecycle (L-M-O-P)

- **[L] Learning Problem:** rumusan masalah, dataset, EDA, data preparation. *(selesai)*
- **[M] Model:** desain baseline, XGBoost, dan LSTM beserta hypothesis space dan inductive bias. *(selesai)*
- **[O] Optimization:** tuning, early stopping, validasi walk-forward, diagnosis training. *(tuning baseline, XGBoost, dan LSTM selesai)*
- **[P] Performance:** evaluasi di test set, perbandingan model, analisis kesalahan, iterasi. *(evaluasi & analisis di `06_evaluation_comparison.ipynb` selesai; finalisasi laporan & video berjalan)*

## 7. Penjelasan Notebook (01 – 06)

### 7.1 `01_learning_problem_eda.ipynb` — Learning Problem, Audit Data & Splitting (`[L]`)
- **PIC:** Raihan Firdaus Alfaritsi (NIM: 244311055) · **Partner:** Muhammad Raufa Hafid Widodo (NIM: 244311052)
- **Fokus & Cakupan:** Merumuskan *learning problem* regresi deret waktu 1 langkah ke depan ($t+1$) untuk harga eceran harian cabai rawit merah agregat 6 provinsi di Pulau Jawa dengan metrik utama **MAE**, pelengkap **RMSE** & **MAPE**, serta pembanding prediksi naif ($\hat{y}_{t+1} = y_t$).
- **Audit Data Mentah:**
  - Data harga PIHPS (`final_komoditas_tradisional_cabai_rawit_2022_2026.csv`, 1.417 observasi) dan data suhu Open-Meteo (`weather_openmeteo_jawa_2022_2026.csv`, 1.504 hari kalender) rentang `2022-01-01` s.d. `2026-02-12`.
  - **Duplikasi & Gap:** 0 tanggal ganda; ditemukan 87 hari tanpa pencatatan harga (5,78% dari 1.504 hari), terdiri dari 82 hari akhir pekan dan 5 hari libur kerja/nasional.
  - **Outlier (*Price Shocks*) & Distribusi:** Terdeteksi 6 observasi di atas batas atas IQR (Rp 90.829,17) dengan puncak Rp 94.791,67 pada `2022-07-12`. Seluruh lonjakan dipertahankan (tanpa *clipping* atau penghapusan) karena merupakan fenomena ekonomi nyata saat hari raya dan gangguan panen. Distribusi bersifat *right-skewed* (*skewness* = `+0,880`) dan korelasi Pearson harga terhadap suhu harian tercatat `-0,1795`.
- **Pembersihan Anti-Leakage & Split Kronologis:**
  - *Reindexing* ke kalender harian kontinu (`freq='D'`, 1.504 hari) dengan imputasi *forward-fill* (`ffill`) murni dari masa lalu ke masa kini, lalu digabung dengan rata-rata suhu Jawa.
  - *Data balancing* tidak diterapkan karena merupakan regresi deret waktu kontinu (*resampling* acak akan merusak autokorelasi).
  - Data dibagi secara sekuensial tanpa *shuffling* menjadi `train.csv` (1.053 baris / 70,01%, `2022-01-01` s.d. `2024-11-18`), `val.csv` (226 baris / 15,03%, `2024-11-19` s.d. `2025-07-02`), dan `test.csv` (225 baris / 14,96%, `2025-07-03` s.d. `2026-02-12` — dikunci hingga evaluasi akhir).

### 7.2 `02_data_preparation.ipynb` — EDA Latih, Feature Engineering & Transformasi (`[L]`)
- **PIC:** Muhammad Raufa Hafid Widodo (NIM: 244311052) · **Partner:** Raihan Firdaus Alfaritsi (NIM: 244311055)
- **Protokol Anti-Leakage:** Hanya memuat `train.csv` dan `val.csv` (`test.csv` tidak disentuh). Keputusan fitur diambil murni dari data latih.
- **EDA Eksklusif Data Latih:**
  - Rata-rata harga latih Rp 47.388,70/kg (std Rp 13.662,57/kg, median Rp 42.875,00/kg, max Rp 94.791,67/kg, *skewness* `+1,15`), dengan rata-rata harga bulanan tertinggi pada Desember, Juli, Juni, dan Maret.
  - **Autokorelasi (ACF):** Lag 1 = `0,995`, Lag 2 = `0,987`, Lag 7 = `0,921`, Lag 14 = `0,779`, Lag 30 = `0,387` — memvalidasi kuatnya persistensi harga dan pemilihan fitur lag serta *rolling window*.
  - **Lonjakan Harian:** Ditemukan 25 lonjakan perubahan harian (> 3 simpangan baku), dengan 3 di antaranya berada dalam jarak ≤ 7 hari dari hari raya.
- **Feature Engineering (`HORIZON = 1`):**
  - Membentuk 14 fitur yang seluruhnya hanya memakai informasi hingga hari $t$: `harga_t`, `lag_1`, `lag_2`, `lag_7`, `roll_mean_7`, `roll_std_7`, `roll_mean_14`, `roll_std_14`, `selisih_1`, `dow`, `month`, `month_sin`, `month_cos`, dan indikator biner `dekat_hari_raya` (jarak ≤ 7 hari dari Idul Fitri, Tahun Baru, dan Natal). Logika fitur dimodularkan di `src/features.py`.
  - Membuang 14 baris *warm-up* akibat lag/rolling dan mengelompokkan `split` berdasarkan `target_date` ($t+1$), menghasilkan 1.039 sampel tabular latih dan 226 sampel tabular validasi.
- **Transformasi & Verifikasi:**
  - Menyimpan data tanpa *scaling* (`features_train.csv`, `features_val.csv`) untuk model berbasis pohon, serta data hasil `MinMaxScaler` yang di-*fit* hanya pada data latih (`x_scaler.joblib`, `y_scaler.joblib`, `features_scaled_train.csv`, `features_scaled_val.csv`) untuk model linear dan LSTM.
  - Membentuk tensor 3D *sliding window* LSTM (`WINDOW = 14`, fitur `harga_t`) dengan dimensi `X_train` `(1026, 14, 1)` dan `X_val` `(226, 14, 1)` pada `lstm_windows_W14.npz`.
  - Seluruh 5 uji *anti-leakage* lulus dan jumlah sampel tiap split dicatat di `reports/sample_counts_hafid.csv`.

### 7.3 `03_model_design_baseline_ml.ipynb` — Model 1 Baseline: Desain (`[M]`)
- **Cakupan:** Desain dan evaluasi awal **Model 1 (Baseline)** (Bab 6.1.1 – 6.1.5) tanpa menyentuh test set.
- **Data & Model:** Menggunakan fitur ber-scaling (`features_scaled_train.csv` & `features_scaled_val.csv`) dengan target `y` dan `harga_t` dalam satuan asli (Rp/kg). Membandingkan **Linear Regression** dan **Ridge Regression** (regularisasi L2 dengan `ALPHA_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]`) terhadap pembanding **Naif** (`harga_t`).
- **Formulasi Target (`level` vs `selisih`):** Karena autokorelasi harga sangat tinggi (lag 1 ≈ `0,995`), selain memprediksi harga langsung (`level`), diuji pula prediksi perubahan harian (`selisih = y - harga_t`, lalu direkonstruksi menjadi `harga_t + prediksi`) agar model tidak sekadar meniru harga hari ini.
- **Seleksi & Evaluasi:** Pemilihan `alpha` dan konfigurasi terbaik melalui `TimeSeriesSplit(n_splits=5)` pada **data latih saja** (berdasarkan rata-rata `cv_MAE`), lalu model terpilih dilatih ulang pada seluruh data latih dan dievaluasi sekali di *validation set* (MAE, RMSE, MAPE).
- **Diagnostik & Artefak:** Menganalisis penyusutan koefisien akibat multikolinearitas fitur lag/rolling, memvisualisasikan kurva `alpha` vs `cv_MAE` serta prediksi vs aktual, mengaudit 10 galat terbesar, dan menyimpan hasil ke `models/model1_baseline.joblib`, `reports/pred_val_model1.csv`, `reports/val_scores_baseline.csv`, serta `reports/model1_config.json`.

### 7.4 `03_model_design_advanced_ml.ipynb` — Model 2 Advanced: XGBoost, Desain (`[M]`)
- **Cakupan:** Desain, pelatihan awal, dan perbandingan awal **Model 2 (Advanced)** (Bab 6.2.1 – 6.2.3) terhadap Model 1 Baseline pada *validation set* (test set tetap tidak dimuat).
- **Data & Arsitektur:** Menggunakan tabel fitur **tanpa scaling** (`features_train.csv` & `features_val.csv`) karena pohon keputusan invarian terhadap transformasi monotonik dan menjaga interpretabilitas *threshold* dalam satuan Rp/kg. Model yang digunakan adalah **XGBoost Regressor** (*Gradient Boosted Decision Trees*) dengan parameter awal `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, dan `reg_lambda=1.0`.
- **Hypothesis Space & Formulasi Target:** Menguji `XGBoost (level)` dan `XGBoost (selisih)` dengan `TimeSeriesSplit(n_splits=5)` pada data latih. Pengujian target `selisih` krusial karena prediksi pohon bersifat *piecewise-constant* dan tidak dapat mengekstrapolasi di luar rentang harga pada data latih.
- **Analisis & Perbandingan Awal:** Mengevaluasi indikasi *overfitting* melalui rasio `Val MAE / Train MAE`, memetakan *gain-based feature importance*, mengaudit 10 galat terbesar, membandingkan performa terhadap Naif dan Model 1 Baseline, serta menyimpan keluaran ke `models/model2_advanced.joblib`, `reports/pred_val_model2.csv`, `reports/val_scores_advanced.csv`, dan `reports/model2_config.json`.

### 7.5 `04_tuning_baseline_ml.ipynb` — Tuning Model 1 Baseline (`[M → O]`, Minggu 4)
- **Cakupan:** Melengkapi Bab 6.1.4 dengan tuning yang lebih lengkap dan mencatat skor **sebelum vs sesudah tuning**. Test set tidak dimuat.
- **Search Space:** target `level` dan `selisih`; Ridge dengan 15 nilai `alpha` logaritmik (0,001 s.d. 10.000); ElasticNet dengan 11 nilai `alpha` (0,01 s.d. 1.000) dan `l1_ratio` ∈ {0,1; 0,5; 0,9}.
- **Metode:** *grid search* dengan `TimeSeriesSplit(n_splits=5)` pada data latih. Skor lipatan dihitung dalam Rp/kg agar target `level` dan `selisih` dapat dibandingkan secara adil.
- **Konfigurasi terbaik:** **Ridge, target `selisih`, `alpha = 10.000`** (`cv_MAE` = 692,53). Sebagian besar kombinasi `selisih` (Ridge maupun ElasticNet) memiliki `cv_MAE` hampir identik (sekitar 692,5–692,6).
- **Kontrol overfitting:** regularisasi `alpha`; selisih MAE latih vs validation dicatat di notebook.
- **Artefak:** `reports/tuning_baseline_cv_search.csv`, `reports/tuning_baseline_results.csv`, `reports/model1_tuned_config.json`.

### 7.6 `04_tuning_advanced_ml.ipynb` — Tuning & Kontrol Overfitting Model 2 XGBoost (`[O]`, Minggu 4)
- **PIC:** Raihan Firdaus Alfaritsi
- **Cakupan:** Bab 6.2.4 (tuning) dan 6.2.5 (kontrol overfitting). Test set tidak dimuat.
- **Search Space (`RandomizedSearchCV` + `TimeSeriesSplit`):** `n_estimators` {100, 200, 300, 500}, `learning_rate` {0,01; 0,03; 0,05; 0,1}, `max_depth` {2–6}, `min_child_weight` {1, 3, 5, 10}, `subsample` & `colsample_bytree` {0,6; 0,8; 1,0}, `gamma` {0; 0,1; 0,5}, `reg_alpha` {0; 0,1; 1; 10}, `reg_lambda` {0,5; 1; 5; 10}. Dijalankan untuk target `level` dan `selisih`.
- **Konfigurasi terbaik (target `selisih`):** `n_estimators=100`, `learning_rate=0.01`, `max_depth=3`, `min_child_weight=3`, `subsample=0.6`, `colsample_bytree=1.0`, `gamma=0.5`, `reg_alpha=0.1`, `reg_lambda=1.0` (`cv_MAE` = 683,76 Rp/kg).
- **Kontrol overfitting:** pembatasan struktur pohon, regularisasi bobot daun (L1/L2), subsampling baris dan kolom, serta *shrinkage* dengan pemantauan kurva train vs CV per iterasi boosting.
- **Artefak:** `models/model2_advanced_tuned.joblib`, `reports/pred_val_model2_tuned.csv`, `reports/val_scores_advanced_tuned.csv`, `reports/model2_tuned_config.json`.

### 7.7 `04_deep_learning_design.ipynb` — Model 3 LSTM, Desain & Training Awal (`[M → O]`, Minggu 4)
- **Cakupan:** Bab 6.3.1 – 6.3.3 dan 6.3.5. Versi awal untuk memastikan model berjalan *end-to-end* dan loss menurun. Test set tidak dimuat.
- **Alasan memilih LSTM:** data harian berurutan dengan autokorelasi yang menurun perlahan (≈ 0,92 pada lag 7 dan ≈ 0,78 pada lag 14). Alternatif yang dipertimbangkan: MLP pada fitur lag dan CNN 1D.
- **Arsitektur:** Input `(14, 1)` → LSTM 32 unit → Dropout 0,2 → Dense 16 (ReLU) → Dense 1. Total **4.897 parameter**. Optimizer lr = 0,001, batch 32, 20 epoch, seed 42.
- **Preprocessing DL:** MinMax di-*fit* hanya pada data latih, tanpa augmentasi (menjaga urutan waktu), sampel jendela diacak saat training sedangkan validation tetap berurutan.
- **Sanity check:** uji hafal batch kecil (64 sampel) dan pemeriksaan loss menurun.
- **Artefak:** `reports/model3_summary.txt`, `reports/model3_v0_config.json`, `reports/dl_v0_history.csv`, `reports/pred_val_model3_v0.csv`.

### 7.8 `05_deep_learning_optimization.ipynb` — Optimasi & Training Final Model 3 LSTM (`[O]`, Minggu 5 / LKM14)
- **PIC:** Raihan Firdaus Alfaritsi
- **Cakupan:** Bab 6.3.4 (konfigurasi training), 6.3.6 (training final minimal 10 epoch & pencatatan waktu/resource), dan 6.3.7 (penyimpanan model terbaik & `model.summary()`). Test set tidak dimuat.
- **Konfigurasi & Eksperimen:** Optimizer `Adam`, loss `MSE`, metrik `MAE`, dengan callbacks `EarlyStopping(patience=10, start_from_epoch=10, restore_best_weights=True)`, `ReduceLROnPlateau`, dan `ModelCheckpoint`. Menguji 4 konfigurasi (variasi `units`, `dropout`, `L2`, `learning_rate`, dan `batch_size`).
- **Konfigurasi terbaik (`Exp_3_U48_LR5e4`):** LSTM `48` unit → Dropout `0,3` → Dense `16` (`L2=1e-4`) → Dense `1`, `lr=5e-4`, `batch=16`.
- **Training final & Diagnosis:** Berjalan **50 epoch** (`best_epoch = 49`) dalam **34,42 detik** (`0,688 detik/epoch`) di **Google Colab (CPU)**. `val_MAE` turun **24,05%** dari `2.981,81` (`LSTM v0`) menjadi **2.264,66 Rp/kg** (`RMSE = 3.287,19 Rp/kg`, `MAPE = 4,04%`) dengan kurva loss & MAE yang konvergen mulus tanpa indikasi overfitting parah.
- **Artefak:** `models/model3_lstm_best.keras`, `reports/model3_final_summary.txt`, `reports/dl_optimization_experiments.csv`, `reports/dl_final_history.csv`, `reports/pred_val_model3_final.csv`, `reports/model3_final_config.json`.

### 7.9 `06_evaluation_comparison.ipynb` — Evaluasi Akhir & Perbandingan Test Set (`[P]`, Minggu 6)
- **Cakupan:** Bab 7.1–7.5 & Bab 9.2 laporan akhir. Mengevaluasi **satu kali** keempat model (`Naif`, `Ridge Tuned`, `XGBoost Tuned`, `LSTM Final`) pada **225 hari *test set*** (`2025-07-03` s.d. `2026-02-12`) tanpa kebocoran data.
- **Keluaran:** Tabel perbandingan `MAE`, `RMSE`, `MAPE_%`, waktu inferensi (diukur untuk 225 sampel sekaligus di Colab CPU), Grafik 12 & 13, analisis kesalahan (`dekat_hari_raya` ±7 hari khusus Idul Fitri/1 Jan/25 Des vs hari biasa, per bulan, 10 galat terbesar), serta tabel Umpan Balik Lifecycle.

### 7.10 Modul `src/` & Integrasi Live Streamlit (`streamlitcabai/`)
| File | Isi |
|---|---|
| `src/data_loader.py` | Memuat dan membersihkan data harga serta cuaca (termasuk pengambilan Open-Meteo), dan split kronologis |
| `src/features.py` | Kalender hari raya, indikator `dekat_hari_raya`, dan pembentukan fitur supervised tanpa leakage (`build_supervised`) |
| `src/config.py` | Konfigurasi terpusat API live PIHPS (`https://api-harga-pangan-data-science.vercel.app`), ID komoditas `com_16`, dan 6 provinsi Jawa |
| `src/api_pihps.py` | Klien API PIHPS (`/harga/historis`, maks 90 hari, tanpa `/harga/terbaru` demi konsistensi), reindex harian, `ffill`, agregasi Jawa, & cache `data/live/` |
| `src/predict.py` | Membangun fitur hari terakhir ($t$) dan menghasilkan prediksi besok ($t+1$) dari model tersimpan dengan fallback `Naif` + logging ke `data/live/riwayat_prediksi.csv` |
| `streamlitcabai/app.py` | Dashboard interaktif evaluasi model & halaman `11. Prediksi Live (API PIHPS)` serta pengisian otomatis harga terakhir Naif dari API |

## 8. Hasil Evaluasi (Validation Set & Test Set)

### 8.1 Hasil Validation Set (226 hari, `2024-11-19` s.d. `2025-07-02`)

| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| Naif (harga kemarin) | 1.114,01 | 2.456,75 | 1,96 |
| Model 1: Ridge sebelum tuning (`alpha=1`, `level`) | 1.305,11 | 2.408,38 | 2,30 |
| Model 1: Ridge sesudah tuning (`alpha=10.000`, `selisih`) | 1.119,23 | 2.456,65 | 1,97 |
| Model 2: XGBoost awal (`selisih`) | 1.131,01 | 2.378,01 | 1,94 |
| **Model 2: XGBoost tuned (`selisih`)** | **1.076,79** | **2.386,79** | **1,88** |
| Model 3: LSTM v0 (belum di-tuning) | 2.981,81 | 4.001,10 | 4,90 |
| Model 3: LSTM final (tuned, 50 epoch) | 2.264,66 | 3.287,19 | 4,04 |

Pembacaan sementara:
- **Formulasi `selisih` konsisten lebih baik daripada `level`** pada Model 1 maupun Model 2. Prediksi `level` cenderung hanya meniru `harga_t`, dan pohon tidak dapat mengekstrapolasi di luar rentang harga latih.
- **XGBoost tuned (`selisih`) adalah satu-satunya model yang mengalahkan naif pada MAE**, dengan selisih sekitar 3,3% (1.076,79 vs 1.114,01). Selisih ini kecil, sehingga perlu dikonfirmasi lewat validasi walk-forward dan analisis per periode sebelum disimpulkan.
- **Ridge tuned praktis setara dengan naif** (MAE sekitar 0,5% lebih tinggi). Tuning memperbaiki Ridge dibanding konfigurasi awal, tetapi belum melampaui naif.
- **LSTM final menurunkan MAE sebesar 24,05% dibanding LSTM v0** (`2.981,81` → `2.264,66` Rp/kg), namun masih berada di bawah model tabular dan prediksi naif pada dataset berukuran ~1.000 sampel ini.

### 8.2 Hasil Akhir Test Set (225 hari, `2025-07-03` s.d. `2026-02-12`)

| Model | Test MAE (Rp/kg) | Test RMSE (Rp/kg) | Test MAPE (%) | Waktu Inferensi (225 sampel) | Δ MAE vs Naif |
|---|---:|---:|---:|---:|---:|
| **Model 2: XGBoost Tuned (`selisih`)** | **688,62** | **1.332,56** | **1,39** | 9,76 ms | **-8,67%** |
| Naif (`harga_t`) | 753,99 | 1.451,58 | 1,51 | 0,09 ms | 0,00% |
| Model 1: Ridge Tuned (`selisih`) | 757,27 | 1.452,30 | 1,52 | 0,60 ms | +0,44% |
| Model 3: LSTM Final | 1.553,97 | 2.243,69 | 3,24 | 522,46 ms | +106,10% |
- Model yang unggul pada MAE tidak otomatis unggul pada RMSE. Lonjakan harga (hari raya, gangguan panen) tetap menjadi sumber galat terbesar dan akan dibahas di analisis kesalahan.

## 9. Struktur Repository

```
.
├── data/
│   ├── raw/                 # dataset asli (tidak di-commit)
│   ├── processed/           # data hasil preprocessing
│   └── live/                # cache harga live API & riwayat prediksi harian
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb        # [L]
│   ├── 02_data_preparation.ipynb            # [L]
│   ├── 03_model_design_baseline_ml.ipynb    # [M] Model 1 Baseline
│   ├── 03_model_design_advanced_ml.ipynb    # [M] Model 2 Advanced (XGBoost)
│   ├── 04_tuning_baseline_ml.ipynb          # [M→O] Tuning Model 1
│   ├── 04_tuning_advanced_ml.ipynb          # [O] Tuning Model 2
│   ├── 04_deep_learning_design.ipynb        # [M→O] Model 3 LSTM v0
│   ├── 05_deep_learning_optimization.ipynb  # [O] Tuning & Optimasi LSTM (Minggu 5 / LKM14)
│   └── 06_evaluation_comparison.ipynb       # [P] Evaluasi Final Test Set (Minggu 6)
├── src/
│   ├── config.py            # konfigurasi API PIHPS & 6 provinsi Jawa
│   ├── api_pihps.py         # klien endpoint /harga/historis + cache lokal
│   ├── data_loader.py       # loading, cleaning, split kronologis
│   ├── features.py          # fitur lag/rolling/kalender
│   └── predict.py           # inferensi t+1 & logging riwayat prediksi live
├── streamlitcabai/
│   ├── app.py               # dashboard Streamlit + Prediksi Live API PIHPS
│   └── requirements.txt
├── models/                  # model tersimpan (dibuat saat eksekusi lokal/Colab)
├── reports/
│   ├── figures/
│   ├── dl_v0_history.csv
│   ├── laporan-akhir-proyek-cabai.docx
│   ├── model1_config.json
│   ├── model1_tuned_config.json
│   ├── model2_config.json
│   ├── model3_summary.txt
│   ├── model3_v0_config.json
│   ├── pred_val_model1.csv
│   ├── pred_val_model3_v0.csv
│   ├── sample_counts_hafid.csv
│   ├── tuning_baseline_cv_search.csv
│   ├── tuning_baseline_results.csv
│   └── val_scores_baseline.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## 10. Cara Menjalankan

1. Clone repository dan masuk ke foldernya.
2. Buat environment dan pasang dependensi:

   ```bash
   python -m venv .venv
   source .venv/bin/activate    # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Unduh dataset ke `data/raw/` (lihat bagian 4).
4. Jalankan notebook berurutan: `01` → `02` → `03` (baseline dan advanced) → `04` (tuning baseline, tuning advanced, LSTM design) → `05_deep_learning_optimization` → `06_evaluation_comparison`. Notebook juga dapat dijalankan di Google Colab atau Kaggle (notebook akan mendeteksi Colab dan memakai `ROOT` yang sesuai).
5. Untuk menjalankan dashboard Streamlit (termasuk integrasi API live PIHPS):
   ```bash
   pip install -r streamlitcabai/requirements.txt
   streamlit run streamlitcabai/app.py
   ```

Library utama: `numpy`, `pandas`, `requests`, `scikit-learn`, `matplotlib`, `seaborn`, `xgboost`, dan `tensorflow` (Keras). Versi persisnya dicatat di `requirements.txt` setelah environment final.

**Reproducibility:**
- Random seed 42 di semua library.
- Notebook dapat dijalankan ulang dari awal sampai akhir.
- Test set tidak dipakai saat training atau tuning.
- Versi library tercatat.

## 11. Pertimbangan Etika

- **Salah prediksi** dapat memicu keputusan merugikan (penimbunan, panic buying), jadi hasil diposisikan sebagai perkiraan. Keunggulan model atas prediksi naif saat ini masih tipis, sehingga hasil tidak boleh dibaca sebagai prediksi yang pasti.
- **Bias wilayah dan periode:** daerah atau periode dengan data sedikit bisa kurang terwakili. Target adalah agregat 6 provinsi di Jawa sehingga tidak mewakili provinsi lain. Laporkan performa per periode.
- **Lonjakan tak terduga** (cuaca ekstrem, kebijakan) sulit diprediksi dan akan dibahas dalam analisis kesalahan.
- **Privasi:** data harga bersifat agregat, risiko privasi rendah.

## 12. Status Pengerjaan

**Minggu 1 [L]**
- [x] Target dan jenis tugas ML jelas
- [x] Objective dan metrik utama ditentukan
- [x] Dataset dapat diakses dan ukurannya dicek
- [x] Minimal 2 referensi terkumpul
- [x] Ide berasal dari mahasiswa dan selaras dengan SDG 2 (Target 2.c)
- [x] Peran ML dan kontribusi terhadap SDG dijelaskan
- [x] Pertimbangan etika dicatat
- [x] Repository dibuat dan dosen ditambahkan sebagai collaborator
- [x] Ide, SDG, dan dataset disetujui dosen (Checkpoint 1)

**Minggu 2 [L]**
- [x] Informasi dataset (baris, kolom, tipe, ukuran, format) & deskripsi fitur (Bab 4.1–4.2)
- [x] Analisis kondisi data: missing, duplikat, outlier, noise (Bab 4.3)
- [x] EDA visualisasi tren, musiman, lonjakan hari raya (Bab 4.4)
- [x] Data cleaning (imputasi masa lalu / anti-leakage) (Bab 5.1)
- [x] Feature engineering (lag, rolling, fitur kalender) (Bab 5.2)
- [x] Transformasi data (scaling fit hanya pada data latih, window LSTM) (Bab 5.3)
- [x] Splitting kronologis ~70/15/15 tanpa shuffle (Bab 5.4)
- [x] Data balancing: justifikasi mengapa tidak diterapkan (Bab 5.5)
- [x] Ringkasan Apa–Mengapa–Bagaimana (Bab 5.6)

**Minggu 3 [M]**
- [x] Model 1 Baseline: Linear Regression & Ridge, formulasi `level` vs `selisih` (Bab 6.1.1–6.1.5)
- [x] Model 2 Advanced: XGBoost, hypothesis space, perbandingan awal (Bab 6.2.1–6.2.3)

**Minggu 4 [M → O]**
- [x] Tuning Model 1 dengan `TimeSeriesSplit`, skor sebelum vs sesudah tuning (Bab 6.1.4)
- [x] Tuning Model 2 dengan `RandomizedSearchCV` + `TimeSeriesSplit`, kontrol overfitting (Bab 6.2.4–6.2.5)
- [x] Model 3 LSTM: jenis, arsitektur, preprocessing DL, training awal 20 epoch (Bab 6.3.1–6.3.3, 6.3.5)
- [x] Melengkapi seluruh catatan `[ ... ]` di notebook 03 dan 04

**Minggu 5 [O] (LKM14)**
- [x] Konfigurasi training DL & minimal 2 eksperimen (4 eksperimen variasi LR, batch size, dropout/L2, units) (Bab 6.3.4)
- [x] Training final LSTM minimal 10 epoch (50 epoch, best@49), waktu training (`34,42s`) & resource (`Google Colab`, `CPU`) tercatat (Bab 6.3.6)
- [x] Plot Training & Validation Loss + Metric per epoch dan diagnosis training
- [x] Model terbaik (`model3_lstm_best.keras`) & `model.summary()` tersimpan (`05_deep_learning_optimization.ipynb`, Bab 6.3.7)

**Minggu 6 [P] (Saat Ini — Finalisasi)**
- [x] Evaluasi empat model di *test set* (sekali, 225 hari) dan perbandingan dengan naif (`06_evaluation_comparison.ipynb`)
- [x] Analisis kesalahan (`dekat_hari_raya`, per bulan, 10 galat terbesar) & tabel Umpan Balik Lifecycle
- [x] Draf laporan akhir (`reports/laporan_akhir_proyek.md`) & rencana pengembangan multi-komoditas (`reports/plan_multi_commodity.md`)
- [ ] Finalisasi laporan Google Docs, video pembahasan, dan presentasi

## 13. Referensi

1. Amirudin, Prasetyo, S. A., & Triono, G. (2025). *[Judul lengkap, verifikasi dari dokumen asli]*. Universitas Budi Luhur.
2. [Penulis]. (2026). *[Judul lengkap, verifikasi dari dokumen asli]*. Jurnal Informatika Terpadu, 12(1).
3. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.
5. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780.
6. United Nations. (n.d.). *Transforming our world: The 2030 Agenda for Sustainable Development*. https://sdgs.un.org/2030agenda

---

## 14. Pengembangan Lanjutan: Panel Multi-Komoditas 10×6 (`feature/panel-10x6`)

> **Status Branch:** Pengembangan ini berada pada branch `feature/panel-10x6` (**belum di-merge ke `main`** dan **belum di-deploy**), mencakup Tahap 1–9 (panel, strategi, test satu kali, dashboard, model dua tahap, interval conformal, sistem H+1). Seluruh bagian proyek UAS sebelumnya (Bagian 1–13 dan `streamlitcabai/`) dipertahankan tanpa perubahan.

### 14.1 Tujuan & Cakupan
Memperluas peramalan harga harian H+1 ($t \to t+1$) dari 1 komoditas agregat menjadi panel **10 komoditas pasar tradisional × 6 provinsi di Pulau Jawa = 60 deret komoditas-provinsi** (`beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`, `daging_ayam`, `telur_ayam`, `bawang_merah`, `bawang_putih`, `cabai_merah`, `cabai_rawit`) untuk keperluan penulisan artikel ilmiah.

### 14.2 Protokol Split & Anti-Leakage
- **Panel kontinu:** 1.504 hari kalender per deret (`2022-01-01` s.d. `2026-02-12`, total 90.240 baris) dengan *forward-fill* terisolasi per deret hanya dari masa lalu, serta penanda `is_observed`.
- **Fitur Tahap 2 (29 numerik + 2 kategorikal):** 9 dasar, 6 relatif/skala-bebas, 7 persistensi, 2 spasial antar-provinsi pada hari $t$, 5 kalender `target_date` (diketahui sebelumnya), dan `commodity`/`province` (tanpa fitur cuaca). Setelah *warm-up* 30 hari dibuang, fitur tersedia mulai `target_date = 2022-02-01`.
- **Split kronologis berbasis `target_date`:**
  - **Train:** `2022-02-01` s.d. `2024-11-18` (1.022 baris/deret; 57.204 baris *observed* untuk training & 3-fold CV).
  - **Validation:** `2024-11-19` s.d. `2025-07-02` (226 kalender / 217 *observed* per deret = 13.020 baris; dipakai **hanya** untuk seleksi strategi).
  - **Test:** `2025-07-03` s.d. `2026-02-12` (225 kalender / 217 *observed* per deret = 13.020 baris; dievaluasi **satu kali saja** pada Tahap 4).
- **Training & Evaluasi Observed-Only:** Baris target hasil *forward-fill* (`is_observed_target = False`) dikeluarkan dari pelatihan dan metrik utama agar akurasi tidak terinflasi oleh galat nol artifisial.

### 14.3 Strategi yang Dibandingkan
1. **`local_xgb`:** 60 model XGBoost terpisah (target `y_diff`, 29 fitur numerik).
2. **`global_xgb`:** 1 model XGBoost global (target `y_pct = y_diff / price_t`, 20 fitur relatif/persistensi/spasial/kalender + one-hot tetap 10 komoditas & 6 provinsi).
3. **`per_commodity_xgb` (Utama):** 10 model XGBoost per komoditas (target `y_pct`, 20 fitur relatif + one-hot 6 provinsi) — terpilih dari validation Tahap 3.
4. **`global_ridge`:** 1 Ridge global sebagai pembanding linear (fitur & target sama dengan `global_xgb`, `StandardScaler` di-fit hanya pada data latih).
5. **`selective_hybrid` (Sekunder Pra-Terdaftar):** memakai prediksi `global_xgb` hanya untuk 4 komoditas volatil (`cabai_merah`, `cabai_rawit`, `telur_ayam`, `bawang_merah`), dan baseline `naive` (`price_t`) untuk 6 komoditas lainnya (ditetapkan di muka dari hasil validation sebelum test dibuka).
6. **`naive`:** baseline persistensi ($\hat{y}_{t+1} = \text{price}_t$).

### 14.4 Hasil Akhir Test Set (60 Deret × 217 Hari Observed)
Model final di-refit pada gabungan `train + validation observed` (70.224 baris) dengan hyperparameter terpilih dari CV train (`n_jobs=1`, `random_state=42`):

| Strategi | Median Perbaikan vs Naif (%) | Mean Perbaikan (%) | Deret Menang / 60 | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE |
|---|---:|---:|---:|---:|---:|---:|
| **`selective_hybrid`** | **+0,00%** | **+2,09%** | **18 / 60** | **84,24** | **0,2658%** | **0,5875** |
| `naive` | +0,00% | +0,00% | 0 / 60 | 85,94 | 0,2691% | 0,6309 |
| **`per_commodity_xgb` (Utama)** | **-1,65%** | **-1,16%** | **18 / 60** | **88,26** | **0,2810%** | **0,5939** |
| `local_xgb` | -1,76% | -5,62% | 17 / 60 | 86,08 | 0,2722% | 0,6212 |
| `global_xgb` | -5,47% | -9,45% | 22 / 60 | 85,57 | 0,2702% | 0,6591 |
| `global_ridge` | -38,21% | -211,34% | 7 / 60 | 153,24 | 0,3732% | 0,9947 |

### 14.5 Temuan Utama & Caveat
- **Persistensi komoditas stabil:** Komoditas ber-persistensi tinggi (`beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`, `bawang_putih`) memiliki tingkat *zero-change* tinggi sehingga sangat sulit dikalahkan oleh regresi penuh; keunggulan model ML terkonsentrasi pada komoditas volatil (`cabai_rawit`, `cabai_merah`, `bawang_merah`, dan `daging_ayam`/`telur_ayam`).
- **Keunggulan `selective_hybrid`:** Penerapan model ML hanya pada komoditas volatil yang tervalidasi meningkatkan rata-rata perbaikan test menjadi **+2,09%** tanpa merusak akurasi pada komoditas stabil.
- **Caveat Data & Metodologi:** (1) File sumber berasal dari folder `Cleaned_After_Imputation` pada dataset Kaggle `muhyusuf1112/indonesia-commodity-price-based-piphs-source` (Muh. Yusuf, berbasis data PIHPS Bank Indonesia; https://www.kaggle.com/datasets/muhyusuf1112/indonesia-commodity-price-based-piphs-source) dan mengandung 1.126 nilai pecahan dengan metode imputasi pengunggah dataset yang tidak terdokumentasi; (2) fitur spasial mengasumsikan harga 5 provinsi lain pada hari $t$ tersedia saat prediksi $t+1$ dibuat; (3) model final di-refit pada `train+validation observed` setelah konfigurasi dibekukan; (4) `n_jobs=1` dan seed tetap dipakai pada fit final untuk mengurangi variasi, walau angka XGBoost masih dapat bergeser kecil antar-mesin; angka resmi adalah artefak ter-commit.

### 14.6 Reproduksi Tahap 1–4 & Dashboard Results Explorer
1. Jalankan seluruh unit test (15 test):
   ```bash
   python -m unittest discover -s tests -v
   ```
2. Jalankan pipeline bertahap (Tahap 1–4):
   ```bash
   python scripts/build_panel_stage1.py
   python scripts/build_panel_stage2.py
   python scripts/run_panel_stage3.py
   python scripts/run_panel_stage4.py
   ```
3. Jalankan dashboard **Results Explorer** panel 10×6 (membaca artefak `reports/`, tanpa memodifikasi `streamlitcabai/`):
   ```bash
   pip install -r streamlit_panel/requirements.txt
   streamlit run streamlit_panel/app.py
   ```

### 14.7 Tahap 6 — Model Dua Tahap Deteksi Perubahan (Validation-Only)

**Hipotesis.** Model regresi mengalahkan naif pada hari harga berubah, tetapi membayar galat kecil pada hari harga tidak berubah. Tahap 6 menggeneralisasi `selective_hybrid` dari level komoditas ke level hari: klasifikator XGBoost global memprediksi probabilitas harga berubah besok, regresor `global_xgb` hanya dipakai bila probabilitas mencapai threshold terpilih, selain itu prediksi naif. Ini adaptasi dekomposisi *occurrence × magnitude* dari literatur intermittent demand (Teunter et al., 2011) ke perubahan harga harian.

**Protokol pra-terdaftar.** Training hanya train observed (57.204 baris); konfigurasi klasifikator (max_depth=3, learning_rate=0,05) dipilih dari Brier score out-of-fold CV kronologis 3-fold di train; threshold **0,75** dipilih dari grid 0,05–0,95 berdasarkan mean improvement out-of-fold; regresor memakai konfigurasi `global_xgb` Tahap 3 persis; seed 42, `n_jobs=1`. Validation observed (13.020 baris) dievaluasi satu kali. **Test tidak disentuh** (`target_date` maksimum 2025-07-02) dan hasil test Tahap 4 tidak dipakai memilih konfigurasi/threshold/varian.

| Strategi | Median Improvement | Mean Improvement | Deret Menang | Median MAPE | Median MASE | Aktivasi Gate |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 0,00% | 0,00% | 0/60 | 0,3866% | 0,9273 | — |
| `global_xgb` | −3,94% | −6,05% | 19/60 | 0,3796% | 0,9268 | — |
| `per_commodity_xgb` | −1,21% | −1,64% | 17/60 | 0,3887% | 0,9266 | — |
| `selective_hybrid` | 0,00% | +1,31% | 16/60 | 0,3738% | 0,8942 | — |
| **`two_stage_global`** | **0,00%** | **+1,85%** | **29/60** | **0,3653%** | **0,8884** | 25,0% |
| `two_stage_hybrid_scope` | 0,00% | +1,83% | 20/60 | 0,3655% | 0,8884 | 18,0% |

Kedua varian memenuhi kriteria pra-terdaftar (mean > hybrid +1,31%, menang ≥ 16/60, median ≥ 0,00%). Median improvement tetap tepat 0,00% karena deret stabil praktis selalu naif (aktivasi gate beras 0,0%, gula pasir 0,3%, minyak goreng 2,2%, daging sapi 2,3%; tertinggi cabai rawit 57,1% dan cabai merah 54,2%). Klasifikator: AUC validation 0,9077, Brier 0,1215. MAE hari tidak berubah turun dari 11,56 (`selective_hybrid`) menjadi 6,31 (`two_stage_global`) dengan MAE hari berubah yang nyaris sama (1.024,62 vs 1.020,95; naif 1.073,59) — gating memangkas "pajak persistensi" tanpa mengorbankan keunggulan hari berubah. Klaim tahap ini **validation-only**; tidak ada klaim performa test untuk model dua tahap. Detail: `reports/panel_stage6_summary.md`.

### 14.8 Tahap 7 — Penyempurnaan Gating (Validation-Only)

Delapan varian dibandingkan dengan seluruh seleksi (gamma, threshold, bobot) hanya dari prediksi out-of-fold CV kronologis di train; kalibrasi isotonic di-fit hanya dari OOF train; validation dievaluasi satu kali; test tidak disentuh. Kriteria pra-terdaftar per varian: mean > +1,85%, menang ≥ 29/60, median ≥ 0,00%.

| Strategi | Median Improvement | Mean Improvement | Deret Menang | Median MAPE | Median MASE |
|---|---:|---:|---:|---:|---:|
| `selective_hybrid` (pembanding) | 0,00% | +1,31% | 16/60 | 0,3738% | 0,8942 |
| `two_stage_global` (pembanding) | 0,00% | +1,85% | 29/60 | 0,3653% | 0,8884 |
| `soft_gating` (γ=1) | −1,28% | +0,28% | 22/60 | 0,3704% | 0,8928 |
| `soft_gating_gamma` (γ=2 terpilih OOF) | −0,54% | +1,20% | 22/60 | 0,3700% | 0,8952 |
| `changed_only_hard` (threshold 0,90) | 0,00% | +1,78% | 18/60 | 0,3812% | 0,8796 |
| `changed_only_soft` | −11,67% | −17,08% | 17/60 | 0,3770% | 1,0121 |
| `weighted_hard` (w=2, threshold 0,85) | 0,00% | **+2,09%** | 24/60 | 0,3679% | **0,8688** |
| `weighted_soft` | −3,29% | −1,90% | 20/60 | 0,3658% | 0,8987 |
| **`calibrated_hard`** (isotonic, threshold terkalibrasi 0,65) | **+0,04%** | **+1,86%** | **31/60** | **0,3653%** | **0,8884** |
| `calibrated_soft` | −1,01% | +0,54% | 22/60 | 0,3707% | 0,8969 |

- **`calibrated_hard` satu-satunya varian yang memenuhi kriteria**, dan median improvement-nya positif pertama kali (+0,04%). Keunggulan mean-nya sangat tipis (+1,86% vs +1,85%) karena kalibrasi isotonic monoton sehingga gate-nya hampir identik Tahap 6; nilai nyatanya probabilitas lebih jujur (Brier validation 0,1215 → 0,1163, log loss 0,3777 → 0,3632) dan lebih banyak deret menang (31/60).
- **`weighted_hard`** (regresor berbobot 2× pada hari berubah) mean tertinggi dan MASE terbaik, tetapi hanya menang 24/60 sehingga gagal kriteria wins.
- **Temuan negatif yang informatif:** semua *soft gating* kalah dari hard gate (makin tajam γ makin mendekati hard gate), dan regresor khusus hari berubah + soft gating runtuh (−17,08%) karena prediksi perubahan besar tercampur ke hari diam (MAE hari diam 42,62). Keputusan biner lebih cocok untuk data ini.
- Delapan varian dibandingkan pada validation yang sama; varian terbaik berisiko optimisme seleksi antar-varian dan harus dikonfirmasi di periode yang belum dibuka sebelum diklaim unggul. Detail: `reports/panel_stage7_summary.md`.

### 14.9 Tahap 8 — Interval Prediksi Conformal (Validation-Only)

Split conformal prediction untuk `calibrated_hard` dan `weighted_hard`, dikalibrasi **hanya** dari residual out-of-fold CV kronologis di train (42.744 baris; skor ternormalisasi `|y − pred| / price_t`, koreksi finite-sample), dievaluasi coverage-nya satu kali di validation observed. Test tidak disentuh.

| Model | Varian | Level | Coverage Empiris | Median Lebar Interval |
|---|---|---:|---:|---:|
| `calibrated_hard` | global | 80% / 90% | 80,55% / 89,09% | 1,31% / 3,42% harga |
| **`calibrated_hard`** | **per komoditas** | **80% / 90%** | **81,74% / 90,15%** | **1,01% / 2,24% harga** |
| `calibrated_hard` | gate-conditional | 80% / 90% | 81,11% / 88,64% | 0,00% / 1,04% harga |
| `weighted_hard` | global | 80% / 90% | 80,36% / 89,06% | 1,33% / 3,43% harga |
| **`weighted_hard`** | **per komoditas** | **80% / 90%** | **81,99% / 90,25%** | **1,02% / 2,24% harga** |
| `weighted_hard` | gate-conditional | 80% / 90% | 79,07% / 88,14% | 0,28% / 1,47% harga |

Varian **per komoditas** terbaik: coverage paling dekat nominal pada level 90% sekaligus interval jauh lebih sempit daripada global, karena lebar menyesuaikan volatilitas (kuantil 90% cabai rawit ±4,79% harga, daging sapi ±0,04%). Caveat jujur: interval 80% komoditas sangat stabil menyusut menjadi titik (>80% residual kalibrasi persis nol akibat persistensi), coverage hari gate aktif di bawah nominal (~85% pada level 90%) dan cabai under-coverage sementara komoditas stabil over-coverage — residual validation lebih berat di hari/komoditas volatil daripada kalibrasi train (drift); jaminan conformal bersifat marginal, bukan bersyarat. Detail: `reports/panel_stage8_summary.md`.

### 14.10 Tahap 9 — Sistem Prediksi H+1 yang Bisa Dipakai

- **Model utama `calibrated_hard`** (satu-satunya lulus kriteria Tahap 7) dan **sekunder `weighted_hard`**, dilatih final pada train+validation observed (**70.224 baris**, `target_date ≤ 2025-07-02`). Periode test sengaja **tidak** dipakai training agar klaim test satu kali Tahap 4 tidak terkontaminasi; bukti performa model dua tahap tetap validation-only Tahap 6–8.
- **Inferensi** (`src/panel_predict.py`): validasi input ketat (tepat 60 deret, kalender harian kontinu, tanggal basis konsisten antar-deret, riwayat ≥ 40 hari, tanpa NaN, harga > 0), fitur persis pipeline Tahap 2, output per deret: harga hari ini, probabilitas berubah mentah & terkalibrasi, status gate, prediksi harga besok, perubahan prediksi (%), interval conformal per komoditas 80%/90%, dan flag peringatan dini (gate aktif + kenaikan prediksi > ambang, default 2%).
- **CLI** `scripts/predict_next_day.py` (direktori CSV mentah per komoditas atau panel long; `--demo`, `--model`, `--retrain`; latih otomatis bila artefak belum ada) dan **dashboard** `streamlit_panel/app_live.py` (filter komoditas/provinsi, slider ambang peringatan, kartu peringatan dini, tabel 60 deret, grafik probabilitas, panel monitoring). Results Explorer lama `streamlit_panel/app.py` tidak diubah dan tetap jalan.
- **Demo** (`reports/stage9_demo_predictions.csv`): basis data historis terakhir **2026-02-12 → target 2026-02-13**, berlabel demo, **bukan** umpan live dan bukan evaluasi performa. Gate aktif **19/60** (cabai merah 4, cabai rawit 4, bawang merah 3, daging ayam 3, telur ayam 3, bawang putih 2; beras/gula pasir/minyak goreng/daging sapi 0), kenaikan prediksi terbesar +0,94% sehingga peringatan dini 0 pada ambang 2%.
- **Simulasi monitoring drift** (`reports/stage9_monitoring.csv`): sistem dilatih hanya sebelum jendela 90 hari terakhir validation (target 2025-04-04 s.d. 2025-07-02, 86 hari observed/deret). `calibrated_hard`: drift flag (kalah naif) **5/60**, menang 28/60, mean +1,63%. `weighted_hard`: drift flag **10/60**, menang 18/60, mean +1,30%. Ini simulasi walk-forward historis, bukan monitoring live.
- Artefak model tersimpan lokal gitignored di `data/processed/models_stage9/` (`system.pkl` + `metadata.json`), tidak di-commit. Detail: `reports/panel_stage9_summary.md`.

### 14.10b Tahap 10 — Pipa Data Live PIHPS

- **Sumber live**: API agregator tidak resmi milik pengembang proyek di `https://harga-pangan.fly.dev` (tanpa autentikasi, rate limit 120 request/menit/IP), membungkus data harga eceran pasar tradisional **PIHPS Bank Indonesia**; bukan produk resmi Bank Indonesia/Bapanas dan atribusi sumber dipertahankan di output/dashboard. Endpoint yang dipakai: `GET /harga/historis?komoditas=<id>&provinsi=<nama>&hari=90`.
- **Fetcher** (`src/panel_live.py`): menarik historis 90 hari untuk 60 deret dengan jeda antar-request, retry terbatas + backoff (termasuk `Retry-After` pada 429), timeout, dan cache respons mentah lokal gitignored di `data/processed/live_cache/` (tidak di-commit). Hari tanpa survei (akhir pekan/libur) diisi forward-fill dari masa lalu saja dan ditandai `is_observed=False`, meniru Tahap 1; panel divalidasi ketat oleh validator Tahap 9.
- **Pemetaan varian komoditas adalah asumsi terdokumentasi.** Panel Kaggle memakai 10 komoditas generik, PIHPS menerbitkan 21 varian. `cabai_rawit` = Cabai Rawit Merah (`com_16`) terkonfirmasi dari README UAS awal; sembilan lainnya usulan varian standar yang disetujui pengembang: beras = Beras Kualitas Medium I (`com_3`), gula pasir = Gula Pasir Lokal (`com_21`), minyak goreng = Minyak Goreng Curah (`com_17`), daging sapi = Kualitas 1 (`com_8`), daging ayam = Daging Ayam Ras Segar (`com_7`), telur ayam = Telur Ayam Ras Segar (`com_10`), bawang merah/putih = Ukuran Sedang (`com_11`/`com_12`), cabai merah = Cabai Merah Besar (`com_13`, diganti dari Keriting `com_14` atas keputusan pengembang 2026-12-28 karena level harganya lebih dekat ke data latih Kaggle; tetap asumsi belum terkonfirmasi). Ketidakcocokan varian dapat menggeser level harga relatif terhadap data latih.
- **CLI live** `scripts/predict_live.py`: fetch → sistem Tahap 9 → prediksi H+1 60 deret ke `reports/stage10_live_predictions.csv` (kolom tanggal basis/target, sumber, disclaimer). Dashboard `app_live.py` membaca artefak live bila ada (label **LIVE** + atribusi), fallback demo Tahap 9 berlabel **DEMO**.
- **Run live pertama (2026-12-28)**: basis **2026-12-28 → target 2026-12-29**, gate aktif **27/60**, peringatan dini **0** pada ambang 2% (kenaikan prediksi terbesar cabai rawit Jawa Timur +1,18%). Ini prediksi sungguhan dari data hari itu, **bukan** evaluasi akurasi; evaluasi shadow pada periode baru belum berjalan.
- **Validasi level harga** (`reports/stage10_level_validation.csv`): selisih median harga live vs nilai terakhir dataset Kaggle (Feb 2026) per komoditas berkisar -10,93% (bawang merah) s.d. +13,79% (daging sapi), kecuali **cabai merah +92,38%** (com_13; sebelumnya +98,64% dengan com_14) yang patut dicurigai sebagai beda definisi varian dan/atau lonjakan harga akhir tahun. Perbandingan ini beda periode ±10 bulan sehingga bukan bukti pemetaan benar/salah; detail di `reports/panel_stage10_summary.md`.

### 14.10c Shadow Evaluation Harian

- **Mekanisme** (`scripts/shadow_eval.py` + `src/panel_shadow.py`, aman dijalankan harian oleh cron agent): fetch data live terbaru → prediksi H+1 `calibrated_hard` dicatat **append-only** ke `reports/shadow_predictions.csv` → prediksi lama yang aktual tanggal targetnya kini teramati dievaluasi append-only ke `reports/shadow_evaluations.csv` (error model vs naif, improvement, hit/miss interval 80/90, gate) → ringkasan berjalan di `reports/shadow_summary.md` (hari terevaluasi, mean/median improvement, deret menang, coverage, per komoditas).
- **Idempoten**: kunci unik `(basis_date, target_date, commodity, province)`; run ulang pada hari yang sama tidak menduplikasi dan tidak menghapus data lama. Fetch gagal total menghasilkan exit code non-nol tanpa menyentuh ledger. Ledger di-seed dari prediksi live Tahap 10 (basis 2026-12-28 → target 2026-12-29).
- **Kejujuran evaluasi**: prediksi dicatat sebelum aktual diketahui, aktual hanya dari hari survei teramati (forward-fill tidak pernah menjadi aktual), model dilatih hanya s.d. 2025-07-02, dan caveat pemetaan varian (terutama cabai merah) berlaku. Sampel awal kecil; angka shadow deskriptif sampai terkumpul beberapa minggu.

### 14.11 Cara Menjalankan Tahap 6–10

```bash
python -m unittest discover -s tests -v        # seluruh unit test panel
python scripts/run_panel_stage6.py             # eksperimen dua tahap
python scripts/run_panel_stage7.py             # penyempurnaan gating
python scripts/run_panel_stage8.py             # interval conformal
python scripts/run_panel_stage9.py             # latih sistem final + demo + monitoring
python scripts/predict_live.py                 # Tahap 10: fetch API PIHPS -> prediksi H+1 live
python scripts/shadow_eval.py                  # shadow evaluation harian (idempoten, cron-safe)
python scripts/predict_next_day.py --demo      # CLI prediksi H+1 dari data lokal
python scripts/predict_next_day.py --input-dir <dir_csv_mentah> --output prediksi.csv
python scripts/predict_next_day.py --input-csv <panel_long.csv> --model weighted_hard
streamlit run streamlit_panel/app_live.py      # dashboard prediksi H+1
streamlit run streamlit_panel/app.py           # Results Explorer (artefak laporan)
```

Data mentah panel tidak di-commit; script mengharapkan CSV per komoditas pasar tradisional di jalur data lokal proyek (lihat ringkasan tiap tahap di `reports/panel_stage*_summary.md`).

### 14.12 Struktur Tambahan Panel 10×6

```
src/
├── panel_data.py          # Tahap 1: panel 60 deret + baseline naif
├── panel_features.py      # Tahap 2: feature engineering anti-leakage
├── panel_models.py        # Tahap 3-4: strategi local/global/per-commodity/hybrid
├── panel_two_stage.py     # Tahap 6: klasifikator perubahan + gating
├── panel_stage7.py        # Tahap 7: soft/weighted/calibrated variants
├── panel_conformal.py     # Tahap 8: split conformal per komoditas
├── panel_predict.py       # Tahap 9: training final, inferensi, monitoring
└── panel_live.py          # Tahap 10: fetcher API PIHPS agregator
scripts/
├── build_panel_stage1.py / build_panel_stage2.py
├── run_panel_stage3.py / run_panel_stage4.py
├── run_panel_stage6.py / run_panel_stage7.py
├── run_panel_stage8.py / run_panel_stage9.py
├── predict_next_day.py    # CLI prediksi H+1 data lokal
└── predict_live.py        # CLI prediksi H+1 live (Tahap 10)
streamlit_panel/
├── app.py                 # Results Explorer (Tahap 5)
├── app_live.py            # Dashboard prediksi H+1 live/demo (Tahap 9-10)
└── requirements.txt
reports/
├── panel_stage1_summary.md ... panel_stage4_summary.md
├── panel_stage6_summary.md ... panel_stage10_summary.md
└── stage7_*.csv / stage8_*.csv / stage9_*.csv / two_stage_*.csv
tests/                     # unit test per tahap panel
```

### 14.13 Keterbatasan Pengembangan Panel

- **Bukti model dua tahap masih validation-only.** Test Tahap 4 sudah dibuka satu kali untuk strategi pra-terdaftar saat itu; model dua tahap, kalibrasi, dan interval conformal belum diuji pada periode yang belum dilihat. Klaim keunggulan atas `selective_hybrid` secara keseluruhan menunggu evaluasi periode baru.
- **Data sumber terimputasi.** File berasal dari folder `Cleaned_After_Imputation` pada dataset Kaggle `muhyusuf1112/indonesia-commodity-price-based-piphs-source` (Muh. Yusuf, berbasis data PIHPS Bank Indonesia; https://www.kaggle.com/datasets/muhyusuf1112/indonesia-commodity-price-based-piphs-source) dan mengandung 1.126 nilai pecahan (92–127 per komoditas di 6 provinsi Jawa) dengan metode imputasi pengunggah dataset yang tidak terdokumentasi; data tidak dapat diklaim murni mentah.
- **Asumsi spasial.** Fitur antar-provinsi mengasumsikan harga 5 provinsi Jawa lain pada hari $t$ sudah tersedia saat memprediksi $t+1$; ketersediaan data hari yang sama pada pemakaian nyata perlu diverifikasi.
- **Median improvement kecil.** Keunggulan model dua tahap ada pada mean, jumlah deret menang, MAPE, dan MASE; median baru +0,04% (`calibrated_hard`) karena deret stabil memang praktis tidak dapat dikalahkan dari naif.
- **Drift dan coverage bersyarat.** Coverage interval hari gate aktif dan komoditas volatil di bawah nominal; threshold gate dan kuantil conformal dapat bergeser antar-periode sehingga monitoring/retraining berkala diperlukan.
- **Live, tetapi belum terbukti di periode baru.** Pipa Tahap 10 sudah menarik data PIHPS harian lewat agregator tidak resmi (struktur endpoint sumber bisa berubah sewaktu-waktu, pemetaan varian komoditas sebagian asumsi, cabai merah menunjukkan selisih level besar). Prediksi live belum dievaluasi shadow-mode, monitoring drift masih simulasi historis, dan model belum dilatih ulang dengan data setelah 2025-07-02. Output adalah prototipe riset, bukan rekomendasi jual/beli untuk publik.
- **Dashboard belum teruji visual.** `streamlit_panel/app_live.py` terverifikasi sintaks dan logika; render visual belum diuji di lingkungan eksperimen karena Streamlit tidak terpasang di venv tersebut.
- **Reproduksibilitas XGBoost.** Angka dapat bergeser kecil antar-mesin meski `n_jobs=1` dan seed tetap; angka resmi adalah artefak ter-commit di `reports/`.
- **Cakupan.** Hanya pasar tradisional, 6 provinsi Jawa, horizon H+1; fitur cuaca belum diablasi pada panel.

---

## 15. Referensi Pengembangan Panel 10×6

Jurnal dan prosiding yang benar-benar menopang desain, protokol, dan interpretasi pengembangan panel (Bagian 14). Format APA 7 ringkas; DOI dicantumkan bila tersedia.

### 15.1 Metodologi forecasting dan evaluasi

- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785 — metode asli XGBoost untuk regresor dan klasifikator.
- Hewamalage, H., Ackermann, K., & Bergmeir, C. (2023). Forecast evaluation for data scientists: Common pitfalls and best practices. *Data Mining and Knowledge Discovery, 37*, 788–832. https://doi.org/10.1007/s10618-022-00894-5 — sandaran split kronologis, benchmark naif, dan pilihan metrik.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001 — definisi MASE untuk membandingkan 60 deret berskala berbeda.
- Kadir, D. H., Khalil, D. M., & Khudhur, A. M. (2026). Forecasting multivariate time series: A comparison of machine learning, statistical and deep learning models. *Forecasting, 8*(4), 73. https://doi.org/10.3390/forecast8040073 — XGBoost terbaik numerik tetapi tidak signifikan mengalahkan naif; sandaran klaim persistensi yang jujur.
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804 — taksonomi leakage; justifikasi protokol forward-fill saja dan test dikunci.
- Makridakis, S., Petropoulos, F., & Spiliotis, E. (2022). The M5 competition: Conclusions. *International Journal of Forecasting, 38*(4), 1576–1582. https://doi.org/10.1016/j.ijforecast.2022.04.006 — metode global ML/gradient boosting pada data harian, dengan catatan overfitting.
- Montero-Manso, P., & Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. *International Journal of Forecasting, 37*(4), 1632–1653. https://doi.org/10.1016/j.ijforecast.2021.03.004 — teori local vs global di balik perbandingan 60 model lokal, 1 model global, 10 model per komoditas.
- Petropoulos, F., et al. (2022). Forecasting: Theory and practice. *International Journal of Forecasting, 38*(3), 705–871. https://doi.org/10.1016/j.ijforecast.2021.11.001 — kerangka umum preprocessing, evaluasi, dan benchmarking.

### 15.2 Model dua tahap, intermittent, interval, dan drift

- Hovakimyan, G., & Bravo, J. M. (2024). Evolving strategies in machine learning: A systematic review of concept drift detection. *Information, 15*(12), 786. https://doi.org/10.3390/info15120786 — concept drift/non-stasioneritas; sandaran simulasi monitoring dan kebutuhan retraining.
- Kapucugil Ikiz, A., & Halil Utma, G. (2023). Combined forecasts of intermittent demand for stock-keeping units (SKUs). *World Journal of Applied Economics, 9*(1), 1–31. https://doi.org/10.22440/wjae.9.1.1 — tinjauan Croston/SBA/TSB dan klasifikasi pola intermiten; pembingkaian harga harian sebagai deret intermiten.
- Muşat, F., & Căbuz, S. (2026). Switch-Hurdle: A MoE encoder with AR hurdle decoder for intermittent demand forecasting. *arXiv:2602.22685*. **Preprint, belum peer-reviewed.** — hurdle head yang memisahkan klasifikasi probabilitas kejadian dari regresi kondisional; analog modern terdekat arsitektur dua tahap proyek ini.
- Rožanec, J. M., & Mladenić, D. (2021). Reframing demand forecasting: A two-fold approach for lumpy and intermittent demand. *arXiv:2103.13812*. **Preprint, belum peer-reviewed.** — dua model terpisah untuk kejadian dan ukuran; mendukung pilihan klasifikator global.
- Safitri, W. O. R., Afendi, F. M., & Susetyo, B. (2025). Prediction intervals in machine learning: Residual bootstrap and quantile regression for cash flow analysis. *BAREKENG, 19*(3), 1625–1636. https://doi.org/10.30598/barekengvol19iss3pp1625-1636 — rujukan interval prediksi gradient boosting; proyek ini memakai split conformal untuk jaminan coverage marginal finite-sample.
- Şenel, U. T., Arıcı, N., Narin, M., & Polat, H. (2026). From feature selection to forecasting: A two-stage hybrid framework for food price prediction using economic indicators in Türkiye. *Sustainability, 18*(1), 503. https://doi.org/10.3390/su18010503 — "dua tahap" di sini berarti seleksi fitur lalu forecasting, **berbeda** dari dua tahap deteksi perubahan proyek ini; mendukung protokol split kronologis dan fitur selisih.
- Teunter, R. H., Syntetos, A. A., & Babai, M. Z. (2011). Intermittent demand: Linking forecasting to inventory obsolescence. *European Journal of Operational Research, 214*(3), 606–615. https://doi.org/10.1016/j.ejor.2011.05.018 — metode TSB, landasan klasik dekomposisi probabilitas kejadian × ukuran kejadian yang diadaptasi model dua tahap.

### 15.3 Harga pangan, Indonesia, dan SDG 2.c

- Davenport, F. M., et al. (2021). Sending out an SOS: Using start of rainy season indicators for market price forecasting to support famine early warning. *Environmental Research Letters, 16*(8), 084050. https://doi.org/10.1088/1748-9326/ac15cc — framing peringatan dini dan heterogenitas regional untuk SDG 2.c.
- Ericko, T., Lauro, M. D., Winatar, A., & Handhayani, T. (2024). An analysis and forecasting the foodstuffs prices in Surabaya traditional market using LSTM. *Jurnal CoreIT, 10*(2), 34–42. https://doi.org/10.24014/coreit.v10i2.27855 — pasar tradisional Surabaya; memakai interpolasi nilai hilang (kontras protokol anti-leakage proyek ini).
- Matondang, M. R., Krisnamurthi, B., & Herawati. (2024). Price fluctuations and volatility of national strategic food commodities in Indonesia. *Agrisocionomics, 8*(1), 134–146. https://doi.org/10.14710/agrisocionomics.v8i1.17753 — volatilitas cabai/bawang naik kuartal II (Ramadan); mendukung fitur dekat hari raya.
- Mutiara, T., Al Arif, M. N. R., & Anwar, M. (2025). The rising food prices in Ramadan and its impact on inflation. *Signifikan: Jurnal Ilmu Ekonomi, 14*(2), 407–422. https://doi.org/10.15408/sjie.v14i2.46417 — 10 komoditas strategis PIHPS naik sebelum/selama/sesudah Ramadan.
- Pardede, J., Setyaningrum, A. P., Premitasari, M., & Al-Fadhlih, M. I. (2025). Impact of feature engineering on XGBoost model for forecasting cayenne pepper prices. *Scientific Journal of Informatics, 12*(4), 651–664. https://doi.org/10.15294/sji.v12i4.32157 — XGBoost cabai rawit harian PIHPS; sandaran desain fitur.
- Permana, J., Sujana, R. N., Komala, K. P., & Dwiyanto, B. (2026). Prediksi harga cabai rawit menggunakan LGBM, Random Forest, dan XGBoost. *Jurnal Ilmu Komputer dan Sistem Informasi, 14*(1). https://doi.org/10.24912/7nbfrp18 — paling sebanding: cabai rawit harian PIHPS, H+1, TimeSeriesSplit; memakai backward fill (kontras protokol proyek ini).
- Persada, R., Subagyo, & Wibowo, B. S. (2026). Regional heterogeneity in rice prices in Indonesia: A province-level panel study of surplus and deficit areas. *Frontiers in Sustainable Food Systems, 10*, 1844670. https://doi.org/10.3389/fsufs.2026.1844670 — panel provinsi; heterogenitas surplus/defisit untuk implikasi kebijakan.
- Theofilou, A., Nastis, S. A., Michailidis, A., Bournaris, T., & Mattas, K. (2025). Predicting prices of staple crops using machine learning: A systematic review of studies on wheat, corn, and rice. *Sustainability, 17*(12), 5456. https://doi.org/10.3390/su17125456 — review sistematis ML harga pangan pokok.
- Theresia, Ikhsan, Kacaribu, & Sumarto. (2025). Spillover effect of food producer price volatility in Indonesia. *Economies, 13*(9), 256. https://doi.org/10.3390/economies13090256 — Jawa sebagai pemancar volatilitas; justifikasi fokus Jawa dan fitur spasial antar-provinsi.
- Zhao, T., Chen, G., Suraphee, S., Phoophiwfa, T., & Busababodhin, P. (2025). A hybrid TCN-XGBoost model for agricultural product market price forecasting. *PLOS One, 20*(5), e0322496. https://doi.org/10.1371/journal.pone.0322496 — peran nonlinier XGBoost pada harga produk pertanian.
