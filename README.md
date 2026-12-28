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

> **Status Branch:** Pengembangan ini berada pada branch `feature/panel-10x6` (**belum di-merge ke `main`** dan **belum di-deploy**). Seluruh bagian proyek UAS sebelumnya (Bagian 1–13 dan `streamlitcabai/`) dipertahankan tanpa perubahan.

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
- **Caveat Data & Metodologi:** (1) File sumber berasal dari `Cleaned_After_Imputation` dan mengandung 1.126 nilai pecahan dengan metode imputasi penyedia yang tidak terdokumentasi; (2) fitur spasial mengasumsikan harga 5 provinsi lain pada hari $t$ tersedia saat prediksi $t+1$ dibuat; (3) model final di-refit pada `train+validation observed` setelah konfigurasi dibekukan; (4) `n_jobs=1` wajib dipakai pada XGBoost untuk determinisme antar-mesin.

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

### 14.7 Tahap 6–9: Model Dua Tahap, Interval Conformal, dan Sistem Prediksi H+1

Pengembangan lanjutan setelah Tahap 5, seluruhnya **validation-only** (test Tahap 4 tidak dibuka lagi dan tidak dipakai training/seleksi):

- **Tahap 6 — Model dua tahap (hurdle-style gating):** klasifikator XGBoost global memprediksi probabilitas harga berubah besok; regresor `global_xgb` hanya dipakai bila probabilitas melewati threshold terpilih dari CV kronologis di train (0,75), selain itu prediksi naif. Validation observed: `two_stage_global` mean improvement **+1,85%**, menang **29/60** deret, median MAPE 0,3653%, median MASE 0,8884 (pembanding `selective_hybrid` +1,31%, 16/60; median improvement keduanya 0,00%).
- **Tahap 7 — Penyempurnaan gating:** delapan varian (soft gating, regresor hari-berubah, regresor berbobot, kalibrasi isotonic) dibandingkan dengan seleksi hanya dari OOF train. Hanya `calibrated_hard` (isotonic + threshold terkalibrasi 0,65) memenuhi kriteria pra-terdaftar: mean **+1,86%**, menang **31/60**. `weighted_hard` (bobot hari berubah w=2, threshold 0,85) mean tertinggi **+2,09%** tetapi menang 24/60.
- **Tahap 8 — Interval conformal:** split conformal per komoditas (kalibrasi residual OOF train) untuk kedua model di atas. Coverage validation `calibrated_hard`: **81,74%** (nominal 80%) dan **90,15%** (nominal 90%), median lebar interval 1,01%/2,24% harga.
- **Tahap 9 — Sistem prediksi H+1 yang bisa dipakai:** `calibrated_hard` (utama) dan `weighted_hard` (sekunder) dilatih final pada train+validation observed (70.224 baris, `target_date ≤ 2025-07-02`; periode test sengaja tidak dipakai training agar klaim test Tahap 4 tidak terkontaminasi). Modul `src/panel_predict.py` memvalidasi input ketat (60 deret, kalender kontinu, tanggal basis konsisten, tanpa NaN), membangun fitur Tahap 2 persis, dan menghasilkan prediksi 60 deret + probabilitas berubah terkalibrasi + status gate + interval 80%/90% + peringatan dini. Demo dari data historis terakhir (basis 2026-02-12 → target 2026-02-13, berlabel demo, bukan live): gate aktif 19/60, peringatan dini 0 pada ambang kenaikan 2%. Simulasi monitoring walk-forward 90 hari terakhir validation: drift flag 5/60 deret (`calibrated_hard`) dan 10/60 (`weighted_hard`).

Cara menjalankan Tahap 6–9:

```bash
python scripts/run_panel_stage6.py
python scripts/run_panel_stage7.py
python scripts/run_panel_stage8.py
python scripts/run_panel_stage9.py            # latih sistem final + demo + monitoring
python scripts/predict_next_day.py --demo     # CLI prediksi H+1 dari data lokal
python scripts/predict_next_day.py --input-dir <dir_csv_mentah> --output prediksi.csv
streamlit run streamlit_panel/app_live.py     # dashboard prediksi H+1
streamlit run streamlit_panel/app.py          # Results Explorer lama (tetap jalan)
```

Artefak model Tahap 9 tersimpan lokal gitignored di `data/processed/models_stage9/` (tidak di-commit). Ringkasan tiap tahap: `reports/panel_stage6_summary.md` s.d. `reports/panel_stage9_summary.md`.
