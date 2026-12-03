# Prediksi Harga Harian Komoditas Pangan Strategis dengan Machine Learning

Proyek ML berbasis **SDG 2 (Tanpa Kelaparan)**, **Target 2.c**: memperkirakan harga eceran harian komoditas pangan strategis (cabai rawit merah, cadangan beras medium) dari data historis, dengan tiga model: baseline, advanced, dan deep learning.

> **Status:** Minggu 2 [L] Data Understanding & Data Preparation (Selesai).
> Dataset telah dicek, dibersihkan (anti-leakage), dan dibagi secara kronologis (Train/Val/Test).

## Informasi Proyek

| Komponen | Isian |
|---|---|
| Nama / NIM | Muhammad Raufa Hafid Widodo/244311052 & Raihan Firdaus Alfaritsi/244311055 |
| Program Studi | D4 - TRPL |
| Mata Kuliah |  Data Science  |
| Dosen Pengampu | Gus Nanang Syaifuddiin  |
| Tahun Akademik | 2026/2027 |
| SDG | SDG 2: Tanpa Kelaparan |
| Target SDG | Target 2.c (indikator 2.c.1: indikator anomali harga pangan) |
| Link Proposal | [ [...](https://docs.google.com/document/d/1CpmrUSJtKF-bzT2bKn79GwzQz6rLENhJYhV4S2uIjug/edit?tab=t.3chb62tavuk4#heading=h.h8q3abq7kmms) ] |
| Link Video Pembahasan | [ ... ] |

## 1. Ringkasan

Harga pangan seperti cabai dan beras sering berubah tajam akibat musim, cuaca, dan distribusi. Proyek ini membangun model forecasting time series untuk memperkirakan **harga hari berikutnya**, lalu membandingkan tiga pendekatan model dengan protokol evaluasi yang ketat (split kronologis, tanpa data leakage, test set dipakai sekali).

Hasil model diposisikan sebagai **perkiraan**, bukan kepastian, sehingga dapat membantu informasi pasar jangka pendek bagi konsumen, pedagang, dan pemerintah daerah.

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

## 4. Dataset

| Sumber | Tautan | Catatan |
|---|---|---|
| PIHPS Nasional (Bank Indonesia) | https://www.bi.go.id/hargapangan | Sumber resmi harga pangan strategis. Pencacahan pada hari kerja, jadi akhir pekan kosong |
| Open-Meteo Weather API | https://open-meteo.com | Data temperatur harian rata-rata (°C) untuk 6 provinsi di Pulau Jawa periode 2022–2026 |
| WFP Indonesia Food Prices (HDX) | https://data.humdata.org/dataset/wfp-food-prices-for-indonesia | CSV, periode 2007 sampai Mei 2024, sumber BPS dan PIHPS. Cek granularitas harian atau bulanan |
| Kaggle | [https://data.humdata.org/dataset/wfp-food-prices-for-indonesia](https://www.kaggle.com/datasets/muhyusuf1112/indonesia-commodity-price-based-piphs-source) | CSV, harga ritel harian dari 10 komoditas pangan strategis di 34 provinsi di Indonesia , yang diambil dari Pusat Informasi Harga Pangan Strategis (PIHPS) Bank Indonesia - Pusat Informasi Harga Pangan Strategis Nasional resmi. Mencakup periode 1 Januari 2022 hingga 12 Februari 2026 (~1.460 hari), dataset ini menyediakan lebih dari 500.000 titik data untuk ketahanan pangan, analisis inflasi, dan penelitian ekonomi. |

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

## 5. Rencana Tiga Model

| Model | Pilihan | Alasan awal |
|---|---|---|
| 1. Baseline | Linear Regression pada lag harga (1, 2, 7 hari). Pembanding: prediksi naif | Sederhana dan mudah dijelaskan |
| 2. Advanced | XGBoost pada lag, statistik bergulir, hari dalam minggu, dan bulan | Menangkap hubungan non-linear dan musiman dari fitur tabular |
| 3. Deep learning | LSTM pada jendela 14 sampai 30 hari, minimal 10 epoch | Mempelajari ketergantungan sekuensial tanpa fitur lag manual |

## 6. Alur Lifecycle (L-M-O-P)

- **[L] Learning Problem:** rumusan masalah, dataset, EDA, data preparation.
- **[M] Model:** desain baseline, XGBoost, dan LSTM beserta hypothesis space dan inductive bias.
- **[O] Optimization:** tuning, early stopping, validasi walk-forward, diagnosis training.
- **[P] Performance:** evaluasi di test set, perbandingan model, analisis kesalahan, iterasi.

## 7. Penjelasan Notebook (01 – 03)

### 7.1 `01_learning_problem_eda.ipynb` — Learning Problem, Audit Data & Splitting (`[L]`)
- **PIC:** Raihan Firdaus Alfaritsi (NIM: 244311055) · **Partner:** Muhammad Raufa Hafid Widodo (NIM: 244311052)
- **Fokus & Cakupan:** Merumuskan *learning problem* regresi deret waktu 1 langkah ke depan ($t+1$) untuk harga eceran harian cabai rawit merah agregat 6 provinsi di Pulau Jawa (Banten, DKI Jakarta, Jawa Barat, Jawa Tengah, DI Yogyakarta, Jawa Timur) dengan metrik utama **MAE**, pelengkap **RMSE** & **MAPE**, serta pembanding prediksi naif ($\hat{y}_{t+1} = y_t$).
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
  - Membentuk 14 fitur yang seluruhnya hanya memakai informasi hingga hari $t$: `harga_t`, `lag_1`, `lag_2`, `lag_7`, `roll_mean_7`, `roll_std_7`, `roll_mean_14`, `roll_std_14`, `selisih_1`, `dow`, `month`, `month_sin`, `month_cos`, dan indikator biner `dekat_hari_raya` (jarak ≤ 7 hari dari Idul Fitri, Tahun Baru, dan Natal).
  - Membuang 14 baris *warm-up* akibat lag/rolling dan mengelompokkan `split` berdasarkan `target_date` ($t+1$), menghasilkan 1.039 sampel tabular latih dan 226 sampel tabular validasi.
- **Transformasi & Verifikasi:**
  - Menyimpan data tanpa *scaling* (`features_train.csv`, `features_val.csv`) untuk model berbasis pohon, serta data hasil `MinMaxScaler` yang di-*fit* hanya pada data latih (`x_scaler.joblib`, `y_scaler.joblib`, `features_scaled_train.csv`, `features_scaled_val.csv`) untuk model linear dan LSTM.
  - Membentuk tensor 3D *sliding window* LSTM (`WINDOW = 14`, fitur `harga_t`) dengan dimensi `X_train` `(1026, 14, 1)` dan `X_val` `(226, 14, 1)` pada `lstm_windows_W14.npz`.
  - Seluruh 5 uji *anti-leakage* lulus dan jumlah sampel tiap split dicatat di `reports/sample_counts_hafid.csv`.

### 7.3 `03_model_design_baseline_ml.ipynb` — Model 1 Baseline (`[M]`)
- **Cakupan:** Desain dan evaluasi awal **Model 1 (Baseline)** (Bab 6.1.1 – 6.1.5) tanpa menyentuh test set.
- **Data & Model:** Menggunakan fitur ber-scaling (`features_scaled_train.csv` & `features_scaled_val.csv`) dengan target `y` dan `harga_t` dalam satuan asli (Rp/kg). Membandingkan **Linear Regression** dan **Ridge Regression** (regularisasi L2 dengan `ALPHA_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]`) terhadap pembanding **Naif** (`harga_t`).
- **Formulasi Target (`level` vs `selisih`):** Karena autokorelasi harga sangat tinggi (lag 1 ≈ `0,995`), selain memprediksi harga langsung (`level`), diuji pula prediksi perubahan harian (`selisih = y - harga_t`, lalu direkonstruksi menjadi `harga_t + prediksi`) agar model tidak sekadar meniru harga hari ini.
- **Seleksi & Evaluasi:** Pemilihan `alpha` dan konfigurasi terbaik dilakukan melalui `TimeSeriesSplit(n_splits=5)` pada **data latih saja** (berdasarkan rata-rata `cv_MAE`), lalu model terpilih dilatih ulang pada seluruh data latih dan dievaluasi sekali di *validation set* (MAE, RMSE, MAPE).
- **Diagnostik & Artefak:** Menganalisis penyusutan koefisien akibat multikolinearitas fitur lag/rolling, memvisualisasikan kurva `alpha` vs `cv_MAE` (`baseline_alpha_cv.png`) serta prediksi vs aktual (`baseline_val_prediksi.png`), mengaudit 10 galat terbesar, dan menyimpan hasil ke `models/model1_baseline.joblib`, `reports/pred_val_model1.csv`, `reports/val_scores_baseline.csv`, serta `reports/model1_config.json`.

### 7.4 `03_model_design_advanced_ml.ipynb` — Model 2 Advanced: XGBoost (`[M]`)
- **Cakupan:** Desain, pelatihan awal, dan perbandingan awal **Model 2 (Advanced)** (Bab 6.2.1 – 6.2.3) terhadap Model 1 Baseline pada *validation set* (test set tetap tidak dimuat).
- **Data & Arsitektur:** Menggunakan tabel fitur **tanpa scaling** (`features_train.csv` & `features_val.csv`) karena pohon keputusan invarian terhadap transformasi monotonik dan menjaga interpretabilitas *threshold* dalam satuan Rp/kg. Model yang digunakan adalah **XGBoost Regressor** (*Gradient Boosted Decision Trees*) dengan parameter awal `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, dan `reg_lambda=1.0`.
- **Hypothesis Space & Formulasi Target:** Menguji `XGBoost (level)` dan `XGBoost (selisih)` dengan `TimeSeriesSplit(n_splits=5)` pada data latih. Pengujian target `selisih` krusial karena prediksi pohon bersifat *piecewise-constant* dan tidak dapat mengekstrapolasi di luar rentang harga pada data latih.
- **Analisis & Perbandingan Awal:** Mengevaluasi indikasi *overfitting* melalui rasio `Val MAE / Train MAE` (sebagai dasar *hyperparameter tuning* pada tahap `[O]` Minggu 4), memetakan *gain-based feature importance* (`advanced_feature_importance.png`), mengaudit 10 galat terbesar (`advanced_val_prediksi.png`), membandingkan performa terhadap Naif dan Model 1 Baseline (`perbandingan_model1_vs_model2.png`), serta menyimpan keluaran ke `models/model2_advanced.joblib`, `reports/pred_val_model2.csv`, `reports/val_scores_advanced.csv`, dan `reports/model2_config.json`.

## 8. Struktur Repository

```
.
├── data/
│   ├── raw/                 # dataset asli (tidak di-commit)
│   └── processed/           # data hasil preprocessing
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb        # [L]
│   ├── 02_data_preparation.ipynb            # [L]
│   ├── 03_model_design_baseline_ml.ipynb    # [M] Model 1 Baseline
│   ├── 03_model_design_advanced_ml.ipynb    # [M] Model 2 Advanced (XGBoost)
│   ├── 04_deep_learning_optimization.ipynb  # [M+O]
│   └── 05_evaluation_comparison.ipynb       # [P]
├── src/                     # script modular
├── models/                  # model tersimpan
├── reports/
│   └── figures/
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Cara Menjalankan

1. Clone repository dan masuk ke foldernya.
2. Buat environment dan pasang dependensi:

   ```bash
   python -m venv .venv
   source .venv/bin/activate    # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Unduh dataset ke `data/raw/` (lihat bagian 4).
4. Jalankan notebook berurutan dari `01` sampai `05`. Notebook juga dapat dijalankan di Google Colab atau Kaggle.

Library utama yang direncanakan: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `xgboost`, dan `tensorflow` atau `torch`. Versi persisnya dicatat di `requirements.txt` setelah environment final.

**Reproducibility:**
- Random seed 42 di semua library.
- Notebook dapat dijalankan ulang dari awal sampai akhir.
- Test set tidak dipakai saat training atau tuning.
- Versi library tercatat.

## 10. Pertimbangan Etika

- **Salah prediksi** dapat memicu keputusan merugikan (penimbunan, panic buying), jadi hasil diposisikan sebagai perkiraan.
- **Bias wilayah dan periode:** daerah atau periode dengan data sedikit bisa kurang terwakili. Laporkan performa per periode.
- **Lonjakan tak terduga** (cuaca ekstrem, kebijakan) sulit diprediksi dan akan dibahas dalam analisis kesalahan.
- **Privasi:** data harga bersifat agregat, risiko privasi rendah.

## 11. Status Pengerjaan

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

**Minggu 2 [L] (Saat Ini)**
- [x] Informasi dataset (baris, kolom, tipe, ukuran, format) & deskripsi fitur (Bab 4.1–4.2)
- [x] Analisis kondisi data: missing, duplikat, outlier, noise (Bab 4.3)
- [x] EDA visualisasi tren, musiman, lonjakan hari raya (Bab 4.4)
- [x] Data cleaning (imputasi masa lalu / anti-leakage) (Bab 5.1)
- [x] Feature engineering (lag, rolling, fitur kalender) (Bab 5.2)
- [x] Transformasi data (scaling fit hanya pada data latih, window LSTM) (Bab 5.3)
- [x] Splitting kronologis ~70/15/15 tanpa shuffle (Bab 5.4)
- [x] Data balancing: justifikasi mengapa tidak diterapkan (Bab 5.5)
- [x] Ringkasan Apa–Mengapa–Bagaimana (Bab 5.6)

**Minggu berikutnya**
- [ ] Baseline dan XGBoost
- [ ] LSTM (minimal 10 epoch, plot loss)
- [ ] Evaluasi dan perbandingan model
- [ ] Laporan akhir dan video

## 12. Referensi

1. Amirudin, Prasetyo, S. A., & Triono, G. (2025). *[Judul lengkap, verifikasi dari dokumen asli]*. Universitas Budi Luhur.
2. [Penulis]. (2026). *[Judul lengkap, verifikasi dari dokumen asli]*. Jurnal Informatika Terpadu, 12(1).
3. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.
5. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780.
6. United Nations. (n.d.). *Transforming our world: The 2030 Agenda for Sustainable Development*. https://sdgs.un.org/2030agenda
