# Ringkasan Tahap 3 — Perbandingan Strategi Model (Validation Observed)

## 1. Reproducibility & Protokol
- Perintah menjalankan ulang: `python scripts/run_panel_stage3.py`
- Python `3.12.0`, pandas `2.2.2`, NumPy `2.4.6`, scikit-learn `1.5.0`, XGBoost `3.5.0`
- Runtime total Tahap 3: **419.70 detik**
- Jumlah baris latih (`split='train'` & `is_observed_target=True`): **57,204** baris total (**953** baris per deret, identik untuk semua 4 strategi).
- Jumlah baris evaluasi validation (`split='validation'` & `is_observed_target=True`): **13,020** baris total (**217** baris per deret).
- Tuning dilakukan **hanya** menggunakan 3-fold chronological `TimeSeriesSplit` berbasis `target_date` di dalam `train` observed dengan kriteria seleksi: median antar-60 deret dari `(MAE CV model / MAE CV naif)`.
- Prediksi per baris validation disimpan (gitignored) di: `data/processed/val_predictions_stage3.csv`

## 2. Konfigurasi Terpilih per Strategi (dari CV Train)
| Strategi | Target | Jumlah Model | Parameter Terpilih | CV Median Ratio vs Naif |
|---|---|---:|---|---:|
| `per_commodity_xgb` | `y_pct` | 10 | `{"learning_rate": 0.03, "max_depth": 2, "min_child_weight": 5}` | 1.02222 |
| `local_xgb` | `y_diff` | 60 | `{"learning_rate": 0.03, "max_depth": 2, "min_child_weight": 5}` | 1.06500 |
| `global_xgb` | `y_pct` | 1 | `{"learning_rate": 0.03, "max_depth": 4, "min_child_weight": 5}` | 1.04718 |
| `global_ridge` | `y_pct` | 1 | `{"alpha": 1000.0}` | 1.32247 |

## 3. Tabel Agregat Performa Validation (60 Deret Observed)
| Strategi | Median Perbaikan vs Naif (%) | Mean Perbaikan (%) | Deret Menang / 60 | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE |
|---|---:|---:|---:|---:|---:|---:|
| `per_commodity_xgb` | **-1.21%** | -1.64% | 17 / 60 | 140.27 | 0.3887% | 0.9266 |
| `local_xgb` | **-1.92%** | -6.88% | 14 / 60 | 152.99 | 0.3963% | 0.9553 |
| `global_xgb` | **-3.94%** | -6.05% | 19 / 60 | 132.17 | 0.3796% | 0.9268 |
| `global_ridge` | **-32.74%** | -121.14% | 3 / 60 | 192.11 | 0.4578% | 1.2681 |

## 4. Median Perbaikan MAE vs Naif (%) per Komoditas
| Komoditas | `local_xgb` | `global_xgb` | `per_commodity_xgb` | `global_ridge` |
|---|---:|---:|---:|---:|
| `bawang_merah` | +0.12% | +1.48% | -0.93% | -10.36% |
| `bawang_putih` | -4.29% | -4.13% | -3.32% | -33.09% |
| `beras` | -1.89% | -13.89% | -1.32% | -245.28% |
| `cabai_merah` | +2.10% | +4.85% | +1.82% | -6.06% |
| `cabai_rawit` | +1.18% | +2.39% | +1.63% | -5.76% |
| `daging_ayam` | -6.85% | -1.45% | -3.12% | -13.21% |
| `daging_sapi` | -1.42% | -7.47% | -0.50% | -67.68% |
| `gula_pasir` | -8.99% | -16.54% | -1.69% | -210.51% |
| `minyak_goreng` | -30.05% | -14.80% | -3.22% | -111.12% |
| `telur_ayam` | +1.12% | +2.89% | +1.06% | -10.02% |

## 5. Rekomendasi Strategi & Analisis Deret Terbaik/Terburuk
- **Rekomendasi strategi (berdasarkan kriteria prategas):** **`per_commodity_xgb`** (median perbaikan `-1.21%`, menang di `17 / 60` deret, median MAPE `0.3887%`). *Keputusan akhir strategi untuk Tahap 4 tetap berada di auditor.*
- **Deret terbaik (`per_commodity_xgb`):** `cabai_rawit` — `Jawa Barat` (perbaikan `+12.42%`, MAE `1,097.75` vs Naif `1,253.46`).
- **Deret terburuk (`per_commodity_xgb`):** `daging_ayam` — `DI Yogyakarta` (perbaikan `-18.32%`, MAE `149.94` vs Naif `126.73`).

## 6. Caveat & Kepatuhan Tahap 3
- **Persistensi komoditas stabil:** pada komoditas dengan *zero-change* sangat tinggi (`beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`), model regresi cenderung seri atau sedikit kalah dari naif karena variasi harian hampir nol.
- **Target `y_pct` untuk pooling:** diperlukan agar komoditas berskala Rp 13 rb/kg dan Rp 140 rb/kg dapat di-pool dalam satu model global/per-komoditas tanpa didominasi komoditas berharga tinggi.
- **Asumsi spasial & nilai pecahan:** fitur spasial mengasumsikan harga 5 provinsi lain pada hari `t` tersedia saat prediksi `t+1`; nilai pecahan `Cleaned_After_Imputation` dibiarkan apa adanya.
- **Periode test (`2025-07-03` s.d. `2026-02-12`) TIDAK disentuh sama sekali**, tuning hanya memakai CV di `train`, dan validation hanya dievaluasi satu kali per strategi.
