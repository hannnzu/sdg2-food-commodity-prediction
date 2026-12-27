# Ringkasan Tahap 4 — Evaluasi Final Test Set (Satu Kali)

## 1. Protokol Pra-Registrasi & Reproducibility
- Perintah menjalankan ulang: `python scripts/run_panel_stage4.py`
- Python `3.12.0`, pandas `2.2.2`, NumPy `2.4.6`, scikit-learn `1.5.0`, XGBoost `3.5.0`
- Runtime total Tahap 4: **30.18 detik**
- Strategi utama (dipilih dari Tahap 3): **`per_commodity_xgb`**
- Strategi sekunder pra-terdaftar: **`selective_hybrid`** (`global_xgb` hanya untuk `cabai_merah, cabai_rawit, telur_ayam, bawang_merah`; 6 komoditas lain memakai `naive = price_t`).
- Konfigurasi seluruh strategi dimuat persis dari `reports/model_configs_stage3.json` (commit `200e674`) tanpa tuning ulang.
- Keputusan protokol pra-tetap: seluruh model final di-refit pada **train+validation observed** (`target_date <= 2025-07-02` & `is_observed_target=True`, total **70,224** baris) dengan `n_jobs=1` dan `random_state=42` agar deterministik lintas mesin.
- Evaluasi test dilakukan **satu kali saja** pada periode `2025-07-03` s.d. `2026-02-12` (`is_observed_target=True`: **217** baris/deret, total **13,020** baris dari `13,500` baris kalender).
- Fitur lengkap (gitignored): `data/processed/panel_features_10x6_full.csv`
- Prediksi test per baris (gitignored): `data/processed/test_predictions_stage4.csv`

## 2. Tabel Agregat Performa Test Set (60 Deret Observed)
| Strategi | Median Perbaikan vs Naif (%) | Mean Perbaikan (%) | Deret Menang / 60 | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE |
|---|---:|---:|---:|---:|---:|---:|
| `selective_hybrid` | **+0.00%** | +2.09% | 18 / 60 | 84.24 | 0.2658% | 0.5875 |
| `naive` | **+0.00%** | +0.00% | 0 / 60 | 85.94 | 0.2691% | 0.6309 |
| `per_commodity_xgb` | **-1.65%** | -1.16% | 18 / 60 | 88.26 | 0.2810% | 0.5939 |
| `local_xgb` | **-1.76%** | -5.62% | 17 / 60 | 86.08 | 0.2722% | 0.6212 |
| `global_xgb` | **-5.47%** | -9.45% | 22 / 60 | 85.57 | 0.2702% | 0.6591 |
| `global_ridge` | **-38.21%** | -211.34% | 7 / 60 | 153.24 | 0.3732% | 0.9947 |

## 3. Median Perbaikan MAE vs Naif (%) per Komoditas di Test Set
| Komoditas | `per_commodity_xgb` | `selective_hybrid` | `global_xgb` | `local_xgb` | `global_ridge` |
|---|---:|---:|---:|---:|---:|
| `bawang_merah` | +2.92% | +5.47% | +5.47% | +2.35% | -5.08% |
| `bawang_putih` | -4.49% | +0.00% | -8.18% | -2.24% | -52.58% |
| `beras` | -1.68% | +0.00% | -26.75% | -3.85% | -380.21% |
| `cabai_merah` | +6.37% | +7.00% | +7.00% | +5.33% | -2.14% |
| `cabai_rawit` | +6.82% | +8.36% | +8.36% | +5.73% | -0.78% |
| `daging_ayam` | +3.64% | +0.00% | +4.61% | -1.25% | -8.86% |
| `daging_sapi` | -0.69% | +0.00% | -18.04% | -1.90% | -342.50% |
| `gula_pasir` | -1.86% | +0.00% | -19.87% | -2.04% | -248.06% |
| `minyak_goreng` | -5.15% | +0.00% | -17.30% | -5.64% | -404.72% |
| `telur_ayam` | -0.43% | +0.13% | +0.13% | -2.59% | -18.95% |

## 4. Analisis Error (Hari Raya & Perubahan Harga)
| Strategi | Kondisi | Jumlah Baris | MAE (Rp/kg) | Median Abs Error | MAPE (%) |
|---|---|---:|---:|---:|---:|
| `per_commodity_xgb` | `dekat_hari_raya_target == 1` | 1,200 | 335.89 | 14.88 | 0.6836% |
| `per_commodity_xgb` | `dekat_hari_raya_target == 0` | 11,820 | 226.34 | 10.51 | 0.5053% |
| `per_commodity_xgb` | `price_changed (y_diff != 0)` | 4,074 | 705.41 | 286.44 | 1.5521% |
| `per_commodity_xgb` | `price_unchanged (y_diff == 0)` | 8,946 | 22.87 | 0.49 | 0.0525% |
| `selective_hybrid` | `dekat_hari_raya_target == 1` | 1,200 | 325.42 | 2.22 | 0.6634% |
| `selective_hybrid` | `dekat_hari_raya_target == 0` | 11,820 | 220.49 | 0.21 | 0.4920% |
| `selective_hybrid` | `price_changed (y_diff != 0)` | 4,074 | 715.10 | 300.00 | 1.5768% |
| `selective_hybrid` | `price_unchanged (y_diff == 0)` | 8,946 | 9.32 | 0.00 | 0.0209% |
| `naive` | `dekat_hari_raya_target == 1` | 1,200 | 353.87 | 0.00 | 0.7255% |
| `naive` | `dekat_hari_raya_target == 0` | 11,820 | 233.47 | 0.00 | 0.5183% |
| `naive` | `price_changed (y_diff != 0)` | 4,074 | 781.61 | 350.00 | 1.7175% |
| `naive` | `price_unchanged (y_diff == 0)` | 8,946 | 0.00 | 0.00 | 0.0000% |

### 10 Error Absolut Terbesar (`per_commodity_xgb`)
| Komoditas | Provinsi | Tanggal Target | Aktual (Rp) | Prediksi (Rp) | Abs Error (Rp) |
|---|---|---|---:|---:|---:|
| `cabai_rawit` | `Banten` | `2025-12-01` | 69,900.00 | 54,877.53 | 15,022.47 |
| `cabai_rawit` | `DKI Jakarta` | `2025-12-01` | 68,050.00 | 55,505.66 | 12,544.34 |
| `cabai_rawit` | `DKI Jakarta` | `2026-01-02` | 76,100.00 | 64,760.87 | 11,339.13 |
| `cabai_rawit` | `Jawa Barat` | `2025-12-16` | 77,000.00 | 87,646.66 | 10,646.66 |
| `cabai_rawit` | `Jawa Timur` | `2025-12-01` | 50,350.00 | 39,983.02 | 10,366.98 |
| `cabai_merah` | `Banten` | `2025-09-15` | 58,800.00 | 48,938.03 | 9,861.97 |
| `bawang_merah` | `DKI Jakarta` | `2025-12-08` | 58,500.00 | 49,007.31 | 9,492.69 |
| `cabai_merah` | `DKI Jakarta` | `2025-09-15` | 62,850.00 | 53,382.25 | 9,467.75 |
| `cabai_rawit` | `Jawa Barat` | `2025-12-01` | 60,950.00 | 51,874.70 | 9,075.30 |
| `cabai_rawit` | `DI Yogyakarta` | `2025-12-01` | 54,400.00 | 45,741.38 | 8,658.62 |

## 5. Top-10 Feature Importance (`global_xgb` Final — Gain)
| Peringkat | Fitur | Gain | Porsi Gain (%) |
|---:|---|---:|---:|
| 1 | `other_provinces_pct_change_1` | 0.000744 | 10.25% |
| 2 | `dow_target` | 0.000577 | 7.94% |
| 3 | `zero_change_share_30` | 0.000542 | 7.47% |
| 4 | `month_target` | 0.000509 | 7.00% |
| 5 | `pct_change_1` | 0.000479 | 6.59% |
| 6 | `zero_change_share_7` | 0.000399 | 5.49% |
| 7 | `unchanged_streak_days` | 0.000394 | 5.42% |
| 8 | `zero_change_share_14` | 0.000350 | 4.82% |
| 9 | `ratio_roll_mean_7` | 0.000318 | 4.37% |
| 10 | `gap_days_since_observed` | 0.000293 | 4.04% |

## 6. Figur Artikel (300 DPI)
- `reports/figures/fig_heatmap_improvement_per_commodity.png`
- `reports/figures/fig_heatmap_improvement_hybrid.png`
- `reports/figures/fig_median_improvement_by_commodity.png`

## 7. Caveat & Pernyataan Kepatuhan Tahap 4
- **Persistensi tinggi komoditas stabil:** pada komoditas dengan *zero-change* tinggi (`beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`), model kompleks masih cenderung seri atau sedikit kalah dari `naive`, sementara keunggulan konsisten muncul di komoditas volatil.
- **Refit train+validation:** model final di-fit pada gabungan `train + validation observed` setelah seluruh hyperparameter dibekukan di Tahap 3.
- **Selective hybrid:** pilihan 4 komoditas (`cabai_merah`, `cabai_rawit`, `telur_ayam`, `bawang_merah`) ditetapkan di muka dari validation Tahap 3 sebelum test dibuka.
- **Asumsi spasial & kualitas sumber:** fitur spasial mengasumsikan harga 5 provinsi lain pada hari `t` tersedia saat prediksi `t+1`; file sumber `Cleaned_After_Imputation` mengandung nilai pecahan dari sumber.
- **Test set dievaluasi tepat satu kali** dalam satu eksekusi tanpa tuning ulang atau seleksi strategi berbasis hasil test.
