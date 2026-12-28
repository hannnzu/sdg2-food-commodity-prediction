# Ringkasan Tahap 6 (Eksperimen) — Model Dua Tahap Deteksi Perubahan

## 1. Hipotesis
Model regresi mengalahkan naif pada hari harga berubah tetapi membayar error kecil pada hari harga tidak berubah. Eksperimen ini menggeneralisasi hybrid selektif Tahap 4 dari level komoditas ke level hari: klasifikator global memprediksi probabilitas harga berubah besok; regresor `global_xgb` hanya dipakai bila probabilitas mencapai threshold terpilih, selain itu prediksi naif (harga besok = harga hari ini).

## 2. Protokol (pra-terdaftar)
- Perintah menjalankan ulang: `python scripts/run_panel_stage6.py`
- Python `3.12.3`, pandas `2.2.2`, NumPy `2.4.6`, scikit-learn `1.5.0`, XGBoost `3.5.0`
- Runtime total: **22.99 detik**
- Training hanya train observed (**57,204** baris); evaluasi hanya validation observed (**13,020** baris, 217/deret), dievaluasi satu kali setelah konfigurasi dan threshold terkunci.
- Fitur klasifikator dan regresor identik daftar fitur `global_xgb` Tahap 3 (20 fitur relatif/persistensi/spasial/kalender + one-hot commodity/province); tidak ada fitur baru.
- Regresor memakai konfigurasi `global_xgb` persis dari `reports/model_configs_stage3.json`, dilatih pada seluruh train observed.
- Klasifikator terpilih dari Brier score out-of-fold CV kronologis di train: `{'max_depth': 3, 'learning_rate': 0.05}` (grid max_depth [2,3] × learning_rate [0,03,0,05]); `scale_pos_weight` dihitung per fold training, nilai final 1.5706.
- Threshold terpilih **0.75** dari grid 0,05–0,95 berdasarkan mean improvement antar-60 deret pada prediksi out-of-fold CV di train (seri dimenangkan threshold lebih tinggi).
- Seed 42, `n_jobs=1` untuk semua fit XGBoost.
- **Test tidak disentuh**: tidak ada baris test yang dibuat/dievaluasi; `target_date` maksimum yang diproses 2025-07-02. Hasil test Tahap 4 tidak dipakai untuk memilih konfigurasi/threshold/varian.

## 3. Kurva Threshold Out-of-Fold (CV di Train)
| Threshold | Mean Improvement (%) | Median Improvement (%) | Deret Menang | Aktivasi Gate |
|---:|---:|---:|---:|---:|
| 0.05 | -3.66 | -4.06 | 21/60 | 76.3% |
| 0.10 | -2.73 | -4.04 | 21/60 | 68.8% |
| 0.15 | -1.96 | -3.44 | 21/60 | 63.3% |
| 0.20 | -1.30 | -2.47 | 21/60 | 58.5% |
| 0.25 | -0.79 | -2.27 | 21/60 | 54.9% |
| 0.30 | -0.27 | -1.89 | 22/60 | 51.5% |
| 0.35 | +0.18 | -1.55 | 22/60 | 48.2% |
| 0.40 | +0.63 | -1.18 | 22/60 | 44.9% |
| 0.45 | +1.13 | -0.64 | 23/60 | 41.9% |
| 0.50 | +1.49 | -0.26 | 25/60 | 39.5% |
| 0.55 | +1.68 | -0.17 | 28/60 | 37.2% |
| 0.60 | +1.76 | -0.07 | 28/60 | 35.0% |
| 0.65 | +1.83 | -0.10 | 29/60 | 32.8% |
| 0.70 | +1.93 | -0.01 | 30/60 | 30.7% |
| 0.75 ← terpilih | +2.01 | +0.18 | 32/60 | 28.4% |
| 0.80 | +1.94 | -0.01 | 29/60 | 25.9% |
| 0.85 | +1.94 | +0.01 | 31/60 | 22.7% |
| 0.90 | +1.73 | +0.02 | 31/60 | 17.2% |
| 0.95 | +1.01 | -0.00 | 27/60 | 7.9% |

## 4. Hasil Validation (Observed, 60 Deret)
| Strategi | Median Improvement (%) | Mean Improvement (%) | Deret Menang | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE | Aktivasi Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive | +0.00 | +0.00 | 0/60 | 130.18 | 0.3866 | 0.9273 | — |
| global_xgb | -3.94 | -6.05 | 19/60 | 132.17 | 0.3796 | 0.9268 | — |
| per_commodity_xgb | -1.21 | -1.64 | 17/60 | 140.27 | 0.3887 | 0.9266 | — |
| selective_hybrid | +0.00 | +1.31 | 16/60 | 128.46 | 0.3738 | 0.8942 | — |
| two_stage_global | +0.00 | +1.85 | 29/60 | 128.68 | 0.3653 | 0.8884 | 25.0% |
| two_stage_hybrid_scope | +0.00 | +1.83 | 20/60 | 128.46 | 0.3655 | 0.8884 | 18.0% |

Pembanding naive/global/per-commodity/hybrid berasal dari artefak Tahap 3 ter-commit; hybrid diturunkan persis dari aturan pra-terdaftarnya (global hanya cabai_merah, cabai_rawit, telur_ayam, bawang_merah).

### Aktivasi gate dan improvement median per komoditas
| Komoditas | two_stage_global aktivasi | two_stage_global median imp. (%) | two_stage_hybrid_scope aktivasi | two_stage_hybrid_scope median imp. (%) |
|---|---:|---:|---:|---:|
| bawang_merah | 38.6% | +2.48 | 38.6% | +2.48 |
| bawang_putih | 27.0% | +0.02 | 0.0% | +0.00 |
| beras | 0.0% | +0.00 | 0.0% | +0.00 |
| cabai_merah | 54.2% | +4.95 | 54.2% | +4.95 |
| cabai_rawit | 57.1% | +2.65 | 57.1% | +2.65 |
| daging_ayam | 38.9% | +0.94 | 0.0% | +0.00 |
| daging_sapi | 2.3% | +0.00 | 0.0% | +0.00 |
| gula_pasir | 0.3% | -0.08 | 0.0% | +0.00 |
| minyak_goreng | 2.2% | +0.00 | 0.0% | +0.00 |
| telur_ayam | 29.8% | +4.62 | 29.8% | +4.62 |

## 5. Metrik Klasifikator
| Split | Brier Score | Log Loss | AUC | Prevalensi Berubah | n |
|---|---:|---:|---:|---:|---:|
| cv_oof | 0.1248 | 0.4043 | 0.8988 | 36.2% | 42,744 |
| validation | 0.1215 | 0.3777 | 0.9077 | 33.0% | 13,020 |

Kalibrasi per desil probabilitas di validation tersedia di `reports/two_stage_classifier_metrics.csv` (section `calibration_validation`).

## 6. Error Analysis Hari Berubah vs Tidak Berubah (Validation Observed)
| Strategi | MAE Hari Berubah (Rp/kg) | MAE Hari Tidak Berubah (Rp/kg) |
|---|---:|---:|
| naive | 1073.59 | 0.00 |
| selective_hybrid | 1020.95 | 11.56 |
| two_stage_global | 1024.62 | 6.31 |
| two_stage_hybrid_scope | 1026.68 | 5.41 |

## 7. Kriteria Keberhasilan (Ditetapkan Sebelum Jalan)
Syarat: mean improvement > hybrid (+1.31%), menang >= 16/60 deret, dan median improvement >= hybrid (+0.00%).

- `two_stage_global`: **TERPENUHI**.
- `two_stage_hybrid_scope`: **TERPENUHI**.

**Kesimpulan: eksperimen berhasil menguatkan artikel** pada level validation sesuai kriteria pra-terdaftar.

## 8. Caveat
- Klaim eksperimen ini hanya sebatas validation observed; test tidak dievaluasi, sehingga tidak ada klaim performa test untuk model dua tahap.
- Threshold dan konfigurasi dipilih dari CV di dalam train; validation dipakai satu kali untuk evaluasi, bukan seleksi.
- Regresor final dilatih ulang dengan `n_jobs=1`; angka global/hybrid pembanding tetap artefak Tahap 3, sehingga selisih kecil akibat determinisme lintas mesin mungkin ada pada error analysis per baris.
- Asumsi fitur spasial sama seperti Tahap 2–4: harga provinsi Jawa lain pada hari t diasumsikan tersedia saat memprediksi t+1.
- Dataset berasal dari folder `Cleaned_After_Imputation` dengan metode imputasi penyedia yang tidak terdokumentasi; caveat Tahap 1–4 tetap berlaku.
