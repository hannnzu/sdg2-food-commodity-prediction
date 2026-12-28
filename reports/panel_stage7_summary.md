# Ringkasan Tahap 7 (Eksperimen) — Penyempurnaan Model Dua Tahap

## 1. Hipotesis
Gate biner Tahap 6 dapat disempurnakan empat arah: (1) soft gating mencampur prediksi regresor sebanding probabilitas berubah (eksponen gamma), (2) regresor dilatih hanya pada hari berubah, (3) regresor diberi bobot sampel lebih besar pada hari berubah, (4) probabilitas klasifikator dikalibrasi isotonic. Semua varian dilaporkan apa adanya, termasuk yang kalah.

## 2. Protokol (pra-terdaftar)
- Perintah menjalankan ulang: `python scripts/run_panel_stage7.py`
- Python `3.12.3`, pandas `2.2.2`, NumPy `2.4.6`, scikit-learn `1.5.0`, XGBoost `3.5.0`
- Runtime total: **28.24 detik**
- Training hanya train observed (**57,204** baris; hari berubah 22,253); evaluasi hanya validation observed (**13,020** baris, 217/deret), dievaluasi satu kali setelah semua pilihan terkunci.
- Klasifikator memakai konfigurasi terpilih Tahap 6 persis (max_depth=3, learning_rate=0,05); regresor memakai konfigurasi `global_xgb` Tahap 3 persis. Tidak ada tuning ulang.
- Semua seleksi (gamma, threshold, bobot hari berubah) hanya dari prediksi out-of-fold CV kronologis 3-fold di dalam train, berdasarkan mean improvement antar-60 deret; seri threshold dimenangkan nilai lebih tinggi. Kalibrasi isotonic di-fit hanya dari probabilitas/label OOF train.
- Pilihan OOF: gamma=**2**, threshold changed-only=**0.90**, bobot hari berubah=**2** dengan threshold **0.85**, threshold terkalibrasi=**0.65**.
- Seed 42, `n_jobs=1` untuk semua fit XGBoost.
- **Test tidak disentuh**: `target_date` maksimum yang diproses 2025-07-02. Hasil test Tahap 4 tidak dipakai untuk memilih varian/hyperparameter apa pun.

## 3. Seleksi Out-of-Fold (CV di Train)
| Varian | Pilihan | Nilai | Mean Improvement OOF (%) | Median OOF (%) | Deret Menang OOF |
|---|---|---:|---:|---:|---:|
| soft_gating_gamma | gamma_candidate | 0.5 | -0.99 | -2.22 | 21/60 |
| soft_gating_gamma | gamma_candidate | 1 | +0.42 | -1.24 | 21/60 |
| soft_gating_gamma | gamma_candidate | 2 | +1.37 | -0.48 | 24/60 |
| soft_gating_gamma | gamma_selected | 2 | +1.37 | -0.48 | 24/60 |
| soft_gating | gamma_fixed | 1 | +0.42 | -1.24 | 21/60 |
| changed_only_hard | threshold_selected | 0.9 | +1.09 | -0.25 | 22/60 |
| changed_only_soft | gamma_fixed | 1 | -11.89 | -11.27 | 17/60 |
| weighted_hard | weight_candidate | 2 | +1.95 | -0.01 | 27/60 |
| weighted_hard | weight_candidate | 3 | +1.83 | -0.12 | 26/60 |
| weighted_hard | weight_candidate | 5 | +1.65 | -0.20 | 25/60 |
| weighted_hard | weight_selected | 2 | +1.95 | -0.01 | 27/60 |
| weighted_hard | threshold_selected | 0.85 | +1.95 | -0.01 | 27/60 |
| weighted_soft | gamma_fixed | 1 | -1.68 | -3.41 | 21/60 |
| calibrated_hard | threshold_selected | 0.65 | +2.01 | +0.15 | 32/60 |
| calibrated_soft | gamma_fixed | 1 | +0.71 | -0.95 | 22/60 |

## 4. Hasil Validation (Observed, 60 Deret)
Mean gate weight: untuk gate hard = aktivasi gate; untuk soft = rata-rata bobot campuran p^gamma.

| Strategi | Median Improvement (%) | Mean Improvement (%) | Deret Menang | Median MAE (Rp/kg) | Median MAPE (%) | Median MASE | Mean Gate Weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| selective_hybrid (pembanding) | +0.00 | +1.31 | 16/60 | 128.46 | 0.3738 | 0.8942 | — |
| two_stage_global (pembanding) | +0.00 | +1.85 | 29/60 | 128.68 | 0.3653 | 0.8884 | 25.0% |
| soft_gating | -1.28 | +0.28 | 22/60 | 128.62 | 0.3704 | 0.8928 | 39.7% |
| soft_gating_gamma | -0.54 | +1.20 | 22/60 | 127.95 | 0.3700 | 0.8952 | 27.7% |
| changed_only_hard | +0.00 | +1.78 | 18/60 | 130.42 | 0.3812 | 0.8796 | 12.7% |
| changed_only_soft | -11.67 | -17.08 | 17/60 | 154.17 | 0.3770 | 1.0121 | 39.7% |
| weighted_hard | +0.00 | +2.09 | 24/60 | 128.91 | 0.3679 | 0.8688 | 18.4% |
| weighted_soft | -3.29 | -1.90 | 20/60 | 132.88 | 0.3658 | 0.8987 | 39.7% |
| calibrated_hard | +0.04 | +1.86 | 31/60 | 128.77 | 0.3653 | 0.8884 | 24.9% |
| calibrated_soft | -1.01 | +0.54 | 22/60 | 128.28 | 0.3707 | 0.8969 | 34.4% |

Pembanding selective_hybrid dan two_stage_global berasal dari artefak Tahap 3/6 ter-commit (nilai eksak, bukan pembulatan).

## 5. Metrik Klasifikator: Mentah vs Terkalibrasi Isotonic
| Split | Probabilitas | Brier Score | Log Loss | AUC | n |
|---|---|---:|---:|---:|---:|
| cv_oof | raw | 0.1248 | 0.4043 | 0.8988 | 42,744 |
| cv_oof | isotonic_calibrated | 0.1201 | 0.3809 | 0.8999 | 42,744 |
| validation | raw | 0.1215 | 0.3777 | 0.9077 | 13,020 |
| validation | isotonic_calibrated | 0.1163 | 0.3632 | 0.9073 | 13,020 |

Catatan: metrik OOF terkalibrasi bersifat in-sample terhadap kalibrator (di-fit dari OOF yang sama) sehingga optimistis; metrik validation adalah bukti kalibrasi yang jujur.

## 6. Error Analysis Hari Berubah vs Tidak Berubah (Validation Observed)
| Strategi | MAE Hari Berubah (Rp/kg) | MAE Hari Tidak Berubah (Rp/kg) |
|---|---:|---:|
| naive | 1073.59 | 0.00 |
| soft_gating | 1022.70 | 9.31 |
| soft_gating_gamma | 1026.95 | 7.03 |
| changed_only_hard | 1014.11 | 6.89 |
| changed_only_soft | 965.73 | 42.62 |
| weighted_hard | 1016.31 | 7.08 |
| weighted_soft | 996.69 | 18.62 |
| calibrated_hard | 1024.63 | 6.20 |
| calibrated_soft | 1026.11 | 8.15 |

## 7. Kriteria Keberhasilan (Ditetapkan Sebelum Jalan)
Syarat per varian: mean improvement > two_stage_global Tahap 6 (+1.85%), menang >= 29/60 deret, dan median improvement >= +0.00%.

- `soft_gating`: **TIDAK terpenuhi**.
- `soft_gating_gamma`: **TIDAK terpenuhi**.
- `changed_only_hard`: **TIDAK terpenuhi**.
- `changed_only_soft`: **TIDAK terpenuhi**.
- `weighted_hard`: **TIDAK terpenuhi**.
- `weighted_soft`: **TIDAK terpenuhi**.
- `calibrated_hard`: **TERPENUHI**.
- `calibrated_soft`: **TIDAK terpenuhi**.

**Kesimpulan: minimal satu varian penyempurnaan memenuhi kriteria pra-terdaftar di validation.** Varian lain yang tidak memenuhi tetap dilaporkan apa adanya; klaim tetap sebatas validation sampai diuji di periode yang belum dibuka.

## 8. Caveat
- Klaim hanya sebatas validation observed; test tidak dievaluasi, sehingga tidak ada klaim performa test untuk varian Tahap 7.
- Kalibrasi isotonic bersifat monoton, sehingga gate hard terkalibrasi hampir identik dengan gate Tahap 6 (threshold terkalibrasi 0,65 setara kasar threshold mentah 0,75); keunggulan mean-nya sangat kecil dan tidak boleh dibaca sebagai lompatan performa. Nilai utama kalibrasi ada pada probabilitas yang lebih jujur (Brier validation membaik), bukan pada gate-nya.
- Delapan varian dibandingkan pada validation yang sama; varian terbaik di validation berisiko optimisme seleksi antar-varian dan harus dikonfirmasi di periode baru sebelum diklaim unggul.
- Asumsi fitur spasial dan caveat `Cleaned_After_Imputation` sama seperti Tahap 1–6.
