# Ringkasan Tahap 8 (Eksperimen) — Interval Prediksi Conformal

## 1. Tujuan
Memberi interval prediksi H+1 (bukan hanya titik) untuk dua model utama Tahap 7 — `calibrated_hard` dan `weighted_hard` — dengan split conformal prediction, lalu menguji coverage empirisnya di validation. Rujukan teori interval: Safitri, Afendi & Susetyo (2025) membandingkan residual bootstrap dan quantile regression untuk gradient boosting; tahap ini memakai split conformal karena memberi jaminan coverage marginal finite-sample di bawah exchangeability residual kalibrasi.

## 2. Protokol
- Perintah menjalankan ulang: `python scripts/run_panel_stage8.py`
- Python `3.12.3`, pandas `2.2.2`, NumPy `2.4.6`, scikit-learn `1.5.0`, XGBoost `3.5.0`
- Runtime total: **18.63 detik**
- Kalibrasi conformal HANYA dari residual out-of-fold CV kronologis 3-fold di dalam train (**42,744** baris). Validation tidak pernah dipakai kalibrasi; hanya dievaluasi satu kali untuk coverage (**13,020** baris observed).
- Skor nonconformity ternormalisasi: `|y - pred| / price_t`, agar satu kuantil sebanding antar komoditas beda level harga. Kuantil conformal memakai koreksi finite-sample `ceil((n+1)*level)/n`.
- Interval: `pred ± q * price_t`, batas bawah di-clip 0, selalu memuat prediksi titik. Level nominal 80% dan 90%.
- Varian: `global` (satu kuantil), `per_commodity` (kuantil per komoditas), `gate_conditional` (kuantil terpisah hari gate aktif vs fallback naive). Pilihan model/threshold terkunci dari Tahap 7 (calibrated 0,65; weighted w=2 threshold 0,85), tidak dipilih ulang.
- **Test tidak disentuh**: `target_date` maksimum yang diproses 2025-07-02.

## 3. Hasil Validation: Coverage dan Lebar Interval
| Model | Varian | Level | Coverage Empiris | Selisih (pp) | Median Lebar (Rp/kg) | Median Lebar (% harga) |
|---|---|---:|---:|---:|---:|---:|
| calibrated_hard | global | 80% | 80.55% | +0.55 | 463 | 1.31% |
| calibrated_hard | global | 90% | 89.09% | -0.91 | 1,207 | 3.42% |
| calibrated_hard | per_commodity | 80% | 81.74% | +1.74 | 345 | 1.01% |
| calibrated_hard | per_commodity | 90% | 90.15% | +0.15 | 709 | 2.24% |
| calibrated_hard | gate_conditional | 80% | 81.11% | +1.11 | 0 | 0.00% |
| calibrated_hard | gate_conditional | 90% | 88.64% | -1.36 | 443 | 1.04% |
| weighted_hard | global | 80% | 80.36% | +0.36 | 468 | 1.33% |
| weighted_hard | global | 90% | 89.06% | -0.94 | 1,211 | 3.43% |
| weighted_hard | per_commodity | 80% | 81.99% | +1.99 | 349 | 1.02% |
| weighted_hard | per_commodity | 90% | 90.25% | +0.25 | 710 | 2.24% |
| weighted_hard | gate_conditional | 80% | 79.07% | -0.93 | 109 | 0.28% |
| weighted_hard | gate_conditional | 90% | 88.14% | -1.86 | 570 | 1.47% |

## 4. Kuantil Conformal Terkalibrasi (dari OOF Train)
| Model | Varian | Grup | Level | n Kalibrasi | q (% harga) |
|---|---|---|---:|---:|---:|
| calibrated_hard | global | ALL | 80% | 42,744 | 0.657% |
| calibrated_hard | global | ALL | 90% | 42,744 | 1.712% |
| calibrated_hard | gate_conditional | gate_active | 80% | 12,110 | 2.084% |
| calibrated_hard | gate_conditional | gate_active | 90% | 12,110 | 3.657% |
| calibrated_hard | gate_conditional | gate_naive | 80% | 30,634 | 0.000% |
| calibrated_hard | gate_conditional | gate_naive | 90% | 30,634 | 0.522% |
| calibrated_hard | per_commodity | bawang_merah | 80% | 4,272 | 1.229% |
| calibrated_hard | per_commodity | bawang_merah | 90% | 4,272 | 2.439% |
| calibrated_hard | per_commodity | bawang_putih | 80% | 4,272 | 0.451% |
| calibrated_hard | per_commodity | bawang_putih | 90% | 4,272 | 1.126% |
| calibrated_hard | per_commodity | beras | 80% | 4,272 | 0.000% |
| calibrated_hard | per_commodity | beras | 90% | 4,272 | 0.352% |
| calibrated_hard | per_commodity | cabai_merah | 80% | 4,284 | 2.556% |
| calibrated_hard | per_commodity | cabai_merah | 90% | 4,284 | 4.607% |
| calibrated_hard | per_commodity | cabai_rawit | 80% | 4,284 | 2.701% |
| calibrated_hard | per_commodity | cabai_rawit | 90% | 4,284 | 4.786% |
| calibrated_hard | per_commodity | daging_ayam | 80% | 4,272 | 0.915% |
| calibrated_hard | per_commodity | daging_ayam | 90% | 4,272 | 1.567% |
| calibrated_hard | per_commodity | daging_sapi | 80% | 4,272 | 0.000% |
| calibrated_hard | per_commodity | daging_sapi | 90% | 4,272 | 0.042% |
| calibrated_hard | per_commodity | gula_pasir | 80% | 4,272 | 0.000% |
| calibrated_hard | per_commodity | gula_pasir | 90% | 4,272 | 0.287% |
| calibrated_hard | per_commodity | minyak_goreng | 80% | 4,272 | 0.000% |
| calibrated_hard | per_commodity | minyak_goreng | 90% | 4,272 | 0.277% |
| calibrated_hard | per_commodity | telur_ayam | 80% | 4,272 | 0.559% |
| calibrated_hard | per_commodity | telur_ayam | 90% | 4,272 | 1.112% |
| weighted_hard | global | ALL | 80% | 42,744 | 0.663% |
| weighted_hard | global | ALL | 90% | 42,744 | 1.717% |
| weighted_hard | gate_conditional | gate_active | 80% | 9,684 | 2.227% |
| weighted_hard | gate_conditional | gate_active | 90% | 9,684 | 3.860% |
| weighted_hard | gate_conditional | gate_naive | 80% | 33,060 | 0.140% |
| weighted_hard | gate_conditional | gate_naive | 90% | 33,060 | 0.735% |
| weighted_hard | per_commodity | bawang_merah | 80% | 4,272 | 1.248% |
| weighted_hard | per_commodity | bawang_merah | 90% | 4,272 | 2.429% |
| weighted_hard | per_commodity | bawang_putih | 80% | 4,272 | 0.459% |
| weighted_hard | per_commodity | bawang_putih | 90% | 4,272 | 1.130% |
| weighted_hard | per_commodity | beras | 80% | 4,272 | 0.000% |
| weighted_hard | per_commodity | beras | 90% | 4,272 | 0.352% |
| weighted_hard | per_commodity | cabai_merah | 80% | 4,284 | 2.569% |
| weighted_hard | per_commodity | cabai_merah | 90% | 4,284 | 4.569% |
| weighted_hard | per_commodity | cabai_rawit | 80% | 4,284 | 2.706% |
| weighted_hard | per_commodity | cabai_rawit | 90% | 4,284 | 4.768% |
| weighted_hard | per_commodity | daging_ayam | 80% | 4,272 | 0.927% |
| weighted_hard | per_commodity | daging_ayam | 90% | 4,272 | 1.559% |
| weighted_hard | per_commodity | daging_sapi | 80% | 4,272 | 0.000% |
| weighted_hard | per_commodity | daging_sapi | 90% | 4,272 | 0.041% |
| weighted_hard | per_commodity | gula_pasir | 80% | 4,272 | 0.000% |
| weighted_hard | per_commodity | gula_pasir | 90% | 4,272 | 0.288% |
| weighted_hard | per_commodity | minyak_goreng | 80% | 4,272 | 0.000% |
| weighted_hard | per_commodity | minyak_goreng | 90% | 4,272 | 0.277% |
| weighted_hard | per_commodity | telur_ayam | 80% | 4,272 | 0.563% |
| weighted_hard | per_commodity | telur_ayam | 90% | 4,272 | 1.109% |

## 5. Coverage per Komoditas (varian per_commodity)
| Model | Level | Komoditas | Coverage | Selisih (pp) | Median Lebar (% harga) | Aktivasi Gate |
|---|---:|---|---:|---:|---:|---:|
| calibrated_hard | 80% | bawang_merah | 80.03% | +0.03 | 2.46% | 38.3% |
| calibrated_hard | 80% | bawang_putih | 80.95% | +0.95 | 0.90% | 26.7% |
| calibrated_hard | 80% | beras | 89.94% | +9.94 | 0.00% | 0.0% |
| calibrated_hard | 80% | cabai_merah | 74.65% | -5.35 | 5.11% | 54.1% |
| calibrated_hard | 80% | cabai_rawit | 73.89% | -6.11 | 5.40% | 57.0% |
| calibrated_hard | 80% | daging_ayam | 82.26% | +2.26 | 1.83% | 38.8% |
| calibrated_hard | 80% | daging_sapi | 84.56% | +4.56 | 0.00% | 2.3% |
| calibrated_hard | 80% | gula_pasir | 88.56% | +8.56 | 0.00% | 0.3% |
| calibrated_hard | 80% | minyak_goreng | 82.41% | +2.41 | 0.00% | 2.2% |
| calibrated_hard | 80% | telur_ayam | 80.11% | +0.11 | 1.12% | 29.5% |
| calibrated_hard | 90% | bawang_merah | 88.79% | -1.21 | 4.88% | 38.3% |
| calibrated_hard | 90% | bawang_putih | 91.40% | +1.40 | 2.25% | 26.7% |
| calibrated_hard | 90% | beras | 96.54% | +6.54 | 0.70% | 0.0% |
| calibrated_hard | 90% | cabai_merah | 86.18% | -3.82 | 9.21% | 54.1% |
| calibrated_hard | 90% | cabai_rawit | 84.10% | -5.90 | 9.57% | 57.0% |
| calibrated_hard | 90% | daging_ayam | 89.86% | -0.14 | 3.13% | 38.8% |
| calibrated_hard | 90% | daging_sapi | 86.48% | -3.52 | 0.08% | 2.3% |
| calibrated_hard | 90% | gula_pasir | 96.85% | +6.85 | 0.57% | 0.3% |
| calibrated_hard | 90% | minyak_goreng | 93.93% | +3.93 | 0.55% | 2.2% |
| calibrated_hard | 90% | telur_ayam | 87.40% | -2.60 | 2.22% | 29.5% |
| weighted_hard | 80% | bawang_merah | 80.49% | +0.49 | 2.50% | 29.8% |
| weighted_hard | 80% | bawang_putih | 80.65% | +0.65 | 0.92% | 13.7% |
| weighted_hard | 80% | beras | 89.94% | +9.94 | 0.00% | 0.0% |
| weighted_hard | 80% | cabai_merah | 75.27% | -4.73 | 5.14% | 44.7% |
| weighted_hard | 80% | cabai_rawit | 73.66% | -6.34 | 5.41% | 49.5% |
| weighted_hard | 80% | daging_ayam | 82.64% | +2.64 | 1.85% | 25.7% |
| weighted_hard | 80% | daging_sapi | 85.18% | +5.18 | 0.00% | 0.9% |
| weighted_hard | 80% | gula_pasir | 88.56% | +8.56 | 0.00% | 0.1% |
| weighted_hard | 80% | minyak_goreng | 83.49% | +3.49 | 0.00% | 0.3% |
| weighted_hard | 80% | telur_ayam | 80.03% | +0.03 | 1.13% | 18.7% |
| weighted_hard | 90% | bawang_merah | 89.02% | -0.98 | 4.86% | 29.8% |
| weighted_hard | 90% | bawang_putih | 91.47% | +1.47 | 2.26% | 13.7% |
| weighted_hard | 90% | beras | 96.54% | +6.54 | 0.70% | 0.0% |
| weighted_hard | 90% | cabai_merah | 86.18% | -3.82 | 9.14% | 44.7% |
| weighted_hard | 90% | cabai_rawit | 84.95% | -5.05 | 9.54% | 49.5% |
| weighted_hard | 90% | daging_ayam | 89.40% | -0.60 | 3.12% | 25.7% |
| weighted_hard | 90% | daging_sapi | 86.25% | -3.75 | 0.08% | 0.9% |
| weighted_hard | 90% | gula_pasir | 97.31% | +7.31 | 0.58% | 0.1% |
| weighted_hard | 90% | minyak_goreng | 93.93% | +3.93 | 0.55% | 0.3% |
| weighted_hard | 90% | telur_ayam | 87.48% | -2.52 | 2.22% | 18.7% |

## 6. Diagnostik Hari Gate Aktif vs Naive (varian gate_conditional)
| Model | Level | Kelompok | n | Coverage | Median Lebar (% harga) |
|---|---:|---|---:|---:|---:|
| calibrated_hard | 80% | [gate_active] | 3,244 | 75.25% | 4.17% |
| calibrated_hard | 80% | [gate_naive] | 9,776 | 83.05% | 0.00% |
| calibrated_hard | 90% | [gate_active] | 3,244 | 85.23% | 7.31% |
| calibrated_hard | 90% | [gate_naive] | 9,776 | 89.77% | 1.04% |
| weighted_hard | 80% | [gate_active] | 2,390 | 74.98% | 4.45% |
| weighted_hard | 80% | [gate_naive] | 10,630 | 79.99% | 0.28% |
| weighted_hard | 90% | [gate_active] | 2,390 | 84.64% | 7.72% |
| weighted_hard | 90% | [gate_naive] | 10,630 | 88.93% | 1.47% |

## 7. Pembacaan Jujur
- `calibrated_hard` / `global` level 80%: coverage 80.55% (+0.55 pp, dekat nominal), median lebar 1.31% harga.
- `calibrated_hard` / `global` level 90%: coverage 89.09% (-0.91 pp, dekat nominal), median lebar 3.42% harga.
- `calibrated_hard` / `per_commodity` level 80%: coverage 81.74% (+1.74 pp, dekat nominal), median lebar 1.01% harga.
- `calibrated_hard` / `per_commodity` level 90%: coverage 90.15% (+0.15 pp, dekat nominal), median lebar 2.24% harga.
- `calibrated_hard` / `gate_conditional` level 80%: coverage 81.11% (+1.11 pp, dekat nominal), median lebar 0.00% harga.
- `calibrated_hard` / `gate_conditional` level 90%: coverage 88.64% (-1.36 pp, dekat nominal), median lebar 1.04% harga.
- `weighted_hard` / `global` level 80%: coverage 80.36% (+0.36 pp, dekat nominal), median lebar 1.33% harga.
- `weighted_hard` / `global` level 90%: coverage 89.06% (-0.94 pp, dekat nominal), median lebar 3.43% harga.
- `weighted_hard` / `per_commodity` level 80%: coverage 81.99% (+1.99 pp, dekat nominal), median lebar 1.02% harga.
- `weighted_hard` / `per_commodity` level 90%: coverage 90.25% (+0.25 pp, dekat nominal), median lebar 2.24% harga.
- `weighted_hard` / `gate_conditional` level 80%: coverage 79.07% (-0.93 pp, dekat nominal), median lebar 0.28% harga.
- `weighted_hard` / `gate_conditional` level 90%: coverage 88.14% (-1.86 pp, dekat nominal), median lebar 1.47% harga.
- Coverage conformal dijamin marginal di bawah exchangeability; deret waktu dengan drift dapat melanggarnya, jadi angka validation di atas adalah bukti empirisnya, bukan jaminan untuk periode berikutnya.
- Kalibrator isotonic di-fit dari OOF gabungan lalu diterapkan kembali ke baris OOF untuk penentuan gate `calibrated_hard`; prediksi klasifikator/regresor OOF tetap jujur, penentuan gate sedikit in-sample. Pengaruhnya kecil karena gate isotonic hampir identik dengan gate mentah Tahap 6.
- Beberapa kuantil 80% bernilai 0 (beras, gula pasir, minyak goreng, daging sapi, dan kelompok gate-naive calibrated_hard): lebih dari 80% residual kalibrasi kelompok itu persis nol karena harga tidak berubah, sehingga interval 80% menyusut jadi titik. Itu konsekuensi jujur persistensi, bukan bug; untuk komoditas stabil interval 90% lebih informatif.
- Coverage bersyarat hari gate aktif selalu di bawah nominal (mis. gate_conditional 90%: ~85% di hari aktif vs ~89-90% di hari naive), dan komoditas volatil (cabai) under-coverage di level 90% sementara komoditas stabil over-coverage. Artinya residual validation lebih berat di hari/komoditas volatil daripada residual kalibrasi train (drift), dan jaminan marginal tidak menjamin coverage bersyarat.
- Interval simetris di sekitar titik prediksi; distribusi residual harga yang miring (lonjakan naik) belum dimodelkan asimetris.
- Klaim hanya sebatas validation observed; test tidak dievaluasi. Asumsi fitur spasial dan caveat `Cleaned_After_Imputation` sama seperti Tahap 1–7.
