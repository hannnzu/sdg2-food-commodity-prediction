# Ringkasan Tahap 2 — Feature Engineering Panel 10x6 (Anti-Leakage)

## 1. Reproducibility & Environment
- Perintah menjalankan ulang: `python scripts/build_panel_stage2.py`
- Python: `3.12.0`
- pandas: `2.2.2`
- NumPy: `2.4.6`

## 2. Konfirmasi Dimensi, Warm-Up, & Split
- Jumlah deret komoditas-provinsi: **60** (ekspektasi: 60)
- Baris warm-up yang dibuang per deret (`feature_date` `2022-01-01` s.d. `2022-01-30`): **30** hari (total 1,800 baris) karena fitur terpanjang `zero_change_share_30` memerlukan 30 perubahan harian.
- Rentang `feature_date`: `2022-01-31` s.d. `2025-07-01`
- Rentang `target_date`: `2022-02-01` s.d. `2025-07-02`
- Train (`target_date` `2022-02-01` s.d. `2024-11-18`): **1,022** baris/deret (total **61,320** baris)
- Validation (`target_date` `2024-11-19` s.d. `2025-07-02`): **226** baris/deret (total **13,560** baris)
- Total panel fitur: **1,248** baris/deret (**74,880** baris, ekspektasi: 74,880)
- Path panel fitur (gitignored): `data/processed/panel_features_10x6.csv`

## 3. Daftar Grup Fitur & Metadata
- Total fitur: **29** fitur numerik + **2** kategorikal (`commodity`, `province`) + **6** kolom metadata terpisah (`feature_date, target_date, split, is_observed_target, y_price, y_diff`).

| Grup Fitur | Jumlah Fitur | Batas Informasi (`information_up_to`) |
|---|---:|---|
| `A_dasar` | 9 | `t` |
| `B_relatif` | 6 | `t` |
| `C_persistensi` | 7 | `t` |
| `D_spasial` | 2 | `t` |
| `E_kalender_target` | 5 | `target_date (calendar only)` |
| `F_kategorikal` | 2 | `t` |

## 4. Asumsi Fitur Spasial
- Untuk fitur `price_ratio_other_provinces` dan `other_provinces_pct_change_1`, **diasumsikan harga komoditas yang sama di 5 provinsi Jawa lainnya pada hari `t` sudah tersedia pada saat prediksi harga `t + 1` dibuat**.

## 5. Audit Fitur & Kepatuhan Tahap 2
- Total missing values pada fitur numerik (train + validation): **0**
- Fitur konstan pada split train (`n_unique_train <= 1`): **Tidak ada (0 fitur)**
- **Baris periode test (`target_date > 2025-07-02`) TIDAK dibuat sama sekali** pada tahap ini.
- **Tidak ada scaling, encoding kategorikal, korelasi fitur-target, seleksi fitur berbasis performa, maupun pelatihan/tuning model** pada Tahap 2.
- **Tidak ada fitur cuaca** (sesuai arahan auditor) dan nilai pecahan sumber dibiarkan apa adanya tanpa pembulatan.
- **Catatan untuk Tahap 3:** kolom kategorikal `commodity` dan `province` disimpan sebagai string mentah (belum di-encode); encoding (mis. one-hot / target / categorical split) dan scaling fitur numerik akan diputuskan di Tahap 3 berdasarkan split `train` saja.
