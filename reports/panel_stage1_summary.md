# Ringkasan Tahap 1 — Panel Data 10x6 & Baseline Naif (Validation)

## 1. Reproducibility & Environment
- Perintah menjalankan ulang: `python scripts/build_panel_stage1.py`
- Python: `3.12.0`
- pandas: `2.2.2`
- NumPy: `2.4.6`

## 2. Konfirmasi Panel 10x6
- Jumlah deret komoditas-provinsi: **60** (ekspektasi: 60)
- Jumlah hari kalender kontinu per deret: **1504** (`2022-01-01` s.d. `2026-02-12`)
- Total baris panel: **90,240** (ekspektasi: 90,240)
- Rentang tanggal aktual panel: `2022-01-01` s.d. `2026-02-12`
- Path panel (gitignored): `data/processed/panel_10x6.csv`
- Split kronologis berbasis `target_date`:
  - Train: `2022-01-01` s.d. `2024-11-18`
  - Validation: `2024-11-19` s.d. `2025-07-02` (226 hari kalender)
  - Test: `2025-07-03` s.d. `2026-02-12` (**DIKUNCI / tidak dievaluasi**)

## 3. Ringkasan Baris Forward-Fill per Komoditas
| Komoditas | Baris Sumber | Observed / Deret | Ffill / Deret | Total Ffill (6 Prov) | Ffill (%) | Nilai Pecahan Sumber (6 Prov) |
|---|---:|---:|---:|---:|---:|---:|
| `beras` | 1415 | 1415 | 89 | 534 | 5.92% | 112 |
| `gula_pasir` | 1415 | 1415 | 89 | 534 | 5.92% | 98 |
| `minyak_goreng` | 1415 | 1415 | 89 | 534 | 5.92% | 113 |
| `daging_sapi` | 1415 | 1415 | 89 | 534 | 5.92% | 92 |
| `daging_ayam` | 1415 | 1415 | 89 | 534 | 5.92% | 115 |
| `telur_ayam` | 1415 | 1415 | 89 | 534 | 5.92% | 115 |
| `bawang_merah` | 1415 | 1415 | 89 | 534 | 5.92% | 115 |
| `bawang_putih` | 1415 | 1415 | 89 | 534 | 5.92% | 112 |
| `cabai_merah` | 1417 | 1417 | 87 | 522 | 5.78% | 127 |
| `cabai_rawit` | 1417 | 1417 | 87 | 522 | 5.78% | 127 |

## 4. Ringkasan Baseline Naif Validation (Versi `observed`)
- Median MAPE observed antar-60 deret: **0.3866%**
- Rentang MAPE observed antar-60 deret: **0.0096%** s.d. **3.1230%**
- Deret termudah (MAPE observed terendah): **`beras` — `DI Yogyakarta`** (MAPE `0.0096%`, MAE `Rp 1.38`)
- Deret tersulit (MAPE observed tertinggi): **`cabai_rawit` — `Banten`** (MAPE `3.1230%`, MAE `Rp 1,995.16`)

### Median MAPE Observed per Komoditas (Diurutkan Termudah -> Tersulit)
| Komoditas | Median MAPE (%) | Min MAPE (%) | Max MAPE (%) | Median MAE (Rp/kg) |
|---|---:|---:|---:|---:|
| `gula_pasir` | 0.0416% | 0.0166% | 0.0809% | 7.60 |
| `beras` | 0.0505% | 0.0096% | 0.0979% | 7.26 |
| `minyak_goreng` | 0.0759% | 0.0405% | 0.1180% | 14.75 |
| `daging_sapi` | 0.1345% | 0.0339% | 0.1962% | 183.53 |
| `bawang_putih` | 0.3221% | 0.1648% | 0.5936% | 128.46 |
| `telur_ayam` | 0.4237% | 0.3826% | 0.5842% | 118.09 |
| `daging_ayam` | 0.5095% | 0.3491% | 0.6155% | 176.75 |
| `bawang_merah` | 0.9083% | 0.8024% | 0.9914% | 411.64 |
| `cabai_merah` | 2.2677% | 1.8857% | 2.9679% | 1,041.72 |
| `cabai_rawit` | 2.3539% | 1.9631% | 3.1230% | 1,279.49 |

## 5. Caveat Kualitas Data (`Cleaned_After_Imputation`)
- Seluruh 10 file sumber berasal dari folder `Cleaned_After_Imputation` dan seluruhnya mengandung nilai pecahan (92 s.d. 127 entri pecahan per komoditas di 6 provinsi Jawa, total 1,126 entri pecahan). Hal ini mengindikasikan sebagian nilai di file sumber kemungkinan telah diimputasi sebelumnya oleh penyedia dataset dengan metode yang tidak terdokumentasi.
- Data sumber ini **tidak boleh diklaim sebagai data mentah murni**; nilai `is_observed = True` berarti tanggal tersebut tercatat di file `Cleaned_After_Imputation`, sedangkan `is_observed = False` menandai hari kalender tambahan hasil `reindex` + `forward-fill` internal.

## 6. Pernyataan Kepatuhan Tahap 1
- **Metrik test set TIDAK dihitung** dan data periode test (`2025-07-03` s.d. `2026-02-12`) tidak digunakan untuk keputusan apa pun.
- **Tidak ada model ML/DL yang dilatih**, tidak ada feature engineering, scaling, encoding, interpolasi, atau backfill pada tahap ini.
- **Anomali / catatan:** pada sebagian deret komoditas stabil (seperti `beras`, `gula_pasir`, `minyak_goreng`, `daging_sapi`), `pct_zero_change_observed` tinggi dan nilai pecahan sumber sudah muncul sebelum `forward-fill`. Perlakuan/validitas statistik terhadap nilai pecahan tersebut menunggu arahan auditor sebelum memasuki Tahap 2.
