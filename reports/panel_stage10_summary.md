# Tahap 10 — Pipa Data Live PIHPS

## Arsitektur

`scripts/predict_live.py` → `src/panel_live.py` menarik historis 90 hari
untuk 60 deret dari API agregator tidak resmi milik pengembang
(`https://harga-pangan.fly.dev`, tanpa autentikasi, rate limit
120 request/menit/IP; sumber primer PIHPS Bank Indonesia, atribusi
dipertahankan) → panel long ter validasi (forward-fill masa lalu saja,
`is_observed` menandai hari survei) → sistem Tahap 9 (`calibrated_hard`)
→ `reports/stage10_live_predictions.csv`. Dashboard `app_live.py` membaca
artefak live berlabel LIVE, fallback demo Tahap 9 berlabel DEMO.
Cache respons mentah lokal gitignored di `data/processed/live_cache/`.

Fetcher menghormati rate limit (jeda 0,6 dtk antar-request), retry
terbatas dengan backoff termasuk `Retry-After`, dan timeout 30 dtk.

## Pemetaan varian komoditas (asumsi terdokumentasi)

Panel Kaggle memakai 10 komoditas generik; PIHPS menerbitkan 21 varian.
`cabai_rawit` = Cabai Rawit Merah (`com_16`) terkonfirmasi README UAS.
Sembilan lainnya usulan varian standar disetujui hanzu 2026-12-28:
beras `com_3` Medium I, gula pasir `com_21` Lokal, minyak goreng `com_17`
Curah, daging sapi `com_8` Kualitas 1, daging ayam `com_7`, telur ayam
`com_10`, bawang merah `com_11`, bawang putih `com_12`, cabai merah
`com_13` Besar (diganti dari Keriting `com_14` atas keputusan hanzu 2026-12-28; lihat catatan validasi level).

## Run live pertama (nyata)

- Basis data **2026-12-28** (API `tanggal_update` 2026-12-28T07:30:15Z)
  → target **2026-12-29**, model `calibrated_hard`.
- Gate aktif **27/60** (cabai merah 4, cabai rawit 4, daging ayam 4,
  telur ayam 4, bawang merah 3, gula pasir 3, bawang putih 2, daging sapi
  2, minyak goreng 1, beras 0). Peringatan dini **0** pada ambang 2%;
  kenaikan prediksi terbesar cabai rawit Jawa Timur +1,18%
  (Rp68.400 → Rp69.206, P(berubah) terkalibrasi 90%).
- Ini prediksi sungguhan dari data hari itu, bukan evaluasi akurasi.
  Evaluasi shadow periode baru belum berjalan; model belum dilatih ulang
  dengan data setelah 2025-07-02.

## Validasi level harga vs dataset Kaggle

Selisih median per komoditas, harga live 2026-12-28 vs nilai terakhir
dataset Kaggle Feb 2026 (`reports/stage10_level_validation.csv`):

| Komoditas | Median selisih | Rentang |
|---|---:|---:|
| bawang_merah | -10,93% | -14,24 s.d. -2,92 |
| bawang_putih | -2,23% | -10,36 s.d. +3,93 |
| beras | +8,66% | +3,63 s.d. +12,04 |
| cabai_merah | **+92,38%** | +71,76 s.d. +112,66 |
| cabai_rawit | +4,21% | -4,76 s.d. +11,87 |
| daging_ayam | -5,26% | -12,25 s.d. +0,96 |
| daging_sapi | +13,79% | +6,05 s.d. +20,03 |
| gula_pasir | +8,56% | +3,65 s.d. +12,17 |
| minyak_goreng | +0,59% | -6,74 s.d. +5,02 |
| telur_ayam | -8,90% | -11,55 s.d. -5,47 |

Pembacaan jujur: beda periode ±10 bulan, jadi selisih belasan persen
wajar sebagai pergerakan harga dan bukan bukti pemetaan salah/benar.
**Cabai merah +92,38%** (setelah ganti ke com_13; sebelumnya +98,64% dengan com_14) adalah pengecualian yang patut dicurigai beda
definisi varian (mis. dataset Kaggle mungkin memakai varian/agregat lain)
dan/atau lonjakan harga akhir tahun; hanzu memutuskan 2026-12-28 pemetaan cabai
merah diganti sementara ke Cabai Merah Besar `com_13` (Jawa Timur hari itu
Rp60.350 vs keriting Rp67.900) karena level dasarnya lebih dekat ke data
Kaggle; ini tetap asumsi belum terkonfirmasi, bukan bukti varian Kaggle
memang com_13, dan prediksi cabai merah live tetap dibaca dengan caveat
level ini. Prediksi/seed shadow memakai pemetaan com_13.

## Keterbatasan

- API agregator tidak resmi: endpoint internal PIHPS bisa berubah
  sewaktu-waktu; bukan produk resmi Bank Indonesia/Bapanas.
- Asumsi spasial Tahap 9 kini terpenuhi secara operasional (harga provinsi
  lain hari basis tersedia dari API yang sama), tetapi jam terbit dan
  kelengkapan survei harian tetap di luar kendali sistem.
- Belum ada shadow evaluation, retraining berkala, atau monitoring drift
  live. Output prototipe riset, bukan rekomendasi jual/beli publik.
- Render visual dashboard belum teruji (Streamlit tidak terpasang di venv
  eksperimen); logika mode live/demo terverifikasi lewat unit test mock
  dan py_compile.
