# Shadow Evaluation — Periode Baru (Live)

Prediksi H+1 `calibrated_hard` dicatat append-only sebelum aktualnya
diketahui, lalu dievaluasi terhadap harga teramati dari API agregator
PIHPS. Model dilatih hanya s.d. **2025-07-02** (train+validation
observed; test tidak dipakai training). Pemetaan varian komoditas
adalah asumsi terdokumentasi di `src/panel_live.py`; **cabai merah**
menunjukkan selisih level besar vs dataset Kaggle sehingga hasil
shadow komoditas itu dibaca dengan caveat tersebut. Sumber primer:
PIHPS Bank Indonesia (via agregator tidak resmi harga-pangan.fly.dev). Prototipe riset, bukan rekomendasi jual/beli.

- Prediksi tercatat: **60 baris**, basis 2026-12-28 s.d. 2026-12-28, target terakhir 2026-12-29.
- Hari terevaluasi: **0** (aktual tanggal target belum teramati).

Ringkasan akurasi muncul setelah aktual pertama masuk.
