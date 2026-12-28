"""CLI Tahap 10: pipa data live PIHPS -> prediksi H+1 panel 10x6.

Menarik historis 90 hari dari API agregator milik hanzu
(https://harga-pangan.fly.dev, sumber primer PIHPS Bank Indonesia),
membangun panel 60 deret, lalu memprediksi H+1 dengan sistem Tahap 9.

    python scripts/predict_live.py
    python scripts/predict_live.py --model weighted_hard --output prediksi_live.csv

Model dilatih otomatis bila artefak lokal belum ada (train+validation
observed s.d. 2025-07-02; periode test tidak dipakai training). Output
default reports/stage10_live_predictions.csv dengan atribusi sumber dan
disclaimer. Cache respons API mentah disimpan gitignored di
data/processed/live_cache/ dan tidak di-commit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.panel_data import DEFAULT_RAW_DIR, DEFAULT_REPORTS_DIR
from src.panel_live import API_BASE_URL, DISCLAIMER_SHORT, SOURCE_ATTRIBUTION, fetch_live_panel
from src.panel_predict import (
    DEFAULT_MODEL_DIR,
    DEFAULT_WARNING_THRESHOLD_PCT,
    MODELS,
    PRIMARY_MODEL,
    load_raw_dir,
    load_system,
    predict_next_day,
    train_and_save_final,
)


def level_validation(panel_live, raw_dir: Path = DEFAULT_RAW_DIR):
    """Median % gap: latest live price vs last Kaggle dataset value per series.

    Different periods (live today vs Feb 2026) and possibly different PIHPS
    variant definitions, so this is a sanity check on price levels, not
    proof the commodity mapping is right or wrong.
    """
    import pandas as pd

    kaggle = load_raw_dir(raw_dir)
    kaggle_last = (
        kaggle.sort_values("date").groupby(["commodity", "province"]).tail(1)
        [["commodity", "province", "date", "price"]]
        .rename(columns={"date": "kaggle_date", "price": "kaggle_price"})
    )
    live_last = (
        panel_live.sort_values("date").groupby(["commodity", "province"]).tail(1)
        [["commodity", "province", "date", "price"]]
        .rename(columns={"date": "live_date", "price": "live_price"})
    )
    merged = live_last.merge(kaggle_last, on=["commodity", "province"], how="inner")
    merged["gap_pct"] = (merged["live_price"] - merged["kaggle_price"]) / merged["kaggle_price"] * 100.0
    summary = (
        merged.groupby("commodity")["gap_pct"]
        .agg(["median", "min", "max"]).round(2).reset_index()
        .rename(columns={"median": "median_gap_pct", "min": "min_gap_pct", "max": "max_gap_pct"})
    )
    return merged, summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prediksi H+1 live panel 10x6 dari API PIHPS.")
    p.add_argument("--base-url", default=API_BASE_URL)
    p.add_argument("--days", type=int, default=90, help="Hari riwayat diminta (maks API 90).")
    p.add_argument("--output", type=Path,
                   default=DEFAULT_REPORTS_DIR / "stage10_live_predictions.csv")
    p.add_argument("--model", choices=MODELS, default=PRIMARY_MODEL)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--warning-threshold-pct", type=float,
                   default=DEFAULT_WARNING_THRESHOLD_PCT)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--skip-level-validation", action="store_true",
                   help="Lewati perbandingan level harga vs dataset Kaggle lokal.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.retrain or not (args.model_dir / "system.pkl").exists():
        print("Melatih model final Tahap 9 (train+validation observed s.d. 2025-07-02)...")
        system = train_and_save_final(model_dir=args.model_dir)
    else:
        system = load_system(args.model_dir)

    print(f"Menarik historis {args.days} hari x 60 deret dari {args.base_url} ...")
    panel, meta = fetch_live_panel(base_url=args.base_url, days=args.days)
    pred = predict_next_day(
        system, panel, model=args.model,
        warning_threshold_pct=args.warning_threshold_pct,
    )
    pred["data_basis_date"] = meta["basis_date"]
    pred["sumber"] = SOURCE_ATTRIBUTION
    pred["disclaimer"] = DISCLAIMER_SHORT
    pred["note"] = (
        f"LIVE basis {meta['basis_date']} -> target {pred['target_date'].iloc[0]}; "
        f"API update {meta['tanggal_update_api']}. Pemetaan varian komoditas adalah "
        "asumsi terdokumentasi (lihat src/panel_live.py). Model dilatih "
        "train+validation observed s.d. 2025-07-02 (test tidak dipakai); "
        "evaluasi shadow periode baru belum berjalan."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output, index=False)
    print(
        f"Prediksi LIVE {len(pred)} deret | basis {meta['basis_date']} -> "
        f"target {pred['target_date'].iloc[0]} | model {args.model} | "
        f"gate aktif {int(pred['gate_active'].sum())}/60 | "
        f"peringatan dini {int(pred['early_warning'].sum())} | output {args.output}"
    )
    warnings = pred.loc[pred["early_warning"]].sort_values("pred_change_pct", ascending=False)
    for row in warnings.itertuples(index=False):
        print(f"  PERINGATAN {row.commodity}-{row.province}: "
              f"Rp{row.price_t:,.0f} -> Rp{row.pred_price:,.0f} ({row.pred_change_pct:+.2f}%)")
    if not args.skip_level_validation:
        try:
            _, summary = level_validation(panel)
            print("Validasi level vs dataset Kaggle (Feb 2026, beda periode/varian):")
            print(summary.to_string(index=False))
            summary.to_csv(DEFAULT_REPORTS_DIR / "stage10_level_validation.csv", index=False)
        except Exception as exc:  # level check must not block live prediction
            print(f"Validasi level dilewati: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
