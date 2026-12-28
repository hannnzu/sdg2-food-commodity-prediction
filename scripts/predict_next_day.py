"""CLI prediksi H+1 panel 10x6 (Tahap 9).

Contoh:
    # Demo dari data historis lokal terakhir -> reports/stage9_demo_predictions.csv
    python scripts/predict_next_day.py --demo

    # Prediksi dari direktori CSV mentah per komoditas
    python scripts/predict_next_day.py --input-dir data/raw/.../Cleaned_After_Imputation \
        --output prediksi.csv --model calibrated_hard

    # Prediksi dari panel long CSV (date,commodity,province,price[,is_observed])
    python scripts/predict_next_day.py --input-csv panel.csv --output prediksi.csv

Model dilatih otomatis bila artefak lokal belum ada (train+validation
observed s.d. 2025-07-02; periode test tidak dipakai training).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.panel_data import DEFAULT_RAW_DIR, DEFAULT_REPORTS_DIR
from src.panel_predict import (
    DEFAULT_MODEL_DIR,
    DEFAULT_WARNING_THRESHOLD_PCT,
    MODELS,
    PRIMARY_MODEL,
    load_panel_csv,
    load_raw_dir,
    load_system,
    predict_next_day,
    train_and_save_final,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prediksi harga H+1 panel 10x6 (60 deret).")
    p.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DIR,
                   help="Direktori CSV mentah per komoditas (dicari rekursif).")
    p.add_argument("--input-csv", type=Path, default=None,
                   help="Panel long CSV; bila diisi, mengabaikan --input-dir.")
    p.add_argument("--output", type=Path, default=None, help="Path CSV output prediksi.")
    p.add_argument("--model", choices=MODELS, default=PRIMARY_MODEL)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--warning-threshold-pct", type=float,
                   default=DEFAULT_WARNING_THRESHOLD_PCT,
                   help="Ambang kenaikan prediksi (%%) untuk peringatan dini.")
    p.add_argument("--demo", action="store_true",
                   help="Mode demo data historis lokal; output default "
                        "reports/stage9_demo_predictions.csv berlabel demo.")
    p.add_argument("--retrain", action="store_true",
                   help="Latih ulang model final sebelum prediksi.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.retrain or not (args.model_dir / "system.pkl").exists():
        print("Melatih model final Tahap 9 (train+validation observed s.d. 2025-07-02)...")
        system = train_and_save_final(model_dir=args.model_dir)
    else:
        system = load_system(args.model_dir)

    panel = load_panel_csv(args.input_csv) if args.input_csv else load_raw_dir(args.input_dir)
    pred = predict_next_day(
        system, panel, model=args.model,
        warning_threshold_pct=args.warning_threshold_pct,
    )
    base_date = str(panel["date"].max().date())
    pred["data_basis_date"] = base_date
    if args.demo:
        pred["note"] = (
            f"DEMO dari data historis terakhir ({base_date}); bukan prediksi live. "
            "Model dilatih train+validation observed s.d. 2025-07-02 (test tidak dipakai)."
        )
    output = args.output or (
        DEFAULT_REPORTS_DIR / "stage9_demo_predictions.csv" if args.demo
        else Path("prediksi_h1.csv")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output, index=False)
    print(
        f"Prediksi {len(pred)} deret | basis {base_date} -> target {pred['target_date'].iloc[0]} "
        f"| model {args.model} | gate aktif {int(pred['gate_active'].sum())}/60 "
        f"| peringatan dini {int(pred['early_warning'].sum())} | output {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
