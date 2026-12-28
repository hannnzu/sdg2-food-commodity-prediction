"""CLI shadow evaluation harian panel 10x6 (aman untuk cron agent).

    python scripts/shadow_eval.py

Alur idempoten:
1. Seed ledger dari prediksi live Tahap 10 bila ada.
2. Fetch historis 90 hari x 60 deret dari API agregator PIHPS
   (https://harga-pangan.fly.dev; rate limit dihormati panel_live).
3. Prediksi H+1 calibrated_hard, append-only ke
   reports/shadow_predictions.csv (kunci basis/target/komoditas/provinsi;
   run ulang hari yang sama tidak menduplikasi).
4. Evaluasi prediksi lama yang aktualnya kini teramati, append-only ke
   reports/shadow_evaluations.csv.
5. Perbarui reports/shadow_summary.md dan cetak ringkasan singkat.

Fetch gagal total -> exit code 2 dan data lama tidak disentuh. Model
dilatih otomatis bila artefak Tahap 9 belum ada (train+validation
observed s.d. 2025-07-02).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.panel_live import API_BASE_URL, fetch_live_panel
from src.panel_predict import (
    DEFAULT_MODEL_DIR,
    PRIMARY_MODEL,
    load_system,
    predict_next_day,
    train_and_save_final,
)
from src.panel_shadow import (
    DEFAULT_EVALUATIONS_PATH,
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_SUMMARY_PATH,
    append_evaluations,
    append_predictions,
    evaluate_predictions,
    load_evaluations,
    load_predictions,
    seed_from_stage10,
    write_summary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Shadow evaluation harian panel 10x6.")
    p.add_argument("--base-url", default=API_BASE_URL)
    p.add_argument("--days", type=int, default=90, help="Hari riwayat diminta (maks API 90).")
    p.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    p.add_argument("--evaluations", type=Path, default=DEFAULT_EVALUATIONS_PATH)
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seeded = seed_from_stage10(args.predictions)
    if seeded:
        print(f"Seed Tahap 10: {seeded} baris prediksi masuk ledger.")

    try:
        panel, meta = fetch_live_panel(base_url=args.base_url, days=args.days)
    except Exception as exc:
        print(f"Fetch live gagal total, data lama tidak disentuh: {exc}", file=sys.stderr)
        return 2

    if not (args.model_dir / "system.pkl").exists():
        print("Melatih model final Tahap 9 (train+validation observed s.d. 2025-07-02)...")
        system = train_and_save_final(model_dir=args.model_dir)
    else:
        system = load_system(args.model_dir)

    pred = predict_next_day(system, panel, model=PRIMARY_MODEL)
    added_pred = append_predictions(args.predictions, pred)

    predictions = load_predictions(args.predictions)
    new_evals = evaluate_predictions(predictions, panel)
    added_eval = append_evaluations(args.evaluations, new_evals)
    evaluations = load_evaluations(args.evaluations)
    write_summary(predictions, evaluations, args.summary)

    basis = meta["basis_date"]
    target = str(pred["target_date"].iloc[0])
    print(
        f"Shadow eval | basis {basis} -> target {target} | "
        f"prediksi baru {added_pred} (total {len(predictions)}) | "
        f"evaluasi baru {added_eval} (total {len(evaluations)}, "
        f"{evaluations['target_date'].nunique() if len(evaluations) else 0} hari) | "
        f"gate aktif {int(pred['gate_active'].sum())}/60 | "
        f"ringkasan {args.summary}"
    )
    if len(evaluations):
        mae_model = evaluations["abs_error_model"].mean()
        mae_naive = evaluations["abs_error_naive"].mean()
        imp = (mae_naive - mae_model) / mae_naive * 100.0 if mae_naive > 0 else float("nan")
        print(
            f"  Akurasi shadow sejauh ini: improvement MAE {imp:+.2f}% vs naif | "
            f"coverage 80% {evaluations['hit_80'].mean() * 100:.1f}% | "
            f"90% {evaluations['hit_90'].mean() * 100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
