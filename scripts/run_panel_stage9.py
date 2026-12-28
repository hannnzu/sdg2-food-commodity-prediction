"""Jalankan Tahap 9: latih sistem final, demo prediksi, simulasi monitoring.

Menghasilkan:
- data/processed/models_stage9/ (artefak lokal gitignored, tidak di-commit)
- reports/stage9_demo_predictions.csv (berlabel demo data historis)
- reports/stage9_monitoring.csv (simulasi walk-forward historis)
- reports/stage9_config.json
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.panel_predict import run_stage9


def main() -> int:
    result = run_stage9()
    demo = result["demo"]
    monitoring = result["monitoring"]
    print(
        f"Tahap 9 selesai | demo basis {demo['data_basis_date'].iloc[0]} "
        f"-> {demo['target_date'].iloc[0]} | gate aktif "
        f"{int(demo['gate_active'].sum())}/60 | peringatan dini "
        f"{int(demo['early_warning'].sum())}"
    )
    for model, grp in monitoring.groupby("model"):
        print(
            f"Monitoring {model}: drift flag {int(grp['drift_flag'].sum())}/60 deret, "
            f"median improvement {grp['improvement_pct'].median():+.2f}%"
        )
    print(f"Artefak: {result['demo_path']}, {result['monitoring_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
