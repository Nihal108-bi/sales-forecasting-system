"""Train every model for every state, persist artifacts, print a summary table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running as `python scripts/train_all.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.logger import logger  # noqa: E402
from app.ml.data_loader import load_raw  # noqa: E402
from app.ml.trainer import train_all  # noqa: E402


def _format_metric(v):
    return f"{v:7.2f}" if v != float("inf") else "    inf"


def main() -> None:
    df = load_raw()
    results = train_all(df)

    print("\n" + "═" * 72)
    print(f"{'STATE':<22}{'WINNER':<12}{'MAPE %':>10}{'RMSE':>12}{'MAE':>12}")
    print("─" * 72)
    for r in results:
        m = r["winner_metrics"]
        print(
            f"{r['state']:<22}{r['winner']:<12}"
            f"{_format_metric(m['mape']):>10}"
            f"{_format_metric(m['rmse']):>12}"
            f"{_format_metric(m['mae']):>12}"
        )
    print("═" * 72)
    print(f"Trained {len(results)} states. Artifacts → ./artifacts/")


if __name__ == "__main__":
    main()
