"""Best-model selection logic.

Selection criterion is configurable via settings.selection_metric (default
MAPE because it's the most interpretable for business stakeholders).
Lower is better for all three supported metrics (MAPE / RMSE / MAE).
"""
from __future__ import annotations

import math

from app.core.config import get_settings


def pick_best(metrics: dict[str, dict[str, float]]) -> tuple[str, dict[str, float]]:
    """Return (winner_name, winner_metrics).

    metrics shape: { model_name: {"mape": .., "rmse": .., "mae": ..}, ... }
    Tiebreak ordering: primary metric, then RMSE, then MAE.
    """
    settings = get_settings()
    primary = settings.selection_metric.lower()

    def key(item):
        name, m = item
        return (
            m.get(primary, math.inf),
            m.get("rmse", math.inf),
            m.get("mae", math.inf),
        )

    valid = {k: v for k, v in metrics.items() if v and not any(math.isnan(x) or math.isinf(x) for x in v.values())}
    if not valid:
        # Fall back to whatever we got; better some answer than crash
        valid = metrics
    name, m = min(valid.items(), key=key)
    return name, m
