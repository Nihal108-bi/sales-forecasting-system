"""Forecast service. The API calls into this layer; this layer talks to the registry."""
from __future__ import annotations

from datetime import timedelta
import math
import pandas as pd

from app.core.config import get_settings
from app.core.logger import logger
from app.ml import registry


class StateNotFoundError(Exception):
    """Raised when a forecast is requested for a state that hasn't been trained."""


def list_states() -> list[str]:
    return registry.list_trained_states()


def _is_finite_metrics(m: dict) -> bool:
    """A model only counts as 'trained' if all its metrics are finite numbers."""
    if not m:
        return False
    return all(
        isinstance(v, (int, float)) and math.isfinite(v)
        for v in m.values()
    )


def get_models_for_state(state: str) -> dict:
    state_safe = registry.safe_state_name(state)
    if state_safe not in registry.list_trained_states():
        raise StateNotFoundError(state)
    metrics = registry.read_metrics(state_safe) or {}
    # Drop any model whose metrics contain inf/nan (failed to train)
    metrics = {name: m for name, m in metrics.items() if _is_finite_metrics(m)}
    winner = registry.read_winner(state_safe)
    return {"state": state, "metrics": metrics, "winner": winner}


def forecast(state: str, horizon_weeks: int) -> dict:
    state_safe = registry.safe_state_name(state)
    if state_safe not in registry.list_trained_states():
        raise StateNotFoundError(state)

    winner = registry.read_winner(state_safe)
    if not winner:
        raise StateNotFoundError(state)

    model_name = winner["model"]
    logger.info(f"Forecasting {horizon_weeks}w for {state} using {model_name}")

    model = registry.load_model(state_safe, model_name)
    history = registry.read_history(state_safe)

    yhat = model.forecast(horizon=horizon_weeks, history=history)

    last_date = pd.to_datetime(history["date"].max())
    settings = get_settings()
    if settings.freq.upper().startswith("W"):
        step = timedelta(weeks=1)
    else:
        step = timedelta(days=1)

    forecast_dates = [last_date + (i + 1) * step for i in range(horizon_weeks)]

    return {
        "state": state,
        "horizon_weeks": horizon_weeks,
        "model": model_name,
        "winner_metrics": winner["metrics"],
        "forecast": [
            {"date": d.strftime("%Y-%m-%d"), "yhat": float(round(v, 2))}
            for d, v in zip(forecast_dates, yhat)
        ],
        "history_tail": [
            {"date": pd.to_datetime(d).strftime("%Y-%m-%d"), "y": float(round(v, 2))}
            for d, v in history.tail(26)[["date", "sales"]].itertuples(index=False)
        ],
    }
