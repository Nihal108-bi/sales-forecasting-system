"""Per-state model registry — persistence layer.

Layout on disk:

    artifacts/
      <state>/
        sarima.pkl
        prophet.pkl
        xgboost.pkl
        lstm.pkl              (sentinel; real artifacts: .keras / .meta.json / .scaler.npz)
        metrics.json          all metric values per model
        winner.json           {"model": "...", "metrics": {...}}
        history.parquet       last N weeks of training data (for incremental forecasting)

Model classes are imported lazily so the system still boots even when an
optional dependency (prophet, tensorflow) is missing.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from app.core.config import get_settings
from app.ml.models.base import BaseForecaster


_SAFE = re.compile(r"[^A-Za-z0-9_-]+")
_VALID_NAMES = {"sarima", "prophet", "xgboost", "lstm"}


def _model_class(name: str) -> type[BaseForecaster]:
    """Lazy import a concrete model class by name."""
    if name == "sarima":
        from app.ml.models.arima_model import SARIMAModel
        return SARIMAModel
    if name == "prophet":
        from app.ml.models.prophet_model import ProphetModel
        return ProphetModel
    if name == "xgboost":
        from app.ml.models.xgboost_model import XGBoostModel
        return XGBoostModel
    if name == "lstm":
        from app.ml.models.lstm_model import LSTMModel
        return LSTMModel
    raise ValueError(f"Unknown model: {name}")


def safe_state_name(state: str) -> str:
    """Filesystem-safe representation of a state name."""
    return _SAFE.sub("_", state.strip())


def state_dir(state: str) -> Path:
    return get_settings().artifacts_dir / safe_state_name(state)


def save_model(state: str, model: BaseForecaster) -> Path:
    d = state_dir(state)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{model.name}.pkl"
    model.save(path)
    return path


def load_model(state: str, name: str) -> BaseForecaster:
    cls = _model_class(name)
    path = state_dir(state) / f"{name}.pkl"
    return cls.load(path)


def write_metrics(state: str, metrics: dict[str, dict[str, float]]) -> None:
    p = state_dir(state) / "metrics.json"
    p.write_text(json.dumps(metrics, indent=2))


def read_metrics(state: str) -> dict[str, dict[str, float]]:
    p = state_dir(state) / "metrics.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def write_winner(state: str, model_name: str, metrics: dict[str, float]) -> None:
    p = state_dir(state) / "winner.json"
    p.write_text(json.dumps({"model": model_name, "metrics": metrics}, indent=2))


def read_winner(state: str) -> dict | None:
    p = state_dir(state) / "winner.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def write_history(state: str, df: pd.DataFrame) -> None:
    p = state_dir(state) / "history.pkl"
    import joblib
    joblib.dump(df.copy(), p)


def read_history(state: str) -> pd.DataFrame | None:
    p = state_dir(state) / "history.pkl"
    if not p.exists():
        return None
    import joblib
    return joblib.load(p)


def list_trained_states() -> list[str]:
    artifacts = get_settings().artifacts_dir
    if not artifacts.exists():
        return []
    out = []
    for d in sorted(artifacts.iterdir()):
        if d.is_dir() and (d / "winner.json").exists():
            out.append(d.name)
    return out
