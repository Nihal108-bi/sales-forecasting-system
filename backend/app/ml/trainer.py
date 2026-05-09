"""Training orchestrator.

For each state we:
  1. Run rolling-origin CV → average MAPE/RMSE/MAE per model
  2. Refit the chosen winner on full history → persist artifacts
  3. Persist metrics + winner.json + history.parquet

Models are imported lazily so a missing optional dependency (e.g. tensorflow,
prophet) results in that model being skipped rather than the whole pipeline
crashing — important in production where the runtime environment may differ
from the training environment.
"""
from __future__ import annotations

import math
import traceback

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.logger import logger
from app.ml import registry
from app.ml.evaluator import all_metrics
from app.ml.features import rolling_origin_splits
from app.ml.preprocessing import preprocess
from app.ml.selector import pick_best


# Build factories with lazy imports — each entry is (name, builder fn)
def _factories():
    factories = {}

    try:
        from app.ml.models.arima_model import SARIMAModel
        factories["sarima"] = lambda: SARIMAModel()
    except Exception as e:
        logger.warning(f"SARIMA unavailable: {e}")

    try:
        from app.ml.models.prophet_model import ProphetModel
        factories["prophet"] = lambda: ProphetModel(country_holidays=get_settings().holiday_country)
    except Exception as e:
        logger.warning(f"Prophet unavailable: {e}")

    try:
        from app.ml.models.xgboost_model import XGBoostModel
        factories["xgboost"] = lambda: XGBoostModel()
    except Exception as e:
        logger.warning(f"XGBoost unavailable: {e}")

    try:
        from app.ml.models.lstm_model import LSTMModel
        factories["lstm"] = lambda: LSTMModel()
    except Exception as e:
        logger.warning(f"LSTM unavailable: {e}")

    return factories


def _avg_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {"mape": math.inf, "rmse": math.inf, "mae": math.inf}
    return {
        k: float(np.mean([r[k] for r in rows if not math.isnan(r[k]) and not math.isinf(r[k])] or [math.inf]))
        for k in ("mape", "rmse", "mae")
    }


def _cv_one_model(
    factory,
    state_df: pd.DataFrame,
    horizon: int,
    n_splits: int,
) -> dict[str, float]:
    fold_metrics = []
    for k, (train, val) in enumerate(rolling_origin_splits(state_df, n_splits=n_splits, horizon=horizon)):
        try:
            model = factory()
            model.fit(train)
            pred = model.forecast(horizon=horizon)
            true = val["sales"].values
            fold_metrics.append(all_metrics(true, pred))
        except Exception as e:
            logger.warning(f"  fold {k}: failed → {e}")
    return _avg_metrics(fold_metrics)


def train_one_state(
    state: str,
    state_df: pd.DataFrame,
    horizon: int,
    n_splits: int,
    factories: dict | None = None,
) -> dict:
    factories = factories or _factories()
    if not factories:
        raise RuntimeError("No model factories available — no models can be trained")

    logger.info(f"━━━ Training {state} (n={len(state_df)}) — models: {list(factories)} ━━━")

    metrics_by_model: dict[str, dict[str, float]] = {}
    for name, factory in factories.items():
        try:
            m = _cv_one_model(factory, state_df, horizon, n_splits)
            metrics_by_model[name] = m
            logger.info(f"  {name:8s} → MAPE={m['mape']:6.2f}%  RMSE={m['rmse']:.3e}")
        except Exception as e:
            logger.error(f"  {name} crashed: {e}\n{traceback.format_exc()}")
            metrics_by_model[name] = {"mape": math.inf, "rmse": math.inf, "mae": math.inf}

    winner_name, winner_metrics = pick_best(metrics_by_model)
    logger.info(f"  → winner: {winner_name} (MAPE={winner_metrics.get('mape', float('inf')):.2f}%)")

    # Refit winner on full data and persist
    final_model = factories[winner_name]()
    final_model.fit(state_df)
    registry.save_model(state, final_model)
    registry.write_metrics(state, metrics_by_model)
    registry.write_winner(state, winner_name, winner_metrics)
    registry.write_history(state, state_df)

    return {
        "state": state,
        "winner": winner_name,
        "metrics": metrics_by_model,
        "winner_metrics": winner_metrics,
    }


def train_all(df: pd.DataFrame, horizon: int | None = None, n_splits: int | None = None) -> list[dict]:
    settings = get_settings()
    horizon = horizon or settings.default_horizon_weeks
    n_splits = n_splits or settings.cv_n_splits

    df_clean = preprocess(df, freq=settings.freq)
    factories = _factories()

    results = []
    for state, g in df_clean.groupby("state"):
        try:
            res = train_one_state(state, g.reset_index(drop=True), horizon, n_splits, factories)
            results.append(res)
        except Exception as e:
            logger.error(f"State {state} failed: {e}\n{traceback.format_exc()}")
    return results
