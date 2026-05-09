"""SARIMA forecaster using statsmodels.

We fit a seasonal ARIMA with a small grid search over (p,d,q) × (P,D,Q,s).
For weekly retail sales, s=52 is canonical. We fall back gracefully to
non-seasonal ARIMA if there's not enough history for a full seasonal cycle.
"""
from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from app.core.logger import logger
from app.ml.models.base import BaseForecaster


warnings.filterwarnings("ignore")


class SARIMAModel(BaseForecaster):
    name = "sarima"

    def __init__(self, seasonal_period: int = 52):
        self.seasonal_period = seasonal_period
        self.order: tuple[int, int, int] | None = None
        self.seasonal_order: tuple[int, int, int, int] | None = None
        self.fitted = None  # SARIMAX results
        self._last_date: pd.Timestamp | None = None
        self._freq: str | None = None

    def _grid_search(self, y: pd.Series) -> tuple[tuple, tuple]:
        """Tiny grid search ranked by AIC. Kept small for runtime."""
        p_grid = d_grid = q_grid = range(0, 2)
        seasonal_ok = len(y) >= 2 * self.seasonal_period
        if seasonal_ok:
            P_grid = D_grid = Q_grid = range(0, 2)
        else:
            P_grid = D_grid = Q_grid = [0]

        best_aic = np.inf
        best = ((1, 1, 1), (0, 0, 0, self.seasonal_period))
        for p, d, q in itertools.product(p_grid, d_grid, q_grid):
            for P, D, Q in itertools.product(P_grid, D_grid, Q_grid):
                try:
                    m = SARIMAX(
                        y,
                        order=(p, d, q),
                        seasonal_order=(P, D, Q, self.seasonal_period if seasonal_ok else 0),
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = m.fit(disp=False, maxiter=50)
                    if res.aic < best_aic:
                        best_aic = res.aic
                        best = ((p, d, q), (P, D, Q, self.seasonal_period if seasonal_ok else 0))
                except Exception:
                    continue
        return best

    def fit(self, train: pd.DataFrame) -> "SARIMAModel":
        s = train.set_index("date")["sales"].astype(float).sort_index()
        self._freq = pd.infer_freq(s.index) or "W"
        self._last_date = s.index[-1]

        order, seasonal_order = self._grid_search(s)
        self.order = order
        self.seasonal_order = seasonal_order
        logger.info(f"SARIMA chose order={order}, seasonal_order={seasonal_order}")

        model = SARIMAX(
            s,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted = model.fit(disp=False, maxiter=200)
        return self

    def forecast(self, horizon: int, history: pd.DataFrame | None = None) -> np.ndarray:
        assert self.fitted is not None, "Model is not fitted"
        fc = self.fitted.forecast(steps=horizon)
        return np.clip(np.asarray(fc), 0, None)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "order": self.order,
                "seasonal_order": self.seasonal_order,
                "seasonal_period": self.seasonal_period,
                "fitted": self.fitted,
                "last_date": self._last_date,
                "freq": self._freq,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "SARIMAModel":
        d = joblib.load(path)
        m = cls(seasonal_period=d["seasonal_period"])
        m.order = d["order"]
        m.seasonal_order = d["seasonal_order"]
        m.fitted = d["fitted"]
        m._last_date = d["last_date"]
        m._freq = d["freq"]
        return m
