"""Prophet forecaster (Meta's Facebook Prophet).

Prophet handles trend + multiple seasonalities + holidays out of the box,
which is exactly what the assignment asks for. We add Indian holidays
explicitly via `add_country_holidays`.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet

from app.ml.models.base import BaseForecaster


# Quiet prophet's noisy stdout
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


class ProphetModel(BaseForecaster):
    name = "prophet"

    def __init__(self, country_holidays: str = "IN"):
        self.country_holidays = country_holidays
        self.model: Prophet | None = None
        self._freq: str | None = None
        self._last_date: pd.Timestamp | None = None

    def fit(self, train: pd.DataFrame) -> "ProphetModel":
        df = train[["date", "sales"]].rename(columns={"date": "ds", "sales": "y"})
        df = df.sort_values("ds").reset_index(drop=True)
        self._freq = pd.infer_freq(df["ds"]) or "W"
        self._last_date = df["ds"].iloc[-1]

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            interval_width=0.9,
        )
        try:
            self.model.add_country_holidays(country_name=self.country_holidays)
        except Exception:
            pass
        self.model.fit(df)
        return self

    def forecast(self, horizon: int, history: pd.DataFrame | None = None) -> np.ndarray:
        assert self.model is not None, "Model is not fitted"
        future = self.model.make_future_dataframe(periods=horizon, freq=self._freq or "W")
        fc = self.model.predict(future).tail(horizon)["yhat"].values
        return np.clip(fc, 0, None)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "country_holidays": self.country_holidays,
                "freq": self._freq,
                "last_date": self._last_date,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "ProphetModel":
        d = joblib.load(path)
        m = cls(country_holidays=d["country_holidays"])
        m.model = d["model"]
        m._freq = d["freq"]
        m._last_date = d["last_date"]
        return m
