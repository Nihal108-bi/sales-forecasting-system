"""XGBoost forecaster with engineered lag features.

Uses the engineered features from app.ml.features. For multi-step forecasting
we use *recursive* prediction: at each future step we append the model's own
previous prediction as the new "lag_1" before computing the next step. This
is the standard tree-based forecasting strategy — direct multi-output is
also viable but recursive matches the assignment's lag-feature framing.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.core.config import get_settings
from app.core.logger import logger
from app.ml.features import FeatureSpec, build_features, get_feature_columns
from app.ml.models.base import BaseForecaster


class XGBoostModel(BaseForecaster):
    name = "xgboost"

    def __init__(
        self,
        n_estimators: int | None = None,
        max_depth: int | None = None,
        learning_rate: float | None = None,
        spec: FeatureSpec | None = None,
    ):
        s = get_settings()
        self.n_estimators = n_estimators or s.xgb_n_estimators
        self.max_depth = max_depth or s.xgb_max_depth
        self.learning_rate = learning_rate or s.xgb_learning_rate
        self.spec = spec or FeatureSpec()
        self.model: xgb.XGBRegressor | None = None
        self.feature_cols: list[str] | None = None
        self._history: pd.DataFrame | None = None  # full pre-feature long df
        self._freq: str = "W"

    def _train_matrix(self, train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        feat = build_features(train, self.spec, self._freq)
        feat = feat.dropna().reset_index(drop=True)
        cols = get_feature_columns(feat)
        return feat[cols], feat["sales"]

    def fit(self, train: pd.DataFrame) -> "XGBoostModel":
        train = train.sort_values("date").reset_index(drop=True)
        self._freq = pd.infer_freq(train["date"]) or "W"
        self._history = train[["date", "state", "sales"]].copy()

        X, y = self._train_matrix(train)
        self.feature_cols = list(X.columns)

        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X, y, verbose=False)
        return self

    def forecast(self, horizon: int, history: pd.DataFrame | None = None) -> np.ndarray:
        assert self.model is not None and self._history is not None
        hist = self._history.copy() if history is None else history.copy()

        preds = []
        offset = pd.tseries.frequencies.to_offset(self._freq or "W")
        for _ in range(horizon):
            next_date = hist["date"].iloc[-1] + offset
            new_row = pd.DataFrame(
                [{"date": next_date, "state": hist["state"].iloc[-1], "sales": np.nan}]
            )
            tmp = pd.concat([hist, new_row], ignore_index=True)
            feat = build_features(tmp, self.spec, self._freq)
            x_row = feat.iloc[[-1]][self.feature_cols].fillna(0.0)
            yhat = float(self.model.predict(x_row)[0])
            yhat = max(0.0, yhat)
            preds.append(yhat)
            hist = pd.concat(
                [hist, pd.DataFrame([{"date": next_date, "state": hist["state"].iloc[-1], "sales": yhat}])],
                ignore_index=True,
            )
        return np.array(preds)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_cols": self.feature_cols,
                "history": self._history,
                "spec": self.spec,
                "freq": self._freq,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "XGBoostModel":
        d = joblib.load(path)
        m = cls(spec=d["spec"])
        m.model = d["model"]
        m.feature_cols = d["feature_cols"]
        m._history = d["history"]
        m._freq = d["freq"]
        return m
