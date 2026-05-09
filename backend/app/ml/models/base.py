"""Common interface every model must implement.

Every concrete model takes a single state's time series and produces a
forecast for `horizon` steps ahead. Persistence uses joblib (sklearn-style)
where possible; LSTM and Prophet override save/load with model-specific code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> "BaseForecaster":
        """Fit on a long DataFrame for a single state, columns include
        at least [date, sales] plus engineered features (for tree/DL)."""

    @abstractmethod
    def forecast(self, horizon: int, history: pd.DataFrame | None = None) -> np.ndarray:
        """Return a 1-D numpy array of length `horizon` with predicted sales."""

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "BaseForecaster": ...
