"""LSTM forecaster (Keras / TensorFlow).

We frame the problem as sequence-to-one regression:
   X: window of `seq_len` past sales values  (+ calendar features for context)
   y: next-step sales

For multi-step forecasting we predict recursively. Scaling is fit on train
only — the same MinMax scaler is persisted alongside the model.

Falls back to a graceful import-error message if TensorFlow isn't installed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.logger import logger
from app.ml.models.base import BaseForecaster


# Lazy TF import so the rest of the module loads even if TF is missing.
try:
    import tensorflow as tf  # noqa: F401
    from tensorflow.keras import layers, Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler

    _TF_AVAILABLE = True
except Exception as e:  # pragma: no cover
    _TF_AVAILABLE = False
    _TF_IMPORT_ERROR = str(e)


def _make_sequences(values: np.ndarray, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i - seq_len : i])
        y.append(values[i])
    return np.array(X), np.array(y)


class LSTMModel(BaseForecaster):
    name = "lstm"

    def __init__(
        self,
        seq_len: int | None = None,
        units: int | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
    ):
        s = get_settings()
        self.seq_len = seq_len or s.lstm_seq_len
        self.units = units or s.lstm_units
        self.epochs = epochs or s.lstm_epochs
        self.batch_size = batch_size or s.lstm_batch_size

        self.model = None
        self.scaler = None
        self._history_values: np.ndarray | None = None  # scaled values

    def _build(self) -> "Sequential":
        m = Sequential([
            layers.Input(shape=(self.seq_len, 1)),
            layers.LSTM(self.units, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(self.units // 2),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ])
        m.compile(optimizer="adam", loss="mse")
        return m

    def fit(self, train: pd.DataFrame) -> "LSTMModel":
        if not _TF_AVAILABLE:
            raise RuntimeError(
                f"TensorFlow not available: {_TF_IMPORT_ERROR}. "
                "Install with `pip install tensorflow-cpu`."
            )

        s = train.sort_values("date")["sales"].astype(float).values.reshape(-1, 1)
        if len(s) < self.seq_len + 4:
            raise ValueError(
                f"Need at least seq_len+4={self.seq_len + 4} points to train LSTM, got {len(s)}"
            )

        self.scaler = MinMaxScaler()
        s_scaled = self.scaler.fit_transform(s).flatten()
        self._history_values = s_scaled.copy()

        X, y = _make_sequences(s_scaled, self.seq_len)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        self.model = self._build()
        self.model.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            validation_split=0.1 if len(X) > 20 else 0.0,
            callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
        )
        return self

    def forecast(self, horizon: int, history: pd.DataFrame | None = None) -> np.ndarray:
        assert self.model is not None and self.scaler is not None
        seq = self._history_values[-self.seq_len :].copy()
        preds_scaled = []
        for _ in range(horizon):
            x = seq[-self.seq_len :].reshape(1, self.seq_len, 1)
            yhat = float(self.model.predict(x, verbose=0).flatten()[0])
            preds_scaled.append(yhat)
            seq = np.append(seq, yhat)
        preds = self.scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
        return np.clip(preds, 0, None)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keras model goes to .keras file alongside the metadata pickle
        keras_path = path.with_suffix(".keras")
        meta_path = path.with_suffix(".meta.json")
        scaler_path = path.with_suffix(".scaler.npz")

        self.model.save(keras_path)
        np.savez(
            scaler_path,
            scale=self.scaler.scale_,
            min_=self.scaler.min_,
            data_min=self.scaler.data_min_,
            data_max=self.scaler.data_max_,
            history=self._history_values,
        )
        meta_path.write_text(
            json.dumps(
                {
                    "seq_len": self.seq_len,
                    "units": self.units,
                    "epochs": self.epochs,
                    "batch_size": self.batch_size,
                }
            )
        )
        # touch the canonical path so callers see a single file at `path`
        path.write_text("ok")

    @classmethod
    def load(cls, path: Path) -> "LSTMModel":
        if not _TF_AVAILABLE:
            raise RuntimeError("TensorFlow not available")
        path = Path(path)
        keras_path = path.with_suffix(".keras")
        meta_path = path.with_suffix(".meta.json")
        scaler_path = path.with_suffix(".scaler.npz")

        meta = json.loads(meta_path.read_text())
        m = cls(**meta)
        m.model = tf.keras.models.load_model(keras_path)

        npz = np.load(scaler_path)
        sc = MinMaxScaler()
        sc.scale_ = npz["scale"]
        sc.min_ = npz["min_"]
        sc.data_min_ = npz["data_min"]
        sc.data_max_ = npz["data_max"]
        sc.data_range_ = sc.data_max_ - sc.data_min_
        sc.n_features_in_ = 1
        m.scaler = sc
        m._history_values = npz["history"]
        return m
