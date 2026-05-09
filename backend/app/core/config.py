"""Application configuration via pydantic-settings.

All paths are resolved relative to the backend root so the app behaves
identically regardless of where uvicorn is launched from.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "State Sales Forecasting API"
    version: str = "1.0.0"
    log_level: str = "INFO"

    # Paths
    data_dir: Path = BACKEND_ROOT / "data"
    raw_data_dir: Path = BACKEND_ROOT / "data" / "raw"
    processed_data_dir: Path = BACKEND_ROOT / "data" / "processed"
    artifacts_dir: Path = BACKEND_ROOT / "artifacts"

    # Data schema
    date_col: str = "date"
    state_col: str = "state"
    target_col: str = "sales"
    freq: str = "W"

    # Modeling
    default_horizon_weeks: int = 8
    cv_n_splits: int = 2
    holiday_country: str = "US"

    # XGBoost
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05

    # LSTM
    lstm_seq_len: int = 12
    lstm_units: int = 64
    lstm_epochs: int = 30
    lstm_batch_size: int = 16

    # Selection
    selection_metric: str = "mape"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.raw_data_dir, self.processed_data_dir, self.artifacts_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
