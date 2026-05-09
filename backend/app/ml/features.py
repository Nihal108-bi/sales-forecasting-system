"""Feature engineering for tree-based and DL models.

Critical assignment requirement. We engineer:

  Lag features   : sales lagged by 1, 2, 4, 8 (weeks). For weekly data the
                   "t-7" / "t-30" lags translate into 1-week and ~4-week lags.
                   We expose configurable lags so daily data also works.
  Rolling stats  : rolling mean & std at windows of 4 and 12 weeks
  Calendar       : dayofweek, month, quarter, weekofyear, is_weekend,
                   is_month_start, is_month_end
  Holiday flag   : India national holidays via the `holidays` package

LEAKAGE GUARANTEE
=================
All rolling and lag operations use `.shift(1)` BEFORE aggregation, so the
feature for time t never sees y_t. Scalers are fit on train splits only.
"""
from __future__ import annotations

from dataclasses import dataclass

import holidays
import numpy as np
import pandas as pd

from app.core.config import get_settings


@dataclass
class FeatureSpec:
    lags: tuple[int, ...] = (1, 2, 4, 8)            # weeks
    roll_windows: tuple[int, ...] = (4, 12)         # weeks
    daily_lags: tuple[int, ...] = (1, 7, 14, 30)    # days, used if freq=='D'
    daily_roll_windows: tuple[int, ...] = (7, 30)


def _calendar_features(df: pd.DataFrame, country: str) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["dayofweek"] = d.dt.dayofweek
    df["month"] = d.dt.month
    df["quarter"] = d.dt.quarter
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)

    # Holiday flag — India calendar by default
    cal = holidays.country_holidays(country)
    # For weekly data, flag a week that contains any holiday
    df["is_holiday"] = d.apply(lambda x: int(x.date() in cal)).astype(int)
    return df


def _lag_and_rolling(g: pd.DataFrame, spec: FeatureSpec, freq: str) -> pd.DataFrame:
    """Add per-state lag and rolling features. Pre-shift to prevent leakage."""
    g = g.sort_values("date").copy()
    s = g["sales"]

    lags = spec.lags if freq.upper().startswith("W") else spec.daily_lags
    rolls = spec.roll_windows if freq.upper().startswith("W") else spec.daily_roll_windows

    for L in lags:
        g[f"lag_{L}"] = s.shift(L)

    # Rolling stats: shift first to ensure window only sees past
    shifted = s.shift(1)
    for w in rolls:
        g[f"roll_mean_{w}"] = shifted.rolling(window=w, min_periods=max(2, w // 2)).mean()
        g[f"roll_std_{w}"] = shifted.rolling(window=w, min_periods=max(2, w // 2)).std()

    return g


def build_features(
    df: pd.DataFrame,
    spec: FeatureSpec | None = None,
    freq: str | None = None,
) -> pd.DataFrame:
    """Build a feature-rich long DataFrame ready for tree models / LSTM.

    Args:
        df: long preprocessed DataFrame [date, state, sales]
        spec: feature specification (defaults to FeatureSpec())
        freq: 'W' or 'D'; affects which lag/window set is used

    Returns:
        DataFrame with engineered features. NaN rows from lags/rollings are
        retained — the trainer drops them after the time-based split so the
        same engineering pipeline can be reused at inference time.
    """
    settings = get_settings()
    spec = spec or FeatureSpec()
    freq = freq or settings.freq

    parts = []
    for _, g in df.groupby("state"):
        parts.append(_lag_and_rolling(g, spec, freq))
    out = pd.concat(parts, ignore_index=True)
    out = _calendar_features(out, settings.holiday_country)
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return engineered feature column names (everything except meta + target)."""
    drop = {"date", "state", "sales"}
    return [c for c in df.columns if c not in drop]


def time_split(
    df: pd.DataFrame,
    val_size: int,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict time-based split. Last `val_size` rows of each state → validation."""
    train_parts, val_parts = [], []
    for _, g in df.groupby("state"):
        g = g.sort_values(date_col)
        if len(g) <= val_size:
            train_parts.append(g)
            continue
        train_parts.append(g.iloc[:-val_size])
        val_parts.append(g.iloc[-val_size:])
    train = pd.concat(train_parts, ignore_index=True)
    val = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[0:0].copy()
    return train, val


def rolling_origin_splits(
    df: pd.DataFrame,
    n_splits: int,
    horizon: int,
    date_col: str = "date",
):
    """Yield (train, val) splits using rolling-origin (expanding-window) CV.

    For each state independently, we generate n_splits validation windows of
    length `horizon` walking forward in time. This is the correct CV scheme
    for time series — no leakage, simulates real deployment.
    """
    # Build splits per-state and align
    n_per_state = df.groupby("state").size().min()
    if n_per_state < n_splits * horizon + horizon:
        n_splits = max(1, (n_per_state - horizon) // max(horizon, 1))

    for k in range(n_splits, 0, -1):
        train_parts, val_parts = [], []
        for _, g in df.groupby("state"):
            g = g.sort_values(date_col)
            end = len(g) - (k - 1) * horizon
            train = g.iloc[: end - horizon]
            val = g.iloc[end - horizon : end]
            train_parts.append(train)
            val_parts.append(val)
        yield (
            pd.concat(train_parts, ignore_index=True),
            pd.concat(val_parts, ignore_index=True),
        )


__all__ = [
    "FeatureSpec",
    "build_features",
    "get_feature_columns",
    "time_split",
    "rolling_origin_splits",
]
