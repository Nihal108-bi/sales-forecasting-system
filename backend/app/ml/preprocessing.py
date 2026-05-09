"""Preprocessing: irregular dates, missing values, weekly resampling.

The dataset has irregular reporting dates (~weekly cadence with gaps).
For each state we:
1. Drop duplicates on date (keeping last)
2. Resample to target frequency with mean()  → NaN for empty windows
3. Linear-interpolate small gaps; forward/backward-fill the rest
4. Clip negative values

This strategy preserves the actual report values (vs. `sum()` which would
fabricate zeros for missing weeks) and produces a regular spaced series
suitable for SARIMA, Prophet, XGBoost and LSTM.
"""
from __future__ import annotations

import pandas as pd

from app.core.logger import logger


def _process_one_state(g: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Clean a single state's series and resample to target frequency."""
    g = g.sort_values("date").drop_duplicates("date", keep="last")
    state = g["state"].iloc[0]

    s = g.set_index("date")["sales"].resample(freq).mean()
    n_missing = s.isna().sum()

    s = s.interpolate(method="linear", limit_direction="both")
    s = s.ffill().bfill()
    s = s.clip(lower=0)

    out = s.reset_index()
    out.columns = ["date", "sales"]
    out["state"] = state
    if n_missing:
        logger.debug(f"  {state}: filled {n_missing}/{len(s)} {freq} windows by interpolation")
    return out[["date", "state", "sales"]]


def preprocess(df: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """Preprocess all states at the requested frequency.

    Args:
        df: raw long DataFrame [date, state, sales]
        freq: pandas offset alias — typically 'W' (weekly) or 'D' (daily)

    Returns:
        Long DataFrame [date, state, sales] at the requested frequency,
        with no missing dates and no NaN values.
    """
    logger.info(f"Preprocessing {len(df):,} rows across {df['state'].nunique()} states (freq={freq})")
    parts = [_process_one_state(g, freq) for _, g in df.groupby("state")]
    out = pd.concat(parts, ignore_index=True)
    logger.info(f"Preprocessed → {len(out):,} rows at freq={freq}")
    return out
