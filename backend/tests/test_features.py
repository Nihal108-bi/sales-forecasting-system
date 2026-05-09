"""Tests for feature engineering — focus on no-leakage guarantees."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.ml.features import (
    FeatureSpec,
    build_features,
    rolling_origin_splits,
    time_split,
)


@pytest.fixture
def sample_df():
    weeks = pd.date_range("2023-01-01", periods=80, freq="W")
    rows = []
    for state in ("A", "B"):
        rows.extend(
            {"date": d, "state": state, "sales": 100 + i * 2 + (i % 4)}
            for i, d in enumerate(weeks)
        )
    return pd.DataFrame(rows)


def test_features_have_no_leakage(sample_df):
    """For every state, lag_1 at row i must equal sales at row i-1."""
    feat = build_features(sample_df, FeatureSpec(lags=(1, 2, 4)), freq="W")
    for state, g in feat.groupby("state"):
        g = g.sort_values("date").reset_index(drop=True)
        # Shift by 1 → first row should be NaN, second row should equal first row's sales
        assert pd.isna(g["lag_1"].iloc[0])
        for i in range(1, len(g)):
            assert g["lag_1"].iloc[i] == g["sales"].iloc[i - 1]


def test_rolling_uses_only_past(sample_df):
    feat = build_features(sample_df, FeatureSpec(lags=(1,), roll_windows=(4,)), freq="W")
    for _, g in feat.groupby("state"):
        g = g.sort_values("date").reset_index(drop=True)
        # roll_mean_4 at index i should equal mean of sales[i-4:i] (NOT including i)
        for i in range(5, len(g)):
            expected = g["sales"].iloc[i - 4 : i].mean()
            assert abs(g["roll_mean_4"].iloc[i] - expected) < 1e-6


def test_time_split_no_overlap(sample_df):
    train, val = time_split(sample_df, val_size=8)
    for state in sample_df["state"].unique():
        t = train[train["state"] == state]["date"].max()
        v = val[val["state"] == state]["date"].min()
        assert t < v, "validation must be strictly after training"


def test_rolling_origin_splits_walk_forward(sample_df):
    splits = list(rolling_origin_splits(sample_df, n_splits=3, horizon=4))
    assert len(splits) == 3
    for train, val in splits:
        for state in sample_df["state"].unique():
            t = train[train["state"] == state]["date"].max()
            v = val[val["state"] == state]["date"].min()
            assert t < v


def test_calendar_features_present(sample_df):
    feat = build_features(sample_df, freq="W")
    for col in ("dayofweek", "month", "quarter", "weekofyear", "is_weekend", "is_holiday"):
        assert col in feat.columns
