"""Data loading with format auto-detection.

Real dataset schema: State / Date / Total / Category — but we accept any of
the obvious column-name variants. Crucially, the date column has MIXED types
(some cells parsed as datetime by Excel, others remain as DD-MM-YYYY strings),
so we use a robust per-cell parser.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.config import get_settings
from app.core.logger import logger


def _find_data_file(raw_dir: Path) -> Path:
    """Pick the first xlsx/csv we can find in raw/."""
    candidates = (
        list(raw_dir.glob("*.xlsx"))
        + list(raw_dir.glob("*.xls"))
        + list(raw_dir.glob("*.csv"))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No data file found in {raw_dir}. "
            "Drop your sales.xlsx (e.g. Forecasting_Case-_Study.xlsx) into this folder."
        )
    return candidates[0]


def _robust_parse_date(d):
    """Parse a date cell robustly. Excel mixes datetime objects and strings."""
    if isinstance(d, pd.Timestamp):
        return d
    if pd.isna(d):
        return pd.NaT
    return pd.to_datetime(d, dayfirst=True, errors="coerce")


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the raw dataset and normalize column names.

    Returns a long-format DataFrame with columns [date, state, sales].
    """
    settings = get_settings()
    path = Path(path) if path else _find_data_file(settings.raw_data_dir)
    logger.info(f"Loading data from {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    # Normalize column names → lowercase + underscores
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Resolve schema
    rename_map = {}
    for col in df.columns:
        lc = col.lower()
        if lc in {settings.date_col, "date", "ds", "week", "week_start", "timestamp"}:
            rename_map[col] = "date"
        elif lc in {settings.state_col, "state", "region", "location"}:
            rename_map[col] = "state"
        elif lc in {settings.target_col, "sales", "y", "revenue", "qty",
                    "quantity", "units", "total", "amount"}:
            rename_map[col] = "sales"
    df = df.rename(columns=rename_map)

    missing = {"date", "state", "sales"} - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}. "
            "Update Settings.date_col/state_col/target_col or rename in source."
        )

    df = df[["date", "state", "sales"]].copy()
    df["date"] = df["date"].apply(_robust_parse_date)
    df["state"] = df["state"].astype(str).str.strip()
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "state", "sales"])

    n_states = df["state"].nunique()
    n_dates = df["date"].nunique()
    logger.info(
        f"Loaded {len(df):,} rows | "
        f"{n_states} states | {n_dates} unique dates | "
        f"range {df['date'].min().date()} → {df['date'].max().date()}"
    )
    return df


def list_states(df: pd.DataFrame) -> list[str]:
    return sorted(df["state"].unique().tolist())
