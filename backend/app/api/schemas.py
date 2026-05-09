"""Pydantic schemas — the I/O contract for the REST API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


class StateListResponse(BaseModel):
    states: list[str]
    count: int


class ModelMetrics(BaseModel):
    mape: float = Field(..., description="Mean Absolute Percentage Error (%)")
    rmse: float
    mae: float


class WinnerInfo(BaseModel):
    model: str
    metrics: ModelMetrics


class ModelsForStateResponse(BaseModel):
    state: str
    metrics: dict[str, ModelMetrics]
    winner: WinnerInfo | None


class ForecastRequest(BaseModel):
    state: str = Field(..., min_length=1, examples=["Maharashtra"])
    horizon_weeks: int = Field(8, ge=1, le=52, description="Number of weeks to forecast")


class ForecastPoint(BaseModel):
    date: str
    yhat: float


class HistoryPoint(BaseModel):
    date: str
    y: float


class ForecastResponse(BaseModel):
    state: str
    horizon_weeks: int
    model: str
    winner_metrics: ModelMetrics
    forecast: list[ForecastPoint]
    history_tail: list[HistoryPoint]


class RetrainResponse(BaseModel):
    status: Literal["ok"]
    states_trained: int
    summary: list[dict]
