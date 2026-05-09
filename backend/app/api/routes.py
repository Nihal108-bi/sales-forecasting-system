"""REST API routes."""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.api.schemas import (
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    ModelsForStateResponse,
    RetrainResponse,
    StateListResponse,
)
from app.core.config import get_settings
from app.core.logger import logger
from app.ml.data_loader import load_raw
from app.ml.trainer import train_all
from app.services import forecast_service
from app.services.forecast_service import StateNotFoundError


router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    s = get_settings()
    return HealthResponse(status="ok", version=s.version)


@router.get("/states", response_model=StateListResponse, tags=["catalog"])
def list_states() -> StateListResponse:
    states = forecast_service.list_states()
    return StateListResponse(states=states, count=len(states))


@router.get("/models/{state}", response_model=ModelsForStateResponse, tags=["catalog"])
def models_for_state(state: str) -> ModelsForStateResponse:
    try:
        return forecast_service.get_models_for_state(state)
    except StateNotFoundError:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found or not trained yet")


@router.post("/forecast", response_model=ForecastResponse, tags=["inference"])
def forecast(req: ForecastRequest) -> ForecastResponse:
    try:
        return forecast_service.forecast(req.state, req.horizon_weeks)
    except StateNotFoundError:
        raise HTTPException(status_code=404, detail=f"State '{req.state}' not found or not trained yet")
    except Exception as e:
        logger.exception("Forecast failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retrain", response_model=RetrainResponse, tags=["admin"])
def retrain(background: BackgroundTasks) -> RetrainResponse:
    """Trigger retraining synchronously. For production you'd queue this via Celery/RQ."""
    df = load_raw()
    results = train_all(df)
    summary = [
        {"state": r["state"], "winner": r["winner"], "metrics": r["winner_metrics"]}
        for r in results
    ]
    return RetrainResponse(status="ok", states_trained=len(results), summary=summary)
