"""FastAPI application entry point — local-only setup."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.core.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    logger.info(f"Booting {s.app_name} v{s.version}")
    s.ensure_dirs()

    n_trained = len(list(s.artifacts_dir.glob("*/winner.json")))
    if n_trained == 0:
        logger.warning(
            "No trained models found in artifacts/. "
            "Run `python scripts/train_all.py` first."
        )
    else:
        logger.info(f"Loaded {n_trained} pre-trained state models")

    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title=s.app_name,
        version=s.version,
        description=(
            "Time-series forecasting API. Trains ARIMA/SARIMA, Prophet, XGBoost "
            "and LSTM per state and auto-selects the best by validation MAPE."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    # Local-only CORS — Next.js dev server
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/", tags=["meta"], include_in_schema=False)
    def root():
        return {
            "name": s.app_name,
            "version": s.version,
            "docs": "/docs",
        }

    return app


app = create_app()
