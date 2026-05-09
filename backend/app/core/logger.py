"""Structured logging via loguru.

Single-source logger configured once on import. Other modules should:
    from app.core.logger import logger
"""
from __future__ import annotations

import sys
from loguru import logger

from app.core.config import get_settings


def _configure() -> None:
    settings = get_settings()
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )


_configure()

__all__ = ["logger"]
