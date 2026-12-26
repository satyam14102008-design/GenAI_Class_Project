"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, get_model_manager
from app.config import Settings
from app.core.model_manager import ModelManager
from app.schemas.common import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Check service health and model status")
async def health_check(
    settings: Settings = Depends(get_app_settings),
    models: ModelManager = Depends(get_model_manager),
) -> HealthResponse:
    """Return runtime device info and lazy-loading state for all local models."""
    status_info = models.status()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        device=status_info["device"],
        models={
            "flan_t5": status_info["flan_t5"],
            "blip": status_info["blip"],
            "whisper": status_info["whisper"],
        },
    )
