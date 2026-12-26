"""Common enums, health check, and error response schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DifficultyLevel(str, Enum):
    """Supported student learning levels."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """System health and model-loading status."""

    status: str = "ok"
    app_name: str
    version: str
    device: dict[str, Any]
    models: dict[str, Any]
