"""FastAPI application factory and lifecycle management for AI_T Gateway."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.api.encoder_decoder_routes import router as encoder_decoder_router
from app.api.health import router as health_router
from app.api.routes import router as tutor_router
from app.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.model_manager import ModelManager

OPENAPI_TAGS = [
    {
        "name": "Encoder",
        "description": (
            "Independent Encoder component: preprocessing, tokenization, embeddings, "
            "self-attention, and hidden-state serialization without invoking the Decoder."
        ),
    },
    {
        "name": "Decoder",
        "description": (
            "Independent Decoder component: masked self-attention, cross-attention, "
            "autoregressive token generation, and postprocessing from saved encoder representations."
        ),
    },
    {
        "name": "Combined Pipeline",
        "description": (
            "Sequential orchestration: Input -> Preprocessing -> Independent Encoder -> "
            "Encoded Hidden States -> Independent Decoder -> Output."
        ),
    },
    {
        "name": "AI Tutor",
        "description": (
            "All 7 preserved multimodal AI Tutoring features powered by the separated "
            "Encoder-Decoder pipeline, BLIP, Whisper, OpenCV, and PyMuPDF."
        ),
    },
    {
        "name": "Models & Diagnostics",
        "description": "Architecture compatibility checks, model readiness, and device memory info.",
    },
    {
        "name": "Health",
        "description": "Gateway health check endpoint.",
    },
]


def create_app(
    *,
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI gateway with separated Encoder/Decoder lifecycle."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level, resolved_settings.log_format)
    resolved_manager = model_manager or ModelManager(resolved_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = resolved_settings
        application.state.model_manager = resolved_manager
        try:
            yield
        finally:
            if model_manager is None:
                resolved_manager.unload_all()

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Locally runnable AI Intelligent Tutoring System refactored with genuinely "
            "separated, independent **Encoder** (`models/encoder`) and **Decoder** "
            "(`models/decoder`) Transformer components derived from LoRA fine-tuned "
            "`google/flan-t5-small`, alongside BLIP, Whisper, OpenCV, and PyMuPDF."
        ),
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.model_manager = resolved_manager

    @application.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        """Send browsers opening the server root to the interactive API docs."""
        return RedirectResponse(url="/docs")

    register_exception_handlers(application)
    application.include_router(encoder_decoder_router)
    application.include_router(tutor_router)
    application.include_router(health_router)
    return application


app = create_app()
