"""FastAPI request dependencies for settings, model manager, encoder, decoder, and pipeline."""

from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.core.model_manager import ModelManager
from app.decoder.service import DecoderService
from app.encoder.service import EncoderService
from app.pipeline.orchestrator import EncoderDecoderPipeline


def get_app_settings(request: Request) -> Settings:
    """Retrieve application settings stored on app.state."""
    return request.app.state.settings


def get_model_manager(request: Request) -> ModelManager:
    """Retrieve the cached singleton ModelManager stored on app.state."""
    return request.app.state.model_manager


def get_pipeline(request: Request) -> EncoderDecoderPipeline:
    """Retrieve the Encoder-Decoder orchestrator pipeline."""
    return request.app.state.model_manager.pipeline


def get_encoder_service(request: Request) -> EncoderService:
    """Retrieve the independent EncoderService."""
    return request.app.state.model_manager.encoder_service


def get_decoder_service(request: Request) -> DecoderService:
    """Retrieve the independent DecoderService."""
    return request.app.state.model_manager.decoder_service
