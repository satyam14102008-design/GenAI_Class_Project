"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration for the AI Tutor gateway, encoder, and decoder services."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Intelligent Tutoring System"
    app_version: str = "2.0.0"
    debug: bool = False
    log_level: str = "INFO"
    log_format: Literal["structured", "text"] = "structured"

    # Hardware & Base/Multimodal Models
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    base_model_name: str = "google/flan-t5-small"
    lora_adapter_path: Path = PROJECT_ROOT / "models" / "flan_t5_lora"
    blip_model_name: str = "Salesforce/blip-image-captioning-base"
    whisper_model_name: str = "openai/whisper-tiny"
    local_files_only: bool = False

    # Independent Encoder / Decoder Model Paths
    encoder_model_path: Path = PROJECT_ROOT / "models" / "encoder"
    decoder_model_path: Path = PROJECT_ROOT / "models" / "decoder"
    bert_encoder_path: Path = PROJECT_ROOT / "models" / "bert_encoder_tutor"
    gpt2_decoder_path: Path = PROJECT_ROOT / "models" / "gpt2_decoder_tutor"
    encoder_artifacts_path: Path = PROJECT_ROOT / "artifacts" / "encoder"
    decoder_artifacts_path: Path = PROJECT_ROOT / "artifacts" / "decoder"

    # Encoded Representation Serialization & Caching
    representation_store_path: Path = PROJECT_ROOT / "artifacts" / "representations"
    representation_cache_size: int = 128
    representation_ttl_seconds: int = 3600
    persist_representations: bool = True

    # Independent Service Networking
    service_host: str = "127.0.0.1"
    gateway_port: int = 8000
    encoder_port: int = 8001
    decoder_port: int = 8002
    execution_mode: Literal["modular", "distributed"] = "modular"
    encoder_service_url: str | None = None
    decoder_service_url: str | None = None
    service_timeout_seconds: float = 120.0

    # Generation Limits & Defaults
    max_input_tokens: int = 512
    max_new_tokens: int = 256
    default_num_beams: int = 2
    default_temperature: float = 0.7
    default_top_p: float = 0.9
    default_repetition_penalty: float = 1.2
    default_no_repeat_ngram_size: int = 3

    # Upload & Media Limits
    max_image_size_mb: int = 10
    max_audio_size_mb: int = 25
    max_video_size_mb: int = 50
    max_pdf_size_mb: int = 20
    max_pdf_pages: int = 30
    video_sample_fps: float = 0.5
    video_max_frames: int = 6

    @property
    def max_image_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_audio_bytes(self) -> int:
        return self.max_audio_size_mb * 1024 * 1024

    @property
    def max_video_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @property
    def max_pdf_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024

    @property
    def resolved_encoder_url(self) -> str:
        return (self.encoder_service_url or f"http://{self.service_host}:{self.encoder_port}").rstrip("/")

    @property
    def resolved_decoder_url(self) -> str:
        return (self.decoder_service_url or f"http://{self.service_host}:{self.decoder_port}").rstrip("/")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
