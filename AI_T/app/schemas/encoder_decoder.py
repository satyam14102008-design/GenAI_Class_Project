"""Request and response schemas for independent Encoder, Decoder, and Pipeline endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class GenerationParams(BaseModel):
    """Configurable autoregressive decoding parameters."""

    max_new_tokens: int = Field(default=256, ge=1, le=512, description="Maximum new tokens to generate.")
    min_new_tokens: int = Field(default=0, ge=0, le=256, description="Minimum new tokens before EOS.")
    num_beams: int = Field(default=2, ge=1, le=6, description="Beam width (1 = greedy decoding).")
    do_sample: bool = Field(default=False, description="Enable stochastic sampling instead of beam/greedy.")
    temperature: float = Field(default=0.7, gt=0.0, le=2.0, description="Sampling temperature.")
    top_p: float = Field(default=0.9, gt=0.0, le=1.0, description="Nucleus sampling probability mass.")
    top_k: int = Field(default=0, ge=0, le=200, description="Top-k sampling cutoff (0 disables).")
    repetition_penalty: float = Field(default=1.2, ge=1.0, le=2.5, description="Repetition penalty.")
    no_repeat_ngram_size: int = Field(default=3, ge=0, le=8, description="Prevent repeated n-grams.")
    length_penalty: float = Field(default=1.0, ge=0.1, le=3.0, description="Beam search length penalty.")


class RepresentationMetaSchema(BaseModel):
    """Metadata describing a safely serialized encoder representation."""

    representation_id: str
    created_at: str
    batch_size: int
    sequence_length: int
    hidden_dim: int
    dtype: str
    encoder_model: str
    encoder_version: str
    tokenizer_name: str
    vocab_size: int
    input_chars: int
    attention_token_count: int
    hidden_states_sha256: str
    attention_mask_sha256: str
    encoder_latency_ms: float
    task_type: str | None = None
    modality: str = "text"
    extra: dict[str, Any] = Field(default_factory=dict)


# ---------- Encoder API ----------
class EncodeRequest(BaseModel):
    """Request payload for independent Encoder execution."""

    text: str | None = Field(
        default=None,
        min_length=1,
        max_length=8000,
        description="Single input text or prompt to encode.",
    )
    texts: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        description="Optional batch of input texts to encode together.",
    )
    modality: Literal["text", "image", "audio", "video", "document"] = Field(
        default="text",
        description="Source modality tag.",
    )
    task_type: str | None = Field(
        default=None,
        description="Optional tutoring task identifier.",
    )
    context: dict[str, Any] | None = Field(
        default=None,
        description="Optional multimodal context (e.g. visual_description, transcript, document_text).",
    )
    max_length: int | None = Field(
        default=None,
        ge=8,
        le=512,
        description="Optional override for tokenizer max_length.",
    )
    return_pooled_preview: bool = Field(
        default=False,
        description="If true, include the first 8 values of the mean-pooled hidden vector.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Explain photosynthesis for a beginner biology student.",
                    "modality": "text",
                    "task_type": "text_tutoring",
                },
                {
                    "text": "What does this diagram illustrate?",
                    "modality": "image",
                    "context": {
                        "visual_description": "a plant cell diagram with chloroplasts and sunlight arrow",
                        "level": "beginner",
                    },
                },
            ]
        }
    }

    @model_validator(mode="after")
    def _validate_text_or_texts(self) -> "EncodeRequest":
        if not self.text and not self.texts:
            raise ValueError("Provide either 'text' or 'texts'.")
        if self.text and self.texts:
            raise ValueError("Provide only one of 'text' or 'texts', not both.")
        return self


class EncodeResponse(BaseModel):
    """Response returned by POST /api/v1/encoder/encode."""

    representation_id: str
    mode: Literal["encoder_only"] = "encoder_only"
    decoder_invoked: bool = False
    metadata: RepresentationMetaSchema
    pooled_preview: list[float] | None = None


# ---------- Decoder API ----------
class DecodeRequest(BaseModel):
    """Request payload for independent Decoder execution from a saved representation ID."""

    representation_id: str = Field(
        ...,
        min_length=8,
        max_length=64,
        description="Identifier returned by POST /api/v1/encoder/encode.",
    )
    generation: GenerationParams = Field(default_factory=GenerationParams)
    skip_special_tokens: bool = Field(default=True)
    parse_labels: list[str] | None = Field(
        default=None,
        description="Optional labeled sections to parse (e.g. ['Summary', 'Key Takeaways', 'Explanation']).",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "representation_id": "rep_0123456789abcdef0123",
                    "generation": {
                        "max_new_tokens": 128,
                        "num_beams": 2,
                        "do_sample": False,
                    },
                }
            ]
        }
    }


class DecodeResponse(BaseModel):
    """Response returned by POST /api/v1/decoder/decode."""

    representation_id: str
    mode: Literal["decoder_only"] = "decoder_only"
    encoder_invoked: bool = False
    output_text: str
    outputs: list[str]
    parsed_sections: dict[str, str] | None = None
    generated_tokens: list[int]
    decoder_latency_ms: float
    decoder_model: str
    generation_params: dict[str, Any]


# ---------- Combined Pipeline API ----------
class PipelineGenerateRequest(BaseModel):
    """Request payload for sequential Encoder -> Hidden States -> Decoder execution."""

    text: str | None = Field(default=None, min_length=1, max_length=8000)
    texts: list[str] | None = Field(default=None, min_length=1, max_length=32)
    modality: Literal["text", "image", "audio", "video", "document"] = Field(default="text")
    task_type: str | None = Field(default=None)
    context: dict[str, Any] | None = Field(default=None)
    max_input_tokens: int | None = Field(default=None, ge=8, le=512)
    generation: GenerationParams = Field(default_factory=GenerationParams)
    persist_representation: bool = Field(
        default=True,
        description="Keep the intermediate representation stored for inspection or re-decoding.",
    )
    parse_labels: list[str] | None = Field(default=None)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "[Task: Text Tutoring | Level: beginner]\nExplain Newton's first law of motion.",
                    "modality": "text",
                    "task_type": "text_tutoring",
                    "generation": {
                        "max_new_tokens": 160,
                        "num_beams": 2,
                        "do_sample": False,
                    },
                }
            ]
        }
    }

    @model_validator(mode="after")
    def _validate_text_or_texts(self) -> "PipelineGenerateRequest":
        if not self.text and not self.texts:
            raise ValueError("Provide either 'text' or 'texts'.")
        if self.text and self.texts:
            raise ValueError("Provide only one of 'text' or 'texts', not both.")
        return self


class PipelineGenerateResponse(BaseModel):
    """Response returned by POST /api/v1/pipeline/generate."""

    mode: Literal["combined"] = "combined"
    execution_backend: Literal["modular", "distributed"]
    representation_id: str
    output_text: str
    outputs: list[str]
    parsed_sections: dict[str, str] | None = None
    encoder_metadata: RepresentationMetaSchema
    decoder_model: str
    generated_tokens: list[int]
    encoder_latency_ms: float
    decoder_latency_ms: float
    total_latency_ms: float


# ---------- Health & Model Diagnostics ----------
class ComponentHealthResponse(BaseModel):
    """Health and readiness check for an independent Encoder or Decoder service."""

    status: str = "ok"
    component: Literal["encoder", "decoder"]
    ready: bool
    model_loaded: bool
    model_path: str
    device: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
    representation_store: dict[str, Any] | None = None


class ModelsInfoResponse(BaseModel):
    """Comprehensive architecture, compatibility, and memory diagnostics."""

    execution_mode: str
    compatibility: dict[str, Any]
    device: dict[str, Any]
    encoder: dict[str, Any]
    decoder: dict[str, Any]
    multimodal: dict[str, Any]
    representation_store: dict[str, Any]


# ---------- Simple Clean Encoder /predict & Decoder /generate Schemas ----------
class PredictRequest(BaseModel):
    """Simple masked-language-model prediction request (no extra parameters)."""

    text: str = Field(..., min_length=1, max_length=2000)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"text": "Photosynthesis converts [MASK] into glucose."},
                {"text": "Gravity pulls objects with [MASK] toward each other."},
            ]
        }
    }


class PredictResponse(BaseModel):
    """Simple masked-language-model prediction response."""

    input: str
    predictions: list[str]


class GenerateRequest(BaseModel):
    """Simple autoregressive text generation request."""

    text: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=50, ge=1, le=256)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Photosynthesis is the process by which",
                    "max_new_tokens": 50,
                    "temperature": 0.7,
                    "top_p": 0.9,
                }
            ]
        }
    }


class GenerateResponse(BaseModel):
    """Simple autoregressive text generation response."""

    input_prompt: str
    generated_text: str
    model: str = "Fine-Tuned GPT-2 Decoder"
