"""Independent Decoder service and standalone FastAPI microservice (default port 8002).

Strictly zero imports from app.encoder. Consumes precomputed encoded representations
from the safe safetensors store and performs autoregressive decoding + postprocessing.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import torch
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse
from transformers import AutoTokenizer

from app.config import Settings, get_settings
from app.core.device import empty_device_cache, get_device_info, resolve_device
from app.core.exceptions import (
    CompatibilityError,
    ModelLoadError,
    register_exception_handlers,
)
from app.core.logging import configure_logging
from app.decoder.generation import GenerationConfig
from app.decoder.gpt2_generator import Gpt2TextGenerator
from app.decoder.model import IndependentT5Decoder
from app.decoder.postprocessing import DecoderPostprocessor
from app.pipeline.representation import EncodedRepresentation, RepresentationStore
from app.schemas.encoder_decoder import (
    ComponentHealthResponse,
    DecodeRequest,
    DecodeResponse,
    GenerateRequest,
    GenerateResponse,
)

logger = logging.getLogger(__name__)


class DecoderService:
    """Thread-safe lazy singleton service managing the standalone T5 Decoder."""

    def __init__(
        self,
        settings: Settings | None = None,
        representation_store: RepresentationStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.device = resolve_device(self.settings.device)
        self.postprocessor = DecoderPostprocessor()
        self.representation_store = representation_store or RepresentationStore(
            self.settings.representation_store_path,
            max_cache_size=self.settings.representation_cache_size,
            ttl_seconds=self.settings.representation_ttl_seconds,
            persist_to_disk=self.settings.persist_representations,
        )
        self._lock = threading.RLock()
        self._model: IndependentT5Decoder | None = None
        self._tokenizer: Any = None

    @property
    def model_path(self) -> Path:
        return Path(self.settings.decoder_model_path)

    def _has_saved_decoder(self) -> bool:
        return (self.model_path / "config.json").exists() and (
            self.model_path / "model.safetensors"
        ).exists()

    def _resolve_tokenizer_source(self) -> str:
        if (self.model_path / "tokenizer_config.json").exists():
            return str(self.model_path)
        return self.settings.base_model_name

    def ensure_loaded(self) -> tuple[Any, IndependentT5Decoder]:
        """Lazily load standalone decoder weights and detokenizer once."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._tokenizer, self._model

            if not self._has_saved_decoder():
                raise ModelLoadError(
                    f"Independent decoder checkpoint not found at '{self.model_path}'. "
                    "Run 'python -m training.export_split_models' first.",
                    details={"decoder_model_path": str(self.model_path)},
                )

            try:
                tok_source = self._resolve_tokenizer_source()
                logger.info(
                    "Loading independent Decoder from '%s' on %s.",
                    self.model_path,
                    self.device.type,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    tok_source,
                    local_files_only=self.settings.local_files_only,
                )
                model = IndependentT5Decoder.from_pretrained(self.model_path, map_location="cpu")
                model.to(self.device)
                model.eval()
                self._tokenizer = tokenizer
                self._model = model
                return self._tokenizer, self._model
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load independent Decoder: {exc}",
                    details={"decoder_model_path": str(self.model_path)},
                ) from exc

    def _run_with_cpu_fallback(self, model: IndependentT5Decoder, fn: Any) -> Any:
        try:
            return fn(self.device)
        except RuntimeError as exc:
            if self.device.type in ("cuda", "mps"):
                logger.warning(
                    "Decoder %s runtime error (%s); falling back to CPU.",
                    self.device.type,
                    exc,
                )
                cpu = torch.device("cpu")
                model.to(cpu)
                self.device = cpu
                return fn(cpu)
            raise

    def _validate_compatibility(self, rep: EncodedRepresentation, model: IndependentT5Decoder) -> None:
        if rep.metadata.hidden_dim != model.d_model:
            raise CompatibilityError(
                f"Representation hidden_dim ({rep.metadata.hidden_dim}) does not match "
                f"decoder d_model ({model.d_model}).",
                details={
                    "representation_hidden_dim": rep.metadata.hidden_dim,
                    "decoder_d_model": model.d_model,
                },
            )
        if rep.metadata.vocab_size and rep.metadata.vocab_size != model.vocab_size:
            raise CompatibilityError(
                f"Representation vocab_size ({rep.metadata.vocab_size}) does not match "
                f"decoder vocab_size ({model.vocab_size}).",
                details={
                    "representation_vocab_size": rep.metadata.vocab_size,
                    "decoder_vocab_size": model.vocab_size,
                },
            )

    def active_label(self) -> str:
        meta = self.status().get("metadata") or {}
        src = meta.get("weight_source") or str(self.model_path.name)
        return f"split[{src}]"

    def decode_representation(
        self,
        rep: EncodedRepresentation,
        *,
        max_new_tokens: int | None = None,
        min_new_tokens: int = 0,
        num_beams: int | None = None,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int = 0,
        repetition_penalty: float | None = None,
        no_repeat_ngram_size: int | None = None,
        length_penalty: float = 1.0,
        skip_special_tokens: bool = True,
        parse_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run autoregressive decoding strictly from an EncodedRepresentation."""
        tokenizer, model = self.ensure_loaded()
        self._validate_compatibility(rep, model)

        gen_cfg = GenerationConfig(
            max_new_tokens=max_new_tokens or self.settings.max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=num_beams if num_beams is not None else self.settings.default_num_beams,
            do_sample=do_sample,
            temperature=temperature if temperature is not None else self.settings.default_temperature,
            top_p=top_p if top_p is not None else self.settings.default_top_p,
            top_k=top_k,
            repetition_penalty=(
                repetition_penalty
                if repetition_penalty is not None
                else self.settings.default_repetition_penalty
            ),
            no_repeat_ngram_size=(
                no_repeat_ngram_size
                if no_repeat_ngram_size is not None
                else self.settings.default_no_repeat_ngram_size
            ),
            length_penalty=length_penalty,
            eos_token_id=int(model.config.eos_token_id or 1),
            pad_token_id=int(model.config.pad_token_id or 0),
            decoder_start_token_id=int(model.config.decoder_start_token_id or 0),
        )

        started = time.perf_counter()

        def _generate(dev: torch.device) -> torch.Tensor:
            hs, mask = rep.to_device(dev)
            return model.generate(
                encoder_hidden_states=hs,
                encoder_attention_mask=mask,
                generation_config=gen_cfg,
            )

        output_ids = self._run_with_cpu_fallback(model, _generate)
        latency_ms = (time.perf_counter() - started) * 1000.0

        texts = self.postprocessor.decode_batch(
            tokenizer,
            output_ids,
            skip_special_tokens=skip_special_tokens,
        )
        primary_text = texts[0] if texts else ""
        # Count generated tokens excluding start token and trailing pad tokens
        token_counts: list[int] = []
        for row in output_ids[:, 1:].detach().cpu().tolist():
            count = sum(1 for tok in row if tok != gen_cfg.pad_token_id)
            token_counts.append(count)

        parsed = (
            self.postprocessor.parse_sections(primary_text, tuple(parse_labels))
            if parse_labels
            else None
        )

        logger.info(
            "Decoder generated output.",
            extra={
                "representation_id": rep.metadata.representation_id,
                "batch_size": len(texts),
                "generated_tokens": token_counts,
                "latency_ms": round(latency_ms, 2),
                "do_sample": gen_cfg.do_sample,
                "num_beams": gen_cfg.num_beams,
            },
        )
        return {
            "representation_id": rep.metadata.representation_id,
            "output_text": primary_text,
            "outputs": texts,
            "parsed_sections": parsed,
            "generated_tokens": token_counts,
            "decoder_latency_ms": round(latency_ms, 3),
            "decoder_model": self.active_label(),
            "generation_params": gen_cfg.to_dict(),
        }

    def decode_by_id(
        self,
        representation_id: str,
        **gen_kwargs: Any,
    ) -> dict[str, Any]:
        """Load an EncodedRepresentation by ID and decode it without touching the encoder."""
        rep = self.representation_store.load(representation_id, verify_checksum=True)
        return self.decode_representation(rep, **gen_kwargs)

    def status(self) -> dict[str, Any]:
        loaded = self._model is not None
        meta = dict(self._model.metadata) if loaded and self._model is not None else {}
        if not meta and (self.model_path / "decoder_metadata.json").exists():
            meta = json.loads((self.model_path / "decoder_metadata.json").read_text(encoding="utf-8"))
        return {
            "component": "decoder",
            "ready": self._has_saved_decoder(),
            "loaded": loaded,
            "model_path": str(self.model_path),
            "device": get_device_info(self.device),
            "d_model": int(meta.get("d_model", 0)) or None,
            "num_layers": int(meta.get("num_layers", 0)) or None,
            "vocab_size": int(meta.get("vocab_size", 0)) or None,
            "tie_word_embeddings": meta.get("tie_word_embeddings"),
            "scale_decoder_outputs": meta.get("scale_decoder_outputs"),
            "has_encoder_weights": False,
            "metadata": meta,
        }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            empty_device_cache(self.device)


def create_decoder_app(
    *,
    settings: Settings | None = None,
    decoder_service: DecoderService | None = None,
) -> FastAPI:
    """Create a standalone FastAPI application exposing ONLY Decoder endpoints (port 8002)."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, cfg.log_format)
    service = decoder_service or DecoderService(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = cfg
        application.state.decoder_service = service
        try:
            yield
        finally:
            if decoder_service is None:
                service.unload()

    application = FastAPI(
        title=f"{cfg.app_name} — Decoder Service",
        version=cfg.app_version,
        description=(
            "Independent Decoder microservice performing masked self-attention, "
            "cross-attention, autoregressive generation, and postprocessing from "
            "saved encoder representations without invoking the Encoder."
        ),
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.decoder_service = service
    application.state.gpt2_generator = Gpt2TextGenerator(
        cfg.gpt2_decoder_path,
        fallback_model="gpt2",
        device_pref=cfg.device,
        local_files_only=True,
    )
    register_exception_handlers(application)

    @application.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @application.post(
        "/generate",
        response_model=GenerateResponse,
        tags=["Decoder"],
        summary="Generate educational text (Fine-Tuned GPT-2 Decoder)",
    )
    async def generate_text(payload: GenerateRequest, request: Request) -> GenerateResponse:
        generator: Gpt2TextGenerator = request.app.state.gpt2_generator
        result = await run_in_threadpool(
            generator.generate,
            payload.text,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
        )
        return GenerateResponse(**result)

    @application.get(
        "/api/v1/decoder/health",
        response_model=ComponentHealthResponse,
        tags=["Decoder"],
        summary="Decoder service health & readiness",
    )
    async def decoder_health(request: Request) -> ComponentHealthResponse:
        svc: DecoderService = request.app.state.decoder_service
        info = svc.status()
        return ComponentHealthResponse(
            status="ok" if info["ready"] else "degraded",
            component="decoder",
            ready=bool(info["ready"]),
            model_loaded=bool(info["loaded"]),
            model_path=info["model_path"],
            device=info["device"],
            metadata=info["metadata"],
        )

    @application.post(
        "/api/v1/decoder/decode",
        response_model=DecodeResponse,
        tags=["Decoder"],
        summary="Decode saved encoder representation ID",
    )
    async def decode_output(payload: DecodeRequest, request: Request) -> DecodeResponse:
        svc: DecoderService = request.app.state.decoder_service
        gen = payload.generation
        result = await run_in_threadpool(
            svc.decode_by_id,
            payload.representation_id,
            max_new_tokens=gen.max_new_tokens,
            min_new_tokens=gen.min_new_tokens,
            num_beams=gen.num_beams,
            do_sample=gen.do_sample,
            temperature=gen.temperature,
            top_p=gen.top_p,
            top_k=gen.top_k,
            repetition_penalty=gen.repetition_penalty,
            no_repeat_ngram_size=gen.no_repeat_ngram_size,
            length_penalty=gen.length_penalty,
            skip_special_tokens=payload.skip_special_tokens,
            parse_labels=payload.parse_labels,
        )
        return DecodeResponse(**result)

    return application


app = create_decoder_app()
