"""Independent Encoder service and standalone FastAPI microservice (default port 8001).

Strictly zero imports from app.decoder. Executes tokenization, preprocessing,
and contextual hidden-state extraction completely independently.
"""

from __future__ import annotations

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

from app.config import Settings, get_settings
from app.core.device import empty_device_cache, get_device_info, resolve_device
from app.core.exceptions import (
    ModelLoadError,
    RepresentationNotFoundError,
    register_exception_handlers,
)
from app.core.logging import configure_logging
from app.encoder.mlm_predictor import BertMaskPredictor
from app.encoder.model import IndependentT5Encoder
from app.encoder.preprocessing import EncoderPreprocessor
from app.encoder.tokenizer import EncoderTokenizer
from app.pipeline.representation import (
    EncodedRepresentation,
    RepresentationStore,
    build_encoded_representation,
)
from app.schemas.encoder_decoder import (
    ComponentHealthResponse,
    EncodeRequest,
    EncodeResponse,
    PredictRequest,
    PredictResponse,
    RepresentationMetaSchema,
)

logger = logging.getLogger(__name__)


class EncoderService:
    """Thread-safe lazy singleton service managing the standalone T5 Encoder."""

    def __init__(
        self,
        settings: Settings | None = None,
        representation_store: RepresentationStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.device = resolve_device(self.settings.device)
        self.preprocessor = EncoderPreprocessor()
        self.representation_store = representation_store or RepresentationStore(
            self.settings.representation_store_path,
            max_cache_size=self.settings.representation_cache_size,
            ttl_seconds=self.settings.representation_ttl_seconds,
            persist_to_disk=self.settings.persist_representations,
        )
        self._lock = threading.RLock()
        self._model: IndependentT5Encoder | None = None
        self._tokenizer: EncoderTokenizer | None = None

    @property
    def model_path(self) -> Path:
        return Path(self.settings.encoder_model_path)

    def _has_saved_encoder(self) -> bool:
        return (self.model_path / "config.json").exists() and (
            self.model_path / "model.safetensors"
        ).exists()

    def _resolve_tokenizer_source(self) -> str:
        if (self.model_path / "tokenizer_config.json").exists():
            return str(self.model_path)
        return self.settings.base_model_name

    def ensure_loaded(self) -> tuple[EncoderTokenizer, IndependentT5Encoder]:
        """Lazily load standalone encoder tokenizer and weights once."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._tokenizer, self._model

            if not self._has_saved_encoder():
                raise ModelLoadError(
                    f"Independent encoder checkpoint not found at '{self.model_path}'. "
                    "Run 'python -m training.export_split_models' first.",
                    details={"encoder_model_path": str(self.model_path)},
                )

            try:
                tok = EncoderTokenizer(
                    self._resolve_tokenizer_source(),
                    max_length=self.settings.max_input_tokens,
                    local_files_only=self.settings.local_files_only,
                )
                # Eagerly materialize tokenizer inside lock for thread safety
                _ = tok.tokenizer

                logger.info(
                    "Loading independent Encoder from '%s' on %s.",
                    self.model_path,
                    self.device.type,
                )
                model = IndependentT5Encoder.from_pretrained(self.model_path, map_location="cpu")
                model.to(self.device)
                model.eval()
                self._tokenizer = tok
                self._model = model
                return self._tokenizer, self._model
            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load independent Encoder: {exc}",
                    details={"encoder_model_path": str(self.model_path)},
                ) from exc

    def _run_with_cpu_fallback(self, model: IndependentT5Encoder, fn: Any) -> Any:
        try:
            return fn(self.device)
        except RuntimeError as exc:
            if self.device.type in ("cuda", "mps"):
                logger.warning(
                    "Encoder %s runtime error (%s); falling back to CPU.",
                    self.device.type,
                    exc,
                )
                cpu = torch.device("cpu")
                model.to(cpu)
                self.device = cpu
                return fn(cpu)
            raise

    def encode(
        self,
        text: str | list[str],
        *,
        modality: str = "text",
        task_type: str | None = None,
        context: dict[str, Any] | None = None,
        max_length: int | None = None,
        save: bool = True,
    ) -> EncodedRepresentation:
        """Preprocess, tokenize, and encode single or batched input into hidden states."""
        tok, model = self.ensure_loaded()
        if isinstance(text, list):
            prepared_list = self.preprocessor.prepare_batch(
                text, modality=modality, task_type=task_type
            )
            raw_texts = [item.text for item in prepared_list]
            input_chars = sum(item.char_count for item in prepared_list)
        else:
            prepared = self.preprocessor.prepare(
                text, modality=modality, task_type=task_type, context=context
            )
            raw_texts = [prepared.text]
            input_chars = prepared.char_count

        started = time.perf_counter()

        def _forward(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            batch = tok.encode_batch(
                raw_texts,
                max_length=max_length or self.settings.max_input_tokens,
            )
            input_ids = batch["input_ids"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            with torch.inference_mode():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
            return out.last_hidden_state, out.attention_mask, out.pooled_output, input_ids

        hidden_states, attn_mask, pooled, input_ids = self._run_with_cpu_fallback(model, _forward)
        latency_ms = (time.perf_counter() - started) * 1000.0

        meta_src = model.metadata
        rep = build_encoded_representation(
            last_hidden_state=hidden_states,
            attention_mask=attn_mask,
            input_ids=input_ids,
            pooled_output=pooled,
            encoder_model=str(meta_src.get("weight_source") or self.model_path.name),
            encoder_version=str(meta_src.get("version", "2.0.0")),
            tokenizer_name=str(meta_src.get("tokenizer_name") or tok.source),
            vocab_size=model.vocab_size,
            input_chars=input_chars,
            encoder_latency_ms=latency_ms,
            task_type=task_type,
            modality=modality,
            extra={"batch_texts_count": len(raw_texts)},
        )

        if save:
            self.representation_store.save(rep)

        logger.info(
            "Encoder produced representation.",
            extra={
                "representation_id": rep.metadata.representation_id,
                "shape": [
                    rep.metadata.batch_size,
                    rep.metadata.sequence_length,
                    rep.metadata.hidden_dim,
                ],
                "modality": modality,
                "task_type": task_type,
                "latency_ms": round(latency_ms, 2),
                "saved": save,
            },
        )
        return rep

    def get_representation(self, representation_id: str) -> EncodedRepresentation:
        return self.representation_store.load(representation_id, verify_checksum=True)

    def delete_representation(self, representation_id: str) -> bool:
        return self.representation_store.delete(representation_id)

    def status(self) -> dict[str, Any]:
        loaded = self._model is not None
        meta = dict(self._model.metadata) if loaded and self._model is not None else {}
        if not meta and (self.model_path / "encoder_metadata.json").exists():
            import json

            meta = json.loads((self.model_path / "encoder_metadata.json").read_text(encoding="utf-8"))
        return {
            "component": "encoder",
            "ready": self._has_saved_encoder(),
            "loaded": loaded,
            "model_path": str(self.model_path),
            "device": get_device_info(self.device),
            "d_model": int(meta.get("d_model", 0)) or None,
            "num_layers": int(meta.get("num_layers", 0)) or None,
            "vocab_size": int(meta.get("vocab_size", 0)) or None,
            "has_decoder_weights": False,
            "metadata": meta,
            "tokenizer": self._tokenizer.info() if self._tokenizer is not None else {"loaded": False},
        }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            empty_device_cache(self.device)


def create_encoder_app(
    *,
    settings: Settings | None = None,
    encoder_service: EncoderService | None = None,
) -> FastAPI:
    """Create a standalone FastAPI application exposing ONLY Encoder endpoints (port 8001)."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, cfg.log_format)
    service = encoder_service or EncoderService(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = cfg
        application.state.encoder_service = service
        try:
            yield
        finally:
            if encoder_service is None:
                service.unload()

    application = FastAPI(
        title=f"{cfg.app_name} — Encoder Service",
        version=cfg.app_version,
        description=(
            "Independent Encoder microservice performing preprocessing, tokenization, "
            "self-attention, and hidden-state generation without invoking the Decoder."
        ),
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.encoder_service = service
    application.state.bert_predictor = BertMaskPredictor(
        cfg.bert_encoder_path,
        fallback_model="bert-base-uncased",
        device_pref=cfg.device,
        local_files_only=True,
    )
    register_exception_handlers(application)

    @application.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @application.post(
        "/predict",
        response_model=PredictResponse,
        tags=["Encoder"],
        summary="Predict [MASK] tokens (Fine-Tuned BERT Encoder)",
    )
    async def predict_mask(payload: PredictRequest, request: Request) -> PredictResponse:
        predictor: BertMaskPredictor = request.app.state.bert_predictor
        result = await run_in_threadpool(predictor.predict, payload.text, top_k=5)
        return PredictResponse(**result)

    @application.get(
        "/api/v1/encoder/health",
        response_model=ComponentHealthResponse,
        tags=["Encoder"],
        summary="Encoder service health & readiness",
    )
    async def encoder_health(request: Request) -> ComponentHealthResponse:
        svc: EncoderService = request.app.state.encoder_service
        info = svc.status()
        return ComponentHealthResponse(
            status="ok" if info["ready"] else "degraded",
            component="encoder",
            ready=bool(info["ready"]),
            model_loaded=bool(info["loaded"]),
            model_path=info["model_path"],
            device=info["device"],
            metadata=info["metadata"],
            representation_store=svc.representation_store.stats(),
        )

    @application.post(
        "/api/v1/encoder/encode",
        response_model=EncodeResponse,
        tags=["Encoder"],
        summary="Encode input into hidden states",
    )
    async def encode_input(payload: EncodeRequest, request: Request) -> EncodeResponse:
        svc: EncoderService = request.app.state.encoder_service
        target = payload.texts if payload.texts is not None else payload.text
        rep = await run_in_threadpool(
            svc.encode,
            target,  # type: ignore[arg-type]
            modality=payload.modality,
            task_type=payload.task_type,
            context=payload.context,
            max_length=payload.max_length,
            save=True,
        )
        preview = None
        if payload.return_pooled_preview and rep.pooled_output is not None:
            preview = [round(float(x), 6) for x in rep.pooled_output[0, :8].tolist()]
        return EncodeResponse(
            representation_id=rep.metadata.representation_id,
            metadata=RepresentationMetaSchema(**rep.metadata.to_dict()),
            pooled_preview=preview,
        )

    @application.get(
        "/api/v1/encoder/representations/{representation_id}",
        response_model=RepresentationMetaSchema,
        tags=["Encoder"],
        summary="Inspect stored representation metadata",
    )
    async def get_representation_meta(
        representation_id: str,
        request: Request,
    ) -> RepresentationMetaSchema:
        svc: EncoderService = request.app.state.encoder_service
        meta = svc.representation_store.get_metadata(representation_id)
        return RepresentationMetaSchema(**meta.to_dict())

    @application.delete(
        "/api/v1/encoder/representations/{representation_id}",
        tags=["Encoder"],
        summary="Delete a stored representation",
    )
    async def delete_representation(representation_id: str, request: Request) -> dict[str, Any]:
        svc: EncoderService = request.app.state.encoder_service
        deleted = svc.delete_representation(representation_id)
        if not deleted:
            raise RepresentationNotFoundError(
                f"Encoded representation '{representation_id}' was not found."
            )
        return {"deleted": True, "representation_id": representation_id}

    return application


app = create_encoder_app()
