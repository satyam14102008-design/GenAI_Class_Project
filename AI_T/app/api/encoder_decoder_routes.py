"""Independent Encoder, Decoder, Combined Pipeline, and Model Diagnostics API endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import (
    get_decoder_service,
    get_encoder_service,
    get_model_manager,
    get_pipeline,
)
from app.core.exceptions import RepresentationNotFoundError
from app.core.model_manager import ModelManager
from app.decoder.gpt2_generator import Gpt2TextGenerator
from app.decoder.service import DecoderService
from app.encoder.mlm_predictor import BertMaskPredictor
from app.encoder.service import EncoderService
from app.pipeline.orchestrator import EncoderDecoderPipeline
from app.schemas.encoder_decoder import (
    ComponentHealthResponse,
    DecodeRequest,
    DecodeResponse,
    EncodeRequest,
    EncodeResponse,
    GenerateRequest,
    GenerateResponse,
    ModelsInfoResponse,
    PipelineGenerateRequest,
    PipelineGenerateResponse,
    PredictRequest,
    PredictResponse,
    RepresentationMetaSchema,
)

router = APIRouter()


# ---------- Simple Direct Endpoints ----------
@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Encoder"],
    summary="Predict [MASK] tokens (Fine-Tuned BERT Encoder)",
)
async def gateway_predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict missing [MASK] words using the AI Tutor fine-tuned BERT Encoder."""
    predictor: BertMaskPredictor | None = getattr(request.app.state, "bert_predictor", None)
    if predictor is None:
        settings = request.app.state.settings
        predictor = BertMaskPredictor(
            settings.bert_encoder_path,
            fallback_model="bert-base-uncased",
            device_pref=settings.device,
            local_files_only=True,
        )
        request.app.state.bert_predictor = predictor
    result = await run_in_threadpool(predictor.predict, payload.text, top_k=5)
    return PredictResponse(**result)


@router.post(
    "/generate",
    response_model=GenerateResponse,
    tags=["Decoder"],
    summary="Generate educational text (Fine-Tuned GPT-2 Decoder)",
)
async def gateway_generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
    """Generate educational continuations using the AI Tutor fine-tuned GPT-2 Decoder."""
    generator: Gpt2TextGenerator | None = getattr(request.app.state, "gpt2_generator", None)
    if generator is None:
        settings = request.app.state.settings
        generator = Gpt2TextGenerator(
            settings.gpt2_decoder_path,
            fallback_model="gpt2",
            device_pref=settings.device,
            local_files_only=True,
        )
        request.app.state.gpt2_generator = generator
    result = await run_in_threadpool(
        generator.generate,
        payload.text,
        max_new_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
        top_p=payload.top_p,
    )
    return GenerateResponse(**result)


# ---------- Encoder Endpoints ----------
@router.post(
    "/api/v1/encoder/encode",
    response_model=EncodeResponse,
    tags=["Encoder"],
    summary="Encode input into hidden states (Encoder-only)",
)
async def encoder_encode(
    payload: EncodeRequest,
    encoder: EncoderService = Depends(get_encoder_service),
) -> EncodeResponse:
    """Run ONLY the independent Encoder. Returns a safely serialized representation ID & metadata."""
    target = payload.texts if payload.texts is not None else payload.text
    rep = await run_in_threadpool(
        encoder.encode,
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


@router.get(
    "/api/v1/encoder/health",
    response_model=ComponentHealthResponse,
    tags=["Encoder"],
    summary="Check independent Encoder health & readiness",
)
async def encoder_health(
    encoder: EncoderService = Depends(get_encoder_service),
) -> ComponentHealthResponse:
    """Return readiness, device, metadata, and representation store stats for the Encoder."""
    info = encoder.status()
    return ComponentHealthResponse(
        status="ok" if info["ready"] else "degraded",
        component="encoder",
        ready=bool(info["ready"]),
        model_loaded=bool(info["loaded"]),
        model_path=info["model_path"],
        device=info["device"],
        metadata=info.get("metadata") or {},
        representation_store=encoder.representation_store.stats(),
    )


@router.get(
    "/api/v1/encoder/representations/{representation_id}",
    response_model=RepresentationMetaSchema,
    tags=["Encoder"],
    summary="Inspect stored representation metadata",
)
async def get_representation_metadata(
    representation_id: str,
    encoder: EncoderService = Depends(get_encoder_service),
) -> RepresentationMetaSchema:
    """Retrieve metadata for a previously encoded representation without re-encoding."""
    meta = encoder.representation_store.get_metadata(representation_id)
    return RepresentationMetaSchema(**meta.to_dict())


@router.delete(
    "/api/v1/encoder/representations/{representation_id}",
    tags=["Encoder"],
    summary="Delete a stored representation",
)
async def delete_representation(
    representation_id: str,
    encoder: EncoderService = Depends(get_encoder_service),
) -> dict[str, Any]:
    """Delete a stored encoded representation from cache and disk."""
    removed = encoder.delete_representation(representation_id)
    if not removed:
        raise RepresentationNotFoundError(
            f"Encoded representation '{representation_id}' was not found."
        )
    return {"deleted": True, "representation_id": representation_id}


# ---------- Decoder Endpoints ----------
@router.post(
    "/api/v1/decoder/decode",
    response_model=DecodeResponse,
    tags=["Decoder"],
    summary="Generate output from saved representation ID (Decoder-only)",
)
async def decoder_decode(
    payload: DecodeRequest,
    decoder: DecoderService = Depends(get_decoder_service),
) -> DecodeResponse:
    """Run ONLY the independent Decoder using a precomputed encoded representation ID."""
    gen = payload.generation
    result = await run_in_threadpool(
        decoder.decode_by_id,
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


@router.get(
    "/api/v1/decoder/health",
    response_model=ComponentHealthResponse,
    tags=["Decoder"],
    summary="Check independent Decoder health & readiness",
)
async def decoder_health(
    decoder: DecoderService = Depends(get_decoder_service),
) -> ComponentHealthResponse:
    """Return readiness, device, and checkpoint metadata for the independent Decoder."""
    info = decoder.status()
    return ComponentHealthResponse(
        status="ok" if info["ready"] else "degraded",
        component="decoder",
        ready=bool(info["ready"]),
        model_loaded=bool(info["loaded"]),
        model_path=info["model_path"],
        device=info["device"],
        metadata=info.get("metadata") or {},
    )


# ---------- Combined Pipeline Endpoint ----------
@router.post(
    "/api/v1/pipeline/generate",
    response_model=PipelineGenerateResponse,
    tags=["Combined Pipeline"],
    summary="Run full Input -> Encoder -> Representation -> Decoder -> Output pipeline",
)
async def pipeline_generate(
    payload: PipelineGenerateRequest,
    pipeline: EncoderDecoderPipeline = Depends(get_pipeline),
) -> PipelineGenerateResponse:
    """Execute independent Encoder followed sequentially by independent Decoder."""
    target = payload.texts if payload.texts is not None else payload.text
    gen = payload.generation
    result = await run_in_threadpool(
        pipeline.generate,
        target,  # type: ignore[arg-type]
        modality=payload.modality,
        task_type=payload.task_type,
        context=payload.context,
        max_input_tokens=payload.max_input_tokens,
        persist_representation=payload.persist_representation,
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
        parse_labels=payload.parse_labels,
    )
    return PipelineGenerateResponse(
        execution_backend=result["execution_backend"],
        representation_id=result["representation_id"],
        output_text=result["output_text"],
        outputs=result["outputs"],
        parsed_sections=result["parsed_sections"],
        encoder_metadata=RepresentationMetaSchema(**result["encoder_metadata"]),
        decoder_model=result["decoder_model"],
        generated_tokens=result["generated_tokens"],
        encoder_latency_ms=result["encoder_latency_ms"],
        decoder_latency_ms=result["decoder_latency_ms"],
        total_latency_ms=result["total_latency_ms"],
    )


# ---------- Models & Diagnostics ----------
@router.get(
    "/api/v1/models/info",
    response_model=ModelsInfoResponse,
    tags=["Models & Diagnostics"],
    summary="Inspect separated Encoder/Decoder architecture, compatibility, and memory",
)
async def models_info(
    models: ModelManager = Depends(get_model_manager),
) -> ModelsInfoResponse:
    """Return full diagnostic status for Encoder, Decoder, multimodal models, and cache."""
    info = models.status()
    return ModelsInfoResponse(
        execution_mode=info["execution_mode"],
        compatibility=info["compatibility"],
        device=info["device"],
        encoder=info["encoder"],
        decoder=info["decoder"],
        multimodal={"blip": info["blip"], "whisper": info["whisper"]},
        representation_store=info["representation_store"],
    )
