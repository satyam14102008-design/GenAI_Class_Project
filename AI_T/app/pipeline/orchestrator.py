"""Encoder-Decoder integration orchestrator supporting modular and distributed execution.

Modes:
  1. encoder_only: Input -> Preprocessing -> Independent Encoder -> RepresentationStore
  2. decoder_only: RepresentationStore -> Independent Decoder -> Postprocessing -> Output
  3. combined:     Sequential execution of encoder_only followed by decoder_only
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.config import Settings, get_settings
from app.core.exceptions import CompatibilityError, RemoteServiceError
from app.decoder.service import DecoderService
from app.encoder.service import EncoderService
from app.pipeline.representation import EncodedRepresentation, RepresentationStore

logger = logging.getLogger(__name__)


class EncoderDecoderPipeline:
    """Connects the independent Encoder and Decoder while keeping strict separation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        encoder_service: EncoderService | None = None,
        decoder_service: DecoderService | None = None,
        representation_store: RepresentationStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.representation_store = representation_store or RepresentationStore(
            self.settings.representation_store_path,
            max_cache_size=self.settings.representation_cache_size,
            ttl_seconds=self.settings.representation_ttl_seconds,
            persist_to_disk=self.settings.persist_representations,
        )
        self.encoder_service = encoder_service or EncoderService(
            self.settings,
            representation_store=self.representation_store,
        )
        self.decoder_service = decoder_service or DecoderService(
            self.settings,
            representation_store=self.representation_store,
        )

    @property
    def is_distributed(self) -> bool:
        return self.settings.execution_mode == "distributed"

    def validate_compatibility(self) -> dict[str, Any]:
        """Verify hidden dim, vocab size, pad/eos tokens, and config alignment."""
        enc_info = self.encoder_service.status()
        dec_info = self.decoder_service.status()
        enc_meta = enc_info.get("metadata") or {}
        dec_meta = dec_info.get("metadata") or {}

        checks: dict[str, Any] = {
            "encoder_ready": bool(enc_info["ready"]),
            "decoder_ready": bool(dec_info["ready"]),
            "d_model_match": True,
            "vocab_size_match": True,
            "pad_token_match": True,
            "eos_token_match": True,
            "compatible": False,
            "mismatches": [],
        }

        if not checks["encoder_ready"] or not checks["decoder_ready"]:
            if not checks["encoder_ready"]:
                checks["mismatches"].append("encoder_checkpoint_missing")
            if not checks["decoder_ready"]:
                checks["mismatches"].append("decoder_checkpoint_missing")
            return checks

        if enc_meta.get("d_model") != dec_meta.get("d_model"):
            checks["d_model_match"] = False
            checks["mismatches"].append(
                f"d_model mismatch: encoder={enc_meta.get('d_model')} decoder={dec_meta.get('d_model')}"
            )
        if enc_meta.get("vocab_size") != dec_meta.get("vocab_size"):
            checks["vocab_size_match"] = False
            checks["mismatches"].append(
                f"vocab_size mismatch: encoder={enc_meta.get('vocab_size')} decoder={dec_meta.get('vocab_size')}"
            )
        if enc_meta.get("pad_token_id") != dec_meta.get("pad_token_id"):
            checks["pad_token_match"] = False
            checks["mismatches"].append(
                f"pad_token_id mismatch: encoder={enc_meta.get('pad_token_id')} decoder={dec_meta.get('pad_token_id')}"
            )
        if enc_meta.get("eos_token_id") != dec_meta.get("eos_token_id"):
            checks["eos_token_match"] = False
            checks["mismatches"].append(
                f"eos_token_id mismatch: encoder={enc_meta.get('eos_token_id')} decoder={dec_meta.get('eos_token_id')}"
            )

        checks["compatible"] = len(checks["mismatches"]) == 0
        return checks

    def encode_only(
        self,
        text: str | list[str],
        *,
        modality: str = "text",
        task_type: str | None = None,
        context: dict[str, Any] | None = None,
        max_length: int | None = None,
        save: bool = True,
    ) -> EncodedRepresentation:
        """Mode 1: Execute Encoder only without touching the Decoder."""
        return self.encoder_service.encode(
            text,
            modality=modality,
            task_type=task_type,
            context=context,
            max_length=max_length,
            save=save,
        )

    def decode_only(
        self,
        representation_id: str,
        **gen_kwargs: Any,
    ) -> dict[str, Any]:
        """Mode 2: Execute Decoder only from a saved representation ID."""
        return self.decoder_service.decode_by_id(representation_id, **gen_kwargs)

    def generate(
        self,
        text: str | list[str],
        *,
        modality: str = "text",
        task_type: str | None = None,
        context: dict[str, Any] | None = None,
        max_input_tokens: int | None = None,
        persist_representation: bool = True,
        **gen_kwargs: Any,
    ) -> dict[str, Any]:
        """Mode 3: Execute Input -> Encoder -> Representation -> Decoder -> Output."""
        if self.is_distributed:
            return self._generate_distributed(
                text,
                modality=modality,
                task_type=task_type,
                context=context,
                max_input_tokens=max_input_tokens,
                **gen_kwargs,
            )

        started = time.perf_counter()
        rep = self.encoder_service.encode(
            text,
            modality=modality,
            task_type=task_type,
            context=context,
            max_length=max_input_tokens,
            save=persist_representation,
        )
        # Validate runtime compatibility between the freshly encoded tensor and decoder
        compat = self.validate_compatibility()
        if compat["encoder_ready"] and compat["decoder_ready"] and not compat["compatible"]:
            raise CompatibilityError(
                f"Incompatible encoder/decoder configuration: {compat['mismatches']}",
                details=compat,
            )

        dec_result = self.decoder_service.decode_representation(rep, **gen_kwargs)
        total_ms = (time.perf_counter() - started) * 1000.0

        return {
            "mode": "combined",
            "execution_backend": "modular",
            "representation_id": rep.metadata.representation_id,
            "output_text": dec_result["output_text"],
            "outputs": dec_result["outputs"],
            "parsed_sections": dec_result["parsed_sections"],
            "encoder_metadata": rep.metadata.to_dict(),
            "decoder_model": dec_result["decoder_model"],
            "generated_tokens": dec_result["generated_tokens"],
            "encoder_latency_ms": rep.metadata.encoder_latency_ms,
            "decoder_latency_ms": dec_result["decoder_latency_ms"],
            "total_latency_ms": round(total_ms, 3),
        }

    def _generate_distributed(
        self,
        text: str | list[str],
        *,
        modality: str = "text",
        task_type: str | None = None,
        context: dict[str, Any] | None = None,
        max_input_tokens: int | None = None,
        **gen_kwargs: Any,
    ) -> dict[str, Any]:
        """Call independent Encoder (8001) and Decoder (8002) microservices over HTTP."""
        started = time.perf_counter()
        enc_url = f"{self.settings.resolved_encoder_url}/api/v1/encoder/encode"
        dec_url = f"{self.settings.resolved_decoder_url}/api/v1/decoder/decode"

        enc_payload: dict[str, Any] = {
            "modality": modality,
            "task_type": task_type,
            "context": context,
            "max_length": max_input_tokens,
        }
        if isinstance(text, list):
            enc_payload["texts"] = text
        else:
            enc_payload["text"] = text

        timeout = httpx.Timeout(self.settings.service_timeout_seconds)
        try:
            with httpx.Client(timeout=timeout) as client:
                enc_resp = client.post(enc_url, json=enc_payload)
                if enc_resp.status_code >= 400:
                    raise RemoteServiceError(
                        f"Encoder service error ({enc_resp.status_code}): {enc_resp.text}",
                        details={"url": enc_url, "status_code": enc_resp.status_code},
                    )
                enc_data = enc_resp.json()
                rep_id = enc_data["representation_id"]

                generation_payload = {
                    k: v
                    for k, v in gen_kwargs.items()
                    if k
                    in {
                        "max_new_tokens",
                        "min_new_tokens",
                        "num_beams",
                        "do_sample",
                        "temperature",
                        "top_p",
                        "top_k",
                        "repetition_penalty",
                        "no_repeat_ngram_size",
                        "length_penalty",
                    }
                    and v is not None
                }
                dec_payload: dict[str, Any] = {
                    "representation_id": rep_id,
                    "generation": generation_payload,
                    "skip_special_tokens": gen_kwargs.get("skip_special_tokens", True),
                    "parse_labels": gen_kwargs.get("parse_labels"),
                }
                dec_resp = client.post(dec_url, json=dec_payload)
                if dec_resp.status_code >= 400:
                    raise RemoteServiceError(
                        f"Decoder service error ({dec_resp.status_code}): {dec_resp.text}",
                        details={"url": dec_url, "status_code": dec_resp.status_code},
                    )
                dec_data = dec_resp.json()
        except httpx.RequestError as exc:
            raise RemoteServiceError(
                f"Failed to reach independent Encoder/Decoder microservice: {exc}",
                details={"encoder_url": enc_url, "decoder_url": dec_url},
            ) from exc

        total_ms = (time.perf_counter() - started) * 1000.0
        return {
            "mode": "combined",
            "execution_backend": "distributed",
            "representation_id": rep_id,
            "output_text": dec_data["output_text"],
            "outputs": dec_data["outputs"],
            "parsed_sections": dec_data.get("parsed_sections"),
            "encoder_metadata": enc_data["metadata"],
            "decoder_model": dec_data["decoder_model"],
            "generated_tokens": dec_data["generated_tokens"],
            "encoder_latency_ms": enc_data["metadata"]["encoder_latency_ms"],
            "decoder_latency_ms": dec_data["decoder_latency_ms"],
            "total_latency_ms": round(total_ms, 3),
        }

    def unload_all(self) -> None:
        self.encoder_service.unload()
        self.decoder_service.unload()
