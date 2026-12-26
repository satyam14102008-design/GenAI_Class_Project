"""Thread-safe lazy singleton manager for separated Encoder/Decoder pipeline, BLIP, and Whisper."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from app.config import Settings, get_settings
from app.core.device import empty_device_cache, get_device_info, resolve_device
from app.core.exceptions import ModelLoadError
from app.decoder.service import DecoderService
from app.encoder.service import EncoderService
from app.pipeline.orchestrator import EncoderDecoderPipeline
from app.pipeline.representation import RepresentationStore

logger = logging.getLogger(__name__)


class ModelManager:
    """Coordinates lazy loading for the independent Encoder, independent Decoder, BLIP, and Whisper.

    Text generation routes strictly through the separated Encoder -> Hidden States -> Decoder
    pipeline (supporting both local modular execution and distributed HTTP services).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pipeline: EncoderDecoderPipeline | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.device = resolve_device(self.settings.device)
        self._lock = threading.RLock()

        if pipeline is not None:
            self.pipeline = pipeline
            self.representation_store = pipeline.representation_store
            self.encoder_service = pipeline.encoder_service
            self.decoder_service = pipeline.decoder_service
        else:
            self.representation_store = RepresentationStore(
                self.settings.representation_store_path,
                max_cache_size=self.settings.representation_cache_size,
                ttl_seconds=self.settings.representation_ttl_seconds,
                persist_to_disk=self.settings.persist_representations,
            )
            self.encoder_service = EncoderService(
                self.settings,
                representation_store=self.representation_store,
            )
            self.decoder_service = DecoderService(
                self.settings,
                representation_store=self.representation_store,
            )
            self.pipeline = EncoderDecoderPipeline(
                self.settings,
                encoder_service=self.encoder_service,
                decoder_service=self.decoder_service,
                representation_store=self.representation_store,
            )

        self._blip_processor: Any = None
        self._blip_model: Any = None

        self._whisper_processor: Any = None
        self._whisper_model: Any = None

    def ensure_blip_loaded(self) -> tuple[Any, Any]:
        """Lazily load BLIP image captioning processor and model."""
        with self._lock:
            if self._blip_model is not None and self._blip_processor is not None:
                return self._blip_processor, self._blip_model

            try:
                blip_name = self.settings.blip_model_name
                local_only = self.settings.local_files_only
                logger.info("Loading BLIP model '%s' on %s.", blip_name, self.device.type)
                processor = BlipProcessor.from_pretrained(blip_name, local_files_only=local_only)
                model = BlipForConditionalGeneration.from_pretrained(
                    blip_name,
                    dtype=torch.float32,
                    local_files_only=local_only,
                )
                model.to(self.device)
                model.eval()
                self._blip_processor = processor
                self._blip_model = model
                return self._blip_processor, self._blip_model
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load BLIP model: {exc}",
                    details={"model": self.settings.blip_model_name},
                ) from exc

    def ensure_whisper_loaded(self) -> tuple[Any, Any]:
        """Lazily load Whisper processor and model."""
        with self._lock:
            if self._whisper_model is not None and self._whisper_processor is not None:
                return self._whisper_processor, self._whisper_model

            try:
                whisper_name = self.settings.whisper_model_name
                local_only = self.settings.local_files_only
                logger.info("Loading Whisper model '%s' on %s.", whisper_name, self.device.type)
                processor = WhisperProcessor.from_pretrained(whisper_name, local_files_only=local_only)
                model = WhisperForConditionalGeneration.from_pretrained(
                    whisper_name,
                    dtype=torch.float32,
                    local_files_only=local_only,
                )
                model.to(self.device)
                model.eval()
                self._whisper_processor = processor
                self._whisper_model = model
                return self._whisper_processor, self._whisper_model
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load Whisper model: {exc}",
                    details={"model": self.settings.whisper_model_name},
                ) from exc

    def _move_with_cpu_fallback(self, model: Any, fn: Any) -> Any:
        """Run inference and fall back to CPU if a GPU/MPS runtime error occurs."""
        try:
            return fn(self.device)
        except RuntimeError as exc:
            if self.device.type in ("cuda", "mps"):
                logger.warning(
                    "%s runtime error (%s); retrying inference on CPU.",
                    self.device.type,
                    exc,
                )
                cpu = torch.device("cpu")
                model.to(cpu)
                self.device = cpu
                return fn(cpu)
            raise

    def generate_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_beams: int = 2,
        repetition_penalty: float | None = None,
        no_repeat_ngram_size: int | None = None,
        modality: str = "text",
        task_type: str | None = None,
        persist_representation: bool = False,
    ) -> str:
        """Generate text through the separated Independent Encoder -> Independent Decoder pipeline."""
        result = self.pipeline.generate(
            prompt,
            modality=modality,
            task_type=task_type,
            max_input_tokens=self.settings.max_input_tokens,
            max_new_tokens=max_new_tokens or self.settings.max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            persist_representation=persist_representation,
        )
        return str(result["output_text"]).strip()

    def caption_image(self, image: Image.Image, prompt: str | None = None, max_new_tokens: int = 64) -> str:
        """Generate a visual caption for an image using BLIP."""
        processor, model = self.ensure_blip_loaded()
        rgb_image = image.convert("RGB")

        def _run(dev: torch.device) -> str:
            if prompt:
                inputs = processor(images=rgb_image, text=prompt, return_tensors="pt").to(dev)
            else:
                inputs = processor(images=rgb_image, return_tensors="pt").to(dev)
            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
            return processor.decode(output_ids[0], skip_special_tokens=True).strip()

        return self._move_with_cpu_fallback(model, _run)

    def transcribe_audio(self, audio_array: np.ndarray, sampling_rate: int = 16000) -> str:
        """Transcribe 16 kHz mono audio array using local Whisper."""
        processor, model = self.ensure_whisper_loaded()

        def _run(dev: torch.device) -> str:
            features = processor(
                audio_array,
                sampling_rate=sampling_rate,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_features = features.input_features.to(dev)
            attention_mask = features.attention_mask.to(dev) if hasattr(features, "attention_mask") else None
            gen_kwargs: dict[str, Any] = {"language": "en", "task": "transcribe"}
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask
            with torch.inference_mode():
                predicted_ids = model.generate(input_features, **gen_kwargs)
            text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            return text.strip()

        return self._move_with_cpu_fallback(model, _run)

    def active_t5_label(self) -> str:
        enc_meta = self.encoder_service.status().get("metadata") or {}
        src = enc_meta.get("weight_source") or self.settings.base_model_name
        mode = self.settings.execution_mode
        return f"split-encoder-decoder[{mode}] ({src})"

    def status(self) -> dict[str, Any]:
        """Return model loading, separation compatibility, and device diagnostics."""
        enc_status = self.encoder_service.status()
        dec_status = self.decoder_service.status()
        compat = self.pipeline.validate_compatibility()
        return {
            "execution_mode": self.settings.execution_mode,
            "device": get_device_info(self.device),
            "compatibility": compat,
            "encoder": enc_status,
            "decoder": dec_status,
            # Backwards-compatible summary block for GET /health callers
            "flan_t5": {
                "model": self.settings.base_model_name,
                "architecture": "separated_encoder_decoder",
                "loaded": bool(enc_status["loaded"] and dec_status["loaded"]),
                "encoder_loaded": bool(enc_status["loaded"]),
                "decoder_loaded": bool(dec_status["loaded"]),
                "lora_adapter_present": bool(
                    (self.settings.lora_adapter_path / "adapter_config.json").exists()
                ),
                "lora_loaded": bool((enc_status.get("metadata") or {}).get("lora_merged", False)),
            },
            "blip": {
                "model": self.settings.blip_model_name,
                "loaded": self._blip_model is not None,
            },
            "whisper": {
                "model": self.settings.whisper_model_name,
                "loaded": self._whisper_model is not None,
            },
            "representation_store": self.representation_store.stats(),
        }

    def unload_all(self) -> None:
        """Release all model references on application shutdown."""
        with self._lock:
            self.pipeline.unload_all()
            self._blip_model = None
            self._blip_processor = None
            self._whisper_model = None
            self._whisper_processor = None
            empty_device_cache(self.device)
