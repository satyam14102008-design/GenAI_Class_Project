"""Shared pytest fixtures: fake ModelManager and synthetic media file generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.core.exceptions import RepresentationNotFoundError
from app.main import create_app
from app.pipeline.representation import RepresentationStore, build_encoded_representation


class _FakeEncoderService:
    def __init__(self, store: RepresentationStore) -> None:
        self.representation_store = store
        self.encode_calls: int = 0

    def encode(
        self,
        text: str | list[str],
        *,
        modality: str = "text",
        task_type: str | None = None,
        context: dict[str, Any] | None = None,
        max_length: int | None = None,
        save: bool = True,
    ):
        self.encode_calls += 1
        batch = len(text) if isinstance(text, list) else 1
        chars = sum(len(t) for t in text) if isinstance(text, list) else len(text)
        rep = build_encoded_representation(
            last_hidden_state=torch.zeros((batch, 6, 512), dtype=torch.float32),
            attention_mask=torch.ones((batch, 6), dtype=torch.long),
            pooled_output=torch.zeros((batch, 512), dtype=torch.float32),
            encoder_model="google/flan-t5-small + LoRA (fake)",
            encoder_version="2.0.0",
            tokenizer_name="google/flan-t5-small",
            vocab_size=32128,
            input_chars=chars,
            encoder_latency_ms=1.2,
            task_type=task_type,
            modality=modality,
            extra={"source_prompt": text if isinstance(text, str) else text[0]},
        )
        if save:
            self.representation_store.save(rep)
        return rep

    def delete_representation(self, representation_id: str) -> bool:
        return self.representation_store.delete(representation_id)

    def status(self) -> dict[str, Any]:
        return {
            "component": "encoder",
            "ready": True,
            "loaded": True,
            "model_path": "models/encoder",
            "device": {"active_device": "cpu", "cuda_available": False, "mps_built": False, "mps_available": False},
            "metadata": {"d_model": 512, "num_layers": 8, "vocab_size": 32128, "pad_token_id": 0, "eos_token_id": 1},
        }


class _FakeDecoderService:
    def __init__(self, store: RepresentationStore, manager: "FakeModelManager") -> None:
        self.representation_store = store
        self._manager = manager
        self.decode_calls: int = 0

    def decode_by_id(self, representation_id: str, **kwargs: Any) -> dict[str, Any]:
        rep = self.representation_store.load(representation_id, verify_checksum=True)
        return self.decode_representation(rep, **kwargs)

    def decode_representation(self, rep: Any, **kwargs: Any) -> dict[str, Any]:
        self.decode_calls += 1
        prompt = str(rep.metadata.extra.get("source_prompt", ""))
        text = self._manager.generate_text(prompt)
        outputs = [text for _ in range(rep.metadata.batch_size)]
        return {
            "representation_id": rep.metadata.representation_id,
            "output_text": text,
            "outputs": outputs,
            "parsed_sections": None,
            "generated_tokens": [len(text.split()) for _ in outputs],
            "decoder_latency_ms": 2.4,
            "decoder_model": "split[google/flan-t5-small + LoRA (fake)]",
            "generation_params": {"num_beams": kwargs.get("num_beams", 2), "do_sample": kwargs.get("do_sample", False)},
        }

    def status(self) -> dict[str, Any]:
        return {
            "component": "decoder",
            "ready": True,
            "loaded": True,
            "model_path": "models/decoder",
            "device": {"active_device": "cpu", "cuda_available": False, "mps_built": False, "mps_available": False},
            "metadata": {"d_model": 512, "num_layers": 8, "vocab_size": 32128, "pad_token_id": 0, "eos_token_id": 1},
        }


class _FakePipeline:
    def __init__(self, enc: _FakeEncoderService, dec: _FakeDecoderService) -> None:
        self.encoder_service = enc
        self.decoder_service = dec
        self.representation_store = enc.representation_store

    def generate(self, text: str | list[str], **kwargs: Any) -> dict[str, Any]:
        rep = self.encoder_service.encode(
            text,
            modality=kwargs.get("modality", "text"),
            task_type=kwargs.get("task_type"),
            context=kwargs.get("context"),
            save=kwargs.get("persist_representation", True),
        )
        dec = self.decoder_service.decode_representation(rep, **kwargs)
        return {
            "mode": "combined",
            "execution_backend": "modular",
            "representation_id": rep.metadata.representation_id,
            "output_text": dec["output_text"],
            "outputs": dec["outputs"],
            "parsed_sections": dec["parsed_sections"],
            "encoder_metadata": rep.metadata.to_dict(),
            "decoder_model": dec["decoder_model"],
            "generated_tokens": dec["generated_tokens"],
            "encoder_latency_ms": rep.metadata.encoder_latency_ms,
            "decoder_latency_ms": dec["decoder_latency_ms"],
            "total_latency_ms": round(rep.metadata.encoder_latency_ms + dec["decoder_latency_ms"], 3),
        }

    def validate_compatibility(self) -> dict[str, Any]:
        return {"compatible": True, "encoder_ready": True, "decoder_ready": True, "mismatches": []}


class FakeModelManager:
    """Deterministic lightweight stand-in for ModelManager in fast unit/API tests."""

    def __init__(self, store_dir: Path | None = None) -> None:
        self.generate_calls: list[str] = []
        self.caption_calls: int = 0
        self.transcribe_calls: int = 0
        self._mcq_counter = 0
        store = RepresentationStore(store_dir or Path("."), persist_to_disk=False, max_cache_size=32, ttl_seconds=600)
        self.representation_store = store
        self.encoder_service = _FakeEncoderService(store)
        self.decoder_service = _FakeDecoderService(store, self)
        self.pipeline = _FakePipeline(self.encoder_service, self.decoder_service)

    def active_t5_label(self) -> str:
        return "google/flan-t5-small + LoRA (fake)"

    def status(self) -> dict[str, Any]:
        return {
            "execution_mode": "modular",
            "device": {"active_device": "cpu", "cuda_available": False, "mps_built": True, "mps_available": False},
            "compatibility": {"compatible": True, "encoder_ready": True, "decoder_ready": True, "mismatches": []},
            "encoder": self.encoder_service.status(),
            "decoder": self.decoder_service.status(),
            "flan_t5": {"model": "google/flan-t5-small", "loaded": True, "lora_adapter_present": True, "lora_loaded": True},
            "blip": {"model": "Salesforce/blip-image-captioning-base", "loaded": True},
            "whisper": {"model": "openai/whisper-tiny", "loaded": True},
            "representation_store": self.representation_store.stats(),
        }

    def generate_text(self, prompt: str, **_: Any) -> str:
        self.generate_calls.append(prompt)
        if "[Task: Text Tutoring" in prompt:
            return "Recursion solves a problem by calling itself on smaller inputs until reaching a base case."
        if "[Task: Image Analysis" in prompt:
            return "This diagram shows the main components clearly for a learner."
        if "[Task: Audio Answer Evaluation" in prompt:
            return (
                "Assessment: Correct\n"
                "Feedback: Good explanation covering the core mechanism clearly.\n"
                "Key Concept: Energy conservation across transformations."
            )
        if "[Task: Video Analysis" in prompt:
            return (
                "Summary: The video demonstrates step-by-step visual changes across frames.\n"
                "Key Concepts: State progression; cause and effect.\n"
                "Explanation: Each frame advances the core scientific concept sequentially."
            )
        if "[Task: Document Analysis" in prompt:
            return (
                "Summary: The PDF explains photosynthesis in plant chloroplasts.\n"
                "Key Takeaways: Light energy converts CO2 and water into glucose and oxygen.\n"
                "Explanation: Chlorophyll captures light to power sugar synthesis."
            )
        if "[Task: Mock Test Generation" in prompt:
            self._mcq_counter += 1
            n = self._mcq_counter
            return (
                f"Q1: Question {n} about the topic?\n"
                "A) First option\n"
                "B) Correct option\n"
                "C) Third option\n"
                "D) Fourth option\n"
                "Answer: B\n"
                "Explanation: Option B directly satisfies the core definition."
            )
        if "[Task: Knowledge Gap Identification" in prompt:
            return (
                "Missing Concepts: Common denominator conversion\n"
                "Misconceptions: Adding denominators directly across fractions\n"
                "Next Steps: Practice finding least common multiples before adding."
            )
        return "Generic educational response."

    def caption_image(self, image: Image.Image, prompt: str | None = None, max_new_tokens: int = 64) -> str:
        self.caption_calls += 1
        return f"a diagram image of size {image.size[0]}x{image.size[1]}"

    def transcribe_audio(self, audio_array: np.ndarray, sampling_rate: int = 16000) -> str:
        self.transcribe_calls += 1
        return "Energy cannot be created or destroyed, only transformed from one form to another."

    def unload_all(self) -> None:
        return None


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        device="cpu",
        max_image_size_mb=1,
        max_audio_size_mb=1,
        max_video_size_mb=2,
        max_pdf_size_mb=1,
        max_pdf_pages=5,
        video_sample_fps=1.0,
        video_max_frames=3,
    )


@pytest.fixture()
def fake_models(tmp_path: Path) -> FakeModelManager:
    return FakeModelManager(store_dir=tmp_path / "reps")


@pytest.fixture()
def api_client(test_settings: Settings, fake_models: FakeModelManager) -> TestClient:
    app = create_app(settings=test_settings, model_manager=fake_models)  # type: ignore[arg-type]
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def sample_png_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "sample.png"
    img = Image.new("RGB", (64, 64), color=(40, 120, 200))
    img.save(path, format="PNG")
    return path.read_bytes()


@pytest.fixture()
def sample_wav_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "sample.wav"
    sr = 16000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    tone = 0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(str(path), tone, sr)
    return path.read_bytes()


@pytest.fixture()
def sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    )
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def blank_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def sample_mp4_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (64, 64))
    for idx in range(20):
        frame = np.full((64, 64, 3), fill_value=(idx * 10) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.read_bytes()
