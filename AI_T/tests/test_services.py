"""Unit tests for media processing, multimodal adapters, services, and standalone microservices."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.exceptions import EmptyContentError, MediaProcessingError
from app.decoder.service import create_decoder_app
from app.encoder.service import create_encoder_app
from app.pipeline.representation import RepresentationStore
from app.schemas.common import DifficultyLevel
from app.schemas.tutor import KnowledgeGapRequest, MockTestRequest, TextTutorRequest
from app.services.audio_evaluator import AudioEvaluatorService, load_audio_mono_16k
from app.services.document_analyzer import DocumentAnalyzerService, extract_pdf_text
from app.services.image_analyzer import ImageAnalyzerService
from app.services.knowledge_gap import KnowledgeGapService
from app.services.mock_test import MockTestService
from app.services.text_tutor import TextTutorService
from app.services.video_analyzer import VideoAnalyzerService, extract_video_frames
from tests.conftest import FakeModelManager


def test_extract_pdf_text_and_scanned_pdf_error(tmp_path: Path, sample_pdf_bytes: bytes, blank_pdf_bytes: bytes) -> None:
    good_pdf = tmp_path / "good.pdf"
    good_pdf.write_bytes(sample_pdf_bytes)
    total, processed, text = extract_pdf_text(good_pdf, max_pages=5)
    assert total == 1
    assert processed == 1
    assert "Photosynthesis" in text

    scanned_pdf = tmp_path / "blank.pdf"
    scanned_pdf.write_bytes(blank_pdf_bytes)
    with pytest.raises(EmptyContentError):
        extract_pdf_text(scanned_pdf, max_pages=5)


def test_extract_video_frames_from_mp4(tmp_path: Path, sample_mp4_bytes: bytes) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(sample_mp4_bytes)
    duration, frames = extract_video_frames(video_path, sample_fps=1.0, max_frames=3)
    assert duration > 0
    assert 1 <= len(frames) <= 3


def test_load_audio_mono_16k(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    wav_path = tmp_path / "voice.wav"
    wav_path.write_bytes(sample_wav_bytes)
    arr = load_audio_mono_16k(wav_path)
    assert len(arr) > 0
    assert arr.ndim == 1


def test_image_analyzer_rejects_corrupt_bytes(tmp_path: Path, fake_models: FakeModelManager) -> None:
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not a real png image")
    service = ImageAnalyzerService(fake_models)  # type: ignore[arg-type]
    with pytest.raises(MediaProcessingError):
        service.analyze(bad_img, filename="corrupt.png", level=DifficultyLevel.BEGINNER)


def test_all_seven_services_with_fake_models(
    tmp_path: Path,
    fake_models: FakeModelManager,
    test_settings: Settings,
    sample_png_bytes: bytes,
    sample_wav_bytes: bytes,
    sample_mp4_bytes: bytes,
    sample_pdf_bytes: bytes,
) -> None:
    text_res = TextTutorService(fake_models).answer(  # type: ignore[arg-type]
        TextTutorRequest(question="What is recursion?", level=DifficultyLevel.INTERMEDIATE)
    )
    assert "Recursion" in text_res.answer

    img_path = tmp_path / "img.png"
    img_path.write_bytes(sample_png_bytes)
    img_res = ImageAnalyzerService(fake_models).analyze(  # type: ignore[arg-type]
        img_path, filename="img.png", level=DifficultyLevel.BEGINNER
    )
    assert "64x64" in img_res.visual_caption

    wav_path = tmp_path / "ans.wav"
    wav_path.write_bytes(sample_wav_bytes)
    aud_res = AudioEvaluatorService(fake_models).evaluate(  # type: ignore[arg-type]
        wav_path, filename="ans.wav", question="State conservation of energy", level=DifficultyLevel.BEGINNER
    )
    assert aud_res.assessment == "Correct"

    vid_path = tmp_path / "clip.mp4"
    vid_path.write_bytes(sample_mp4_bytes)
    vid_res = VideoAnalyzerService(fake_models, test_settings).analyze(  # type: ignore[arg-type]
        vid_path, filename="clip.mp4", level=DifficultyLevel.BEGINNER
    )
    assert vid_res.frames_analyzed >= 1

    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(sample_pdf_bytes)
    doc_res = DocumentAnalyzerService(fake_models, test_settings).analyze(  # type: ignore[arg-type]
        pdf_path, filename="notes.pdf", level=DifficultyLevel.BEGINNER
    )
    assert doc_res.page_count == 1

    test_res = MockTestService(fake_models).generate(  # type: ignore[arg-type]
        MockTestRequest(topic="Algebra", level=DifficultyLevel.BEGINNER, num_questions=2)
    )
    assert len(test_res.questions) == 2

    gap_res = KnowledgeGapService(fake_models).analyze(  # type: ignore[arg-type]
        KnowledgeGapRequest(
            topic="Fractions",
            student_response="1/2 + 1/3 = 2/5",
            level=DifficultyLevel.BEGINNER,
        )
    )
    assert "Common denominator" in gap_res.missing_concepts


def test_independent_encoder_and_decoder_microservices(tmp_path: Path, fake_models: FakeModelManager) -> None:
    """Verify standalone Encoder (8001) and Decoder (8002) apps run independently via shared store."""
    settings = Settings(device="cpu", representation_store_path=tmp_path / "shared_reps", persist_representations=True)
    shared_store = RepresentationStore(tmp_path / "shared_reps", persist_to_disk=True)
    fake_models.encoder_service.representation_store = shared_store
    fake_models.decoder_service.representation_store = shared_store

    enc_app = create_encoder_app(settings=settings, encoder_service=fake_models.encoder_service)  # type: ignore[arg-type]
    dec_app = create_decoder_app(settings=settings, decoder_service=fake_models.decoder_service)  # type: ignore[arg-type]

    # Encoder app exposes ONLY encoder routes (no decoder routes)
    enc_paths = set(enc_app.openapi()["paths"].keys())
    assert "/api/v1/encoder/encode" in enc_paths
    assert "/api/v1/decoder/decode" not in enc_paths

    # Decoder app exposes ONLY decoder routes (no encoder routes)
    dec_paths = set(dec_app.openapi()["paths"].keys())
    assert "/api/v1/decoder/decode" in dec_paths
    assert "/api/v1/encoder/encode" not in dec_paths

    with TestClient(enc_app) as enc_client:
        assert enc_client.get("/api/v1/encoder/health").status_code == 200
        e_resp = enc_client.post(
            "/api/v1/encoder/encode",
            json={"text": "[Task: Text Tutoring | Level: beginner]\nExplain gravity."},
        )
        assert e_resp.status_code == 200
        rep_id = e_resp.json()["representation_id"]

    with TestClient(dec_app) as dec_client:
        assert dec_client.get("/api/v1/decoder/health").status_code == 200
        d_resp = dec_client.post(
            "/api/v1/decoder/decode",
            json={"representation_id": rep_id, "generation": {"max_new_tokens": 32}},
        )
        assert d_resp.status_code == 200
        assert d_resp.json()["encoder_invoked"] is False
        assert "Recursion" in d_resp.json()["output_text"]
