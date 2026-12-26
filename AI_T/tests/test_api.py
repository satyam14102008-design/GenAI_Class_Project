"""End-to-end FastAPI endpoint tests covering all 7 AI Tutor features + 6 new split-architecture endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import FakeModelManager


def test_root_redirects_to_docs(api_client: TestClient) -> None:
    resp = api_client.get("/", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == "/docs"


def test_openapi_has_separate_swagger_sections(api_client: TestClient) -> None:
    schema = api_client.get("/openapi.json").json()
    tag_names = [t["name"] for t in schema.get("tags", [])]
    assert "Encoder" in tag_names
    assert "Decoder" in tag_names
    assert "Combined Pipeline" in tag_names
    assert "AI Tutor" in tag_names
    assert "Models & Diagnostics" in tag_names

    paths = schema["paths"]
    for required in (
        "/api/v1/encoder/encode",
        "/api/v1/decoder/decode",
        "/api/v1/pipeline/generate",
        "/api/v1/encoder/health",
        "/api/v1/decoder/health",
        "/api/v1/models/info",
        "/api/v1/tutor/text",
        "/api/v1/tutor/image",
        "/api/v1/tutor/audio",
        "/api/v1/tutor/video",
        "/api/v1/tutor/document",
        "/api/v1/tutor/mock-test",
        "/api/v1/tutor/knowledge-gaps",
    ):
        assert required in paths


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "flan_t5" in data["models"]
    assert "blip" in data["models"]
    assert "whisper" in data["models"]


def test_encoder_decoder_and_pipeline_endpoints(
    api_client: TestClient,
    fake_models: FakeModelManager,
) -> None:
    # Encoder health
    eh = api_client.get("/api/v1/encoder/health")
    assert eh.status_code == 200
    assert eh.json()["component"] == "encoder"
    assert eh.json()["ready"] is True

    # Decoder health
    dh = api_client.get("/api/v1/decoder/health")
    assert dh.status_code == 200
    assert dh.json()["component"] == "decoder"
    assert dh.json()["ready"] is True

    # Models diagnostics
    info = api_client.get("/api/v1/models/info")
    assert info.status_code == 200
    assert info.json()["compatibility"]["compatible"] is True

    # 1. Encoder-only encode
    enc_resp = api_client.post(
        "/api/v1/encoder/encode",
        json={
            "text": "[Task: Text Tutoring | Level: beginner]\nExplain recursion.",
            "modality": "text",
            "task_type": "text_tutoring",
            "return_pooled_preview": True,
        },
    )
    assert enc_resp.status_code == 200
    enc_body = enc_resp.json()
    assert enc_body["mode"] == "encoder_only"
    assert enc_body["decoder_invoked"] is False
    assert len(enc_body["pooled_preview"]) == 8
    rep_id = enc_body["representation_id"]
    assert fake_models.encoder_service.encode_calls == 1
    assert fake_models.decoder_service.decode_calls == 0

    # Inspect metadata without re-encoding
    meta_resp = api_client.get(f"/api/v1/encoder/representations/{rep_id}")
    assert meta_resp.status_code == 200
    assert meta_resp.json()["representation_id"] == rep_id

    # 2. Decoder-only decode from saved representation ID (does NOT invoke encoder!)
    dec_resp = api_client.post(
        "/api/v1/decoder/decode",
        json={
            "representation_id": rep_id,
            "generation": {"max_new_tokens": 64, "num_beams": 2, "do_sample": False},
        },
    )
    assert dec_resp.status_code == 200
    dec_body = dec_resp.json()
    assert dec_body["mode"] == "decoder_only"
    assert dec_body["encoder_invoked"] is False
    assert "Recursion" in dec_body["output_text"]
    assert fake_models.encoder_service.encode_calls == 1
    assert fake_models.decoder_service.decode_calls == 1

    # Delete stored representation
    del_resp = api_client.delete(f"/api/v1/encoder/representations/{rep_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # Decoding missing representation returns 404
    missing_resp = api_client.post("/api/v1/decoder/decode", json={"representation_id": rep_id})
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"] == "representation_not_found"

    # 3. Combined pipeline endpoint
    pipe_resp = api_client.post(
        "/api/v1/pipeline/generate",
        json={
            "text": "[Task: Text Tutoring | Level: beginner]\nExplain recursion.",
            "modality": "text",
            "task_type": "text_tutoring",
            "generation": {"max_new_tokens": 64, "num_beams": 1, "do_sample": False},
        },
    )
    assert pipe_resp.status_code == 200
    pipe_body = pipe_resp.json()
    assert pipe_body["mode"] == "combined"
    assert pipe_body["execution_backend"] == "modular"
    assert "Recursion" in pipe_body["output_text"]
    assert fake_models.encoder_service.encode_calls == 2
    assert fake_models.decoder_service.decode_calls == 2


def test_text_tutor_endpoint(api_client: TestClient, fake_models: FakeModelManager) -> None:
    resp = api_client.post(
        "/api/v1/tutor/text",
        json={"question": "Explain recursion in Python.", "level": "intermediate", "subject": "Computer Science"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["level"] == "intermediate"
    assert "Recursion" in body["answer"]
    assert len(fake_models.generate_calls) == 1


def test_image_analysis_endpoint(api_client: TestClient, sample_png_bytes: bytes) -> None:
    resp = api_client.post(
        "/api/v1/tutor/image",
        data={"level": "beginner", "question": "What does this diagram show?"},
        files={"file": ("diagram.png", sample_png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "diagram.png"
    assert "64x64" in body["visual_caption"]
    assert "BLIP" in body["limitations"]


def test_audio_evaluation_endpoint(api_client: TestClient, sample_wav_bytes: bytes) -> None:
    resp = api_client.post(
        "/api/v1/tutor/audio",
        data={"question": "Explain conservation of energy.", "level": "beginner"},
        files={"file": ("answer.wav", sample_wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["assessment"] == "Correct"
    assert "Energy cannot be created" in body["transcript"]


def test_video_analysis_endpoint(api_client: TestClient, sample_mp4_bytes: bytes) -> None:
    resp = api_client.post(
        "/api/v1/tutor/video",
        data={"level": "beginner", "question": "What happens across these frames?"},
        files={"file": ("lesson.mp4", sample_mp4_bytes, "video/mp4")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["frames_analyzed"] >= 1
    assert len(body["frame_observations"]) == body["frames_analyzed"]


def test_document_analysis_endpoint(api_client: TestClient, sample_pdf_bytes: bytes) -> None:
    resp = api_client.post(
        "/api/v1/tutor/document",
        data={"level": "beginner", "question": "What does photosynthesis do?"},
        files={"file": ("biology.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["page_count"] == 1
    assert body["extracted_chars"] > 20
    assert "Photosynthesis" in body["summary"] or "chloroplasts" in body["summary"]


def test_mock_test_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/v1/tutor/mock-test",
        json={"topic": "Python Lists", "level": "beginner", "num_questions": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["requested_questions"] == 3
    assert len(body["questions"]) == 3
    assert body["questions"][0]["correct_answer"] in {"A", "B", "C", "D"}


def test_knowledge_gap_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/v1/tutor/knowledge-gaps",
        json={
            "topic": "Fractions",
            "student_response": "To add 1/3 and 1/4, add tops and bottoms to get 2/7.",
            "level": "beginner",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "Common denominator" in body["missing_concepts"]
    assert "Adding denominators" in body["misconceptions"]


def test_error_handling_validation_and_limits(api_client: TestClient, blank_pdf_bytes: bytes) -> None:
    bad_ext = api_client.post(
        "/api/v1/tutor/image",
        data={"level": "beginner"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"] == "unsupported_file"

    empty_file = api_client.post(
        "/api/v1/tutor/image",
        data={"level": "beginner"},
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    huge_file = api_client.post(
        "/api/v1/tutor/image",
        data={"level": "beginner"},
        files={"file": ("huge.png", b"a" * (1024 * 1024 + 64), "image/png")},
    )
    assert huge_file.status_code == 413
    assert huge_file.json()["error"] == "file_too_large"

    scanned = api_client.post(
        "/api/v1/tutor/document",
        data={"level": "beginner"},
        files={"file": ("scanned.pdf", blank_pdf_bytes, "application/pdf")},
    )
    assert scanned.status_code == 422
    assert scanned.json()["error"] == "empty_content"

    invalid_json = api_client.post(
        "/api/v1/tutor/mock-test",
        json={"topic": "A", "level": "expert", "num_questions": 99},
    )
    assert invalid_json.status_code == 422
    assert invalid_json.json()["error"] == "validation_error"

    invalid_encode = api_client.post("/api/v1/encoder/encode", json={})
    assert invalid_encode.status_code == 422


def test_clean_predict_and_generate_endpoints(api_client: TestClient) -> None:
    class _FakePredictor:
        def predict(self, text: str, *, top_k: int = 5) -> dict:
            return {"input": text, "predictions": ["sunlight", "light", "energy", "water", "carbon"][:top_k]}

    class _FakeGenerator:
        def generate(self, text: str, *, max_new_tokens: int = 50, temperature: float = 0.7, top_p: float = 0.9) -> dict:
            return {
                "input_prompt": text,
                "generated_text": f"{text} plants turn sunlight into glucose and oxygen.",
                "model": "Fine-Tuned GPT-2 Decoder",
            }

    api_client.app.state.bert_predictor = _FakePredictor()  # type: ignore[union-attr]
    api_client.app.state.gpt2_generator = _FakeGenerator()  # type: ignore[union-attr]

    p_resp = api_client.post("/predict", json={"text": "Photosynthesis converts [MASK] into glucose."})
    assert p_resp.status_code == 200
    p_data = p_resp.json()
    assert p_data["input"] == "Photosynthesis converts [MASK] into glucose."
    assert p_data["predictions"] == ["sunlight", "light", "energy", "water", "carbon"]

    g_resp = api_client.post("/generate", json={"text": "Photosynthesis is the process by which"})
    assert g_resp.status_code == 200
    g_data = g_resp.json()
    assert g_data["input_prompt"] == "Photosynthesis is the process by which"
    assert g_data["model"] == "Fine-Tuned GPT-2 Decoder"
    assert "glucose" in g_data["generated_text"]
