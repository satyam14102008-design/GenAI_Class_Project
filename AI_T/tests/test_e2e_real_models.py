"""Real-model end-to-end tests verifying separated Encoder/Decoder checkpoints and parity.

Run with:
  $env:RUN_REAL_MODEL_TESTS="1"; python -m pytest tests/test_e2e_real_models.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.decoder.model import IndependentT5Decoder
from app.encoder.model import IndependentT5Encoder
from app.main import create_app
from training.checkpoint_utils import validate_checkpoint_pair

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL_TESTS") != "1",
    reason="Set RUN_REAL_MODEL_TESTS=1 to run full local separated-model E2E tests.",
)


def test_real_split_checkpoints_are_separated_and_compatible() -> None:
    enc_dir = PROJECT_ROOT / "models" / "encoder"
    dec_dir = PROJECT_ROOT / "models" / "decoder"
    compat = validate_checkpoint_pair(enc_dir, dec_dir)
    assert compat["compatible"] is True, compat

    enc = IndependentT5Encoder.from_pretrained(enc_dir).eval()
    dec = IndependentT5Decoder.from_pretrained(dec_dir).eval()
    enc.assert_no_decoder_weights()
    dec.assert_no_encoder_weights()
    assert enc.d_model == dec.d_model == 512
    assert enc.vocab_size == dec.vocab_size == 32128


def test_real_encoder_decoder_and_tutor_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        device="auto",
        local_files_only=True,
        representation_store_path=tmp_path / "reps",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # Encoder-only mode
        enc_resp = client.post(
            "/api/v1/encoder/encode",
            json={
                "text": "[Task: Text Tutoring | Level: beginner]\nWhat is photosynthesis?",
                "modality": "text",
                "task_type": "text_tutoring",
                "return_pooled_preview": True,
            },
        )
        assert enc_resp.status_code == 200
        enc_data = enc_resp.json()
        rep_id = enc_data["representation_id"]
        assert enc_data["decoder_invoked"] is False
        assert enc_data["metadata"]["hidden_dim"] == 512

        # Confirm only encoder loaded in memory
        models_after_enc = client.get("/api/v1/models/info").json()
        assert models_after_enc["encoder"]["loaded"] is True
        assert models_after_enc["decoder"]["loaded"] is False

        # Decoder-only mode using saved representation ID
        dec_resp = client.post(
            "/api/v1/decoder/decode",
            json={
                "representation_id": rep_id,
                "generation": {"max_new_tokens": 64, "num_beams": 1, "do_sample": False},
            },
        )
        assert dec_resp.status_code == 200
        dec_data = dec_resp.json()
        assert dec_data["encoder_invoked"] is False
        assert len(dec_data["output_text"]) > 5

        # Combined pipeline produces identical deterministic output
        pipe_resp = client.post(
            "/api/v1/pipeline/generate",
            json={
                "text": "[Task: Text Tutoring | Level: beginner]\nWhat is photosynthesis?",
                "modality": "text",
                "task_type": "text_tutoring",
                "generation": {"max_new_tokens": 64, "num_beams": 1, "do_sample": False},
            },
        )
        assert pipe_resp.status_code == 200
        assert pipe_resp.json()["output_text"] == dec_data["output_text"]

        # Text tutoring endpoint through separated pipeline
        tutor_resp = client.post(
            "/api/v1/tutor/text",
            json={"question": "What is photosynthesis?", "level": "beginner", "subject": "Biology"},
        )
        assert tutor_resp.status_code == 200
        assert len(tutor_resp.json()["answer"]) > 5
        assert "split-encoder-decoder" in tutor_resp.json()["model_used"]

        # Mock test & knowledge gap endpoints through separated pipeline
        mt_resp = client.post(
            "/api/v1/tutor/mock-test",
            json={"topic": "Photosynthesis", "level": "beginner", "num_questions": 1},
        )
        assert mt_resp.status_code == 200
        assert len(mt_resp.json()["raw_outputs"]) == 1

        kg_resp = client.post(
            "/api/v1/tutor/knowledge-gaps",
            json={
                "topic": "Fractions",
                "student_response": "To add 1/3 + 1/4, add tops and bottoms to get 2/7.",
                "level": "beginner",
            },
        )
        assert kg_resp.status_code == 200
        assert len(kg_resp.json()["missing_concepts"]) > 3
