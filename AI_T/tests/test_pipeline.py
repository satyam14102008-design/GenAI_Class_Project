"""Tests for representation serialization, safety, pipeline modes, and compatibility checks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from app.config import Settings
from app.core.exceptions import (
    CompatibilityError,
    RepresentationIntegrityError,
    RepresentationNotFoundError,
)
from app.decoder.model import IndependentT5Decoder
from app.encoder.model import IndependentT5Encoder
from app.pipeline.orchestrator import EncoderDecoderPipeline
from app.pipeline.representation import RepresentationStore, build_encoded_representation
from transformers import T5Config


def _build_dummy_rep(hidden_dim: int = 32, seq_len: int = 4, rep_id: str | None = None):
    return build_encoded_representation(
        last_hidden_state=torch.randn(1, seq_len, hidden_dim),
        attention_mask=torch.ones(1, seq_len, dtype=torch.long),
        encoder_model="test-encoder",
        encoder_version="2.0.0",
        tokenizer_name="test-tok",
        vocab_size=128,
        input_chars=20,
        encoder_latency_ms=2.3,
        representation_id=rep_id,
    )


def test_representation_store_roundtrip_and_checksum(tmp_path: Path) -> None:
    store = RepresentationStore(tmp_path / "reps", max_cache_size=4, ttl_seconds=60, persist_to_disk=True)
    rep = _build_dummy_rep(rep_id="rep_valid_12345")
    meta = store.save(rep)
    assert meta.representation_id == "rep_valid_12345"

    # Force disk reload by creating a fresh store instance
    store2 = RepresentationStore(tmp_path / "reps", max_cache_size=4, ttl_seconds=60, persist_to_disk=True)
    loaded = store2.load("rep_valid_12345", verify_checksum=True)
    assert torch.allclose(rep.last_hidden_state, loaded.last_hidden_state)
    assert torch.equal(rep.attention_mask, loaded.attention_mask)
    assert store2.delete("rep_valid_12345") is True
    with pytest.raises(RepresentationNotFoundError):
        store2.load("rep_valid_12345")


def test_representation_store_blocks_traversal_and_detects_tampering(tmp_path: Path) -> None:
    store = RepresentationStore(tmp_path / "reps", persist_to_disk=True)
    with pytest.raises(RepresentationIntegrityError):
        store.load("../secret")

    rep = _build_dummy_rep(rep_id="rep_tamper_1234")
    store.save(rep)

    # Corrupt checksum in JSON sidecar
    meta_file = tmp_path / "reps" / "rep_tamper_1234.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["hidden_states_sha256"] = "0" * 64
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    fresh_store = RepresentationStore(tmp_path / "reps", persist_to_disk=True)
    with pytest.raises(RepresentationIntegrityError, match="checksum mismatch"):
        fresh_store.load("rep_tamper_1234", verify_checksum=True)


def test_representation_store_ttl_expiration(tmp_path: Path) -> None:
    store = RepresentationStore(tmp_path / "reps", max_cache_size=4, ttl_seconds=1, persist_to_disk=False)
    rep = _build_dummy_rep(rep_id="rep_expire_1234")
    store.save(rep)
    assert store.load("rep_expire_1234").metadata.representation_id == "rep_expire_1234"
    time.sleep(1.1)
    with pytest.raises(RepresentationNotFoundError):
        store.load("rep_expire_1234")


def test_pipeline_three_execution_modes_with_tiny_models(tmp_path: Path) -> None:
    from transformers import T5Tokenizer

    cfg = T5Config(
        vocab_size=128,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=False,
    )
    cfg.scale_decoder_outputs = False

    enc_dir = tmp_path / "encoder"
    dec_dir = tmp_path / "decoder"
    IndependentT5Encoder(cfg).save_pretrained(enc_dir, metadata={"tokenizer_name": "tiny"})
    IndependentT5Decoder(cfg).save_pretrained(dec_dir, metadata={"tokenizer_name": "tiny"})

    class TinyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __len__(self):
            return 128

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=64):
            if isinstance(texts, str):
                texts = [texts]
            rows = [[(ord(ch) % 120) + 2 for ch in t[:8]] + [1] for t in texts]
            max_l = max(len(r) for r in rows)
            ids = torch.zeros((len(rows), max_l), dtype=torch.long)
            mask = torch.zeros((len(rows), max_l), dtype=torch.long)
            for i, r in enumerate(rows):
                ids[i, : len(r)] = torch.tensor(r)
                mask[i, : len(r)] = 1
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids if not skip_special_tokens or i not in (0, 1))

        def batch_decode(self, batch_ids, skip_special_tokens=True):
            return [self.decode(row.tolist(), skip_special_tokens=skip_special_tokens) for row in batch_ids]

    settings = Settings(
        device="cpu",
        encoder_model_path=enc_dir,
        decoder_model_path=dec_dir,
        representation_store_path=tmp_path / "reps",
    )
    pipeline = EncoderDecoderPipeline(settings)
    # Inject tiny offline tokenizer so unit test needs zero network or HF files
    from app.encoder.tokenizer import EncoderTokenizer

    tiny_tok = TinyTokenizer()
    enc_tok = EncoderTokenizer("tiny")
    enc_tok._tokenizer = tiny_tok
    pipeline.encoder_service._tokenizer = enc_tok
    pipeline.encoder_service._model = IndependentT5Encoder.from_pretrained(enc_dir).eval()
    pipeline.decoder_service._tokenizer = tiny_tok
    pipeline.decoder_service._model = IndependentT5Decoder.from_pretrained(dec_dir).eval()

    compat = pipeline.validate_compatibility()
    assert compat["compatible"] is True

    # Mode 1: encoder-only
    rep = pipeline.encode_only("Hello world", modality="text", task_type="text_tutoring")
    assert rep.metadata.representation_id.startswith("rep_")

    # Mode 2: decoder-only using saved representation ID
    dec_out = pipeline.decode_only(rep.metadata.representation_id, max_new_tokens=5, num_beams=1)
    assert dec_out["representation_id"] == rep.metadata.representation_id
    assert len(dec_out["outputs"]) == 1

    # Mode 3: combined pipeline (batch!)
    batch_out = pipeline.generate(["Hello one", "Hello two"], max_new_tokens=5, num_beams=1)
    assert batch_out["mode"] == "combined"
    assert batch_out["execution_backend"] == "modular"
    assert len(batch_out["outputs"]) == 2

    # Compatibility check detects mismatched d_model
    pipeline.decoder_service._model.config.d_model = 64
    pipeline.decoder_service._model.model_dim = 64
    with pytest.raises(CompatibilityError):
        pipeline.decoder_service.decode_representation(rep, max_new_tokens=3)
