"""Unit tests for the independent Encoder component (zero decoder dependency)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import T5Config

from app.encoder.model import IndependentT5Encoder
from app.encoder.preprocessing import EncoderPreprocessor
from app.pipeline.representation import build_encoded_representation


def _tiny_t5_config() -> T5Config:
    return T5Config(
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
    )


def test_encoder_has_zero_decoder_or_lm_head_weights() -> None:
    enc = IndependentT5Encoder(_tiny_t5_config())
    enc.assert_no_decoder_weights()
    keys = list(enc.state_dict().keys())
    assert all(not k.startswith("decoder.") and not k.startswith("lm_head.") for k in keys)
    assert "shared.weight" in keys


def test_encoder_forward_shapes_and_pooling() -> None:
    enc = IndependentT5Encoder(_tiny_t5_config()).eval()
    input_ids = torch.tensor([[5, 9, 12, 1, 0, 0], [7, 8, 1, 0, 0, 0]], dtype=torch.long)
    mask = (input_ids != 0).long()

    with torch.inference_mode():
        out = enc(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)

    assert out.last_hidden_state.shape == (2, 6, 32)
    assert out.attention_mask.shape == (2, 6)
    assert out.pooled_output.shape == (2, 32)
    assert out.hidden_states is not None
    assert torch.isfinite(out.last_hidden_state).all()


def test_encoder_save_reload_exact_parity(tmp_path: Path) -> None:
    enc = IndependentT5Encoder(_tiny_t5_config()).eval()
    enc.save_pretrained(tmp_path / "enc", metadata={"version": "test"})
    assert (tmp_path / "enc" / "model.safetensors").exists()
    assert (tmp_path / "enc" / "config.json").exists()
    assert (tmp_path / "enc" / "encoder_metadata.json").exists()

    reloaded = IndependentT5Encoder.from_pretrained(tmp_path / "enc").eval()
    reloaded.assert_no_decoder_weights()

    ids = torch.tensor([[2, 4, 6, 1]], dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        out1 = enc(input_ids=ids, attention_mask=mask).last_hidden_state
        out2 = reloaded(input_ids=ids, attention_mask=mask).last_hidden_state
    assert torch.allclose(out1, out2, atol=1e-6)


def test_encoder_freeze_unfreeze_controls() -> None:
    enc = IndependentT5Encoder(_tiny_t5_config())
    enc.freeze_all()
    assert enc.parameter_summary()["trainable_params"] == 0

    enc.unfreeze_all()
    assert enc.parameter_summary()["trainable_params"] == enc.parameter_summary()["total_params"]

    enc.freeze_embeddings(True)
    enc.freeze_bottom_layers(1)
    summary = enc.parameter_summary()
    assert 0 < summary["trainable_params"] < summary["total_params"]


def test_encoder_preprocessor_handles_text_and_multimodal_adapters() -> None:
    prep = EncoderPreprocessor()
    clean = prep.prepare("  Hello   world \n\n\n\n line two  ")
    assert clean.text == "Hello world\n\nline two"

    img_in = prep.prepare(
        "What does this show?",
        modality="image",
        context={"visual_description": "a solar system diagram", "level": "beginner"},
    )
    assert "[Task: Image Analysis | Level: beginner]" in img_in.text
    assert "a solar system diagram" in img_in.text

    aud_in = prep.prepare(
        "What is gravity?",
        modality="audio",
        context={"transcript": "Gravity pulls masses together.", "level": "intermediate"},
    )
    assert "[Task: Audio Answer Evaluation | Level: intermediate]" in aud_in.text

    vid_in = prep.prepare(
        "Explain the steps.",
        modality="video",
        context={"frame_descriptions": ["cell dividing", "two cells"], "level": "beginner"},
    )
    assert "Frame 1: cell dividing" in vid_in.text

    doc_in = prep.prepare(
        "Summarize.",
        modality="document",
        context={"document_text": "Newton stated three laws of motion.", "level": "advanced"},
    )
    assert "[Task: Document Analysis | Level: advanced]" in doc_in.text

    with pytest.raises(ValueError):
        prep.prepare("   ")


def test_encoder_module_does_not_import_decoder() -> None:
    """Verify encoder service imports without pulling in app.decoder."""
    removed = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("app.decoder")}
    try:
        import importlib
        import app.encoder.service as enc_svc

        importlib.reload(enc_svc)
        assert not any(k.startswith("app.decoder") for k in sys.modules)
    finally:
        sys.modules.update(removed)


def test_build_representation_from_real_encoder_output() -> None:
    enc = IndependentT5Encoder(_tiny_t5_config()).eval()
    ids = torch.tensor([[3, 5, 7, 1]], dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        out = enc(input_ids=ids, attention_mask=mask)
    rep = build_encoded_representation(
        last_hidden_state=out.last_hidden_state,
        attention_mask=out.attention_mask,
        encoder_model="tiny-test",
        encoder_version="1.0",
        tokenizer_name="tiny",
        vocab_size=128,
        input_chars=12,
        encoder_latency_ms=1.5,
        pooled_output=out.pooled_output,
    )
    rep.validate(verify_checksum=True)
    assert rep.metadata.hidden_dim == 32
    assert rep.metadata.sequence_length == 4
