"""Unit tests for the independent Decoder component (zero encoder dependency)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import T5Config

from app.decoder.generation import GenerationConfig
from app.decoder.model import IndependentT5Decoder
from app.decoder.postprocessing import DecoderPostprocessor


def _tiny_t5_config(*, tie_word_embeddings: bool = False) -> T5Config:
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
    )
    # transformers 5.x overrides tie_word_embeddings inside T5Config.__init__
    cfg.tie_word_embeddings = tie_word_embeddings
    cfg.scale_decoder_outputs = tie_word_embeddings
    return cfg


def test_decoder_has_zero_encoder_weights() -> None:
    dec = IndependentT5Decoder(_tiny_t5_config(tie_word_embeddings=False))
    dec.assert_no_encoder_weights()
    keys = list(dec.state_dict().keys())
    assert all(not k.startswith("encoder.") for k in keys)
    assert "shared.weight" in keys
    assert "lm_head.weight" in keys
    assert not dec.weights_tied


def test_decoder_preserves_tied_and_untied_embeddings_on_reload(tmp_path: Path) -> None:
    # Untied (FLAN-T5 style)
    dec_untied = IndependentT5Decoder(_tiny_t5_config(tie_word_embeddings=False)).eval()
    with torch.no_grad():
        dec_untied.lm_head.weight.add_(1.5)
    assert not torch.equal(dec_untied.shared.weight, dec_untied.lm_head.weight)
    dec_untied.save_pretrained(tmp_path / "untied")
    reloaded_untied = IndependentT5Decoder.from_pretrained(tmp_path / "untied").eval()
    assert not reloaded_untied.weights_tied
    assert torch.allclose(dec_untied.lm_head.weight, reloaded_untied.lm_head.weight)
    assert torch.allclose(dec_untied.shared.weight, reloaded_untied.shared.weight)

    # Tied (classic T5 style)
    dec_tied = IndependentT5Decoder(_tiny_t5_config(tie_word_embeddings=True)).eval()
    assert dec_tied.weights_tied
    dec_tied.save_pretrained(tmp_path / "tied")
    reloaded_tied = IndependentT5Decoder.from_pretrained(tmp_path / "tied").eval()
    assert reloaded_tied.weights_tied
    assert torch.equal(reloaded_tied.shared.weight, reloaded_tied.lm_head.weight)


def test_decoder_forward_loss_and_generation_modes() -> None:
    dec = IndependentT5Decoder(_tiny_t5_config(tie_word_embeddings=False)).eval()
    hs = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype=torch.long)
    labels = torch.tensor([[10, 11, 12, 1, -100], [7, 8, 1, -100, -100]], dtype=torch.long)

    out = dec(encoder_hidden_states=hs, encoder_attention_mask=mask, labels=labels, use_cache=False)
    assert out.logits.shape == (2, 5, 128)
    assert out.loss is not None and torch.isfinite(out.loss)

    # Greedy
    greedy_ids = dec.generate(
        hs[:1], mask[:1], generation_config=GenerationConfig(max_new_tokens=6, num_beams=1, do_sample=False)
    )
    assert greedy_ids.shape[0] == 1
    assert 2 <= greedy_ids.shape[1] <= 7

    # Beam search
    beam_ids = dec.generate(
        hs[:1], mask[:1], generation_config=GenerationConfig(max_new_tokens=6, num_beams=2, do_sample=False)
    )
    assert beam_ids.shape[0] == 1
    assert 2 <= beam_ids.shape[1] <= 7

    # Sampling
    sample_ids = dec.generate(
        hs[:1], mask[:1], generation_config=GenerationConfig(max_new_tokens=6, do_sample=True, temperature=0.8, top_p=0.9)
    )
    assert sample_ids.shape[0] == 1
    assert 2 <= sample_ids.shape[1] <= 7


def test_decoder_rejects_mismatched_hidden_dim() -> None:
    dec = IndependentT5Decoder(_tiny_t5_config()).eval()
    wrong_hs = torch.randn(1, 4, 64)
    with pytest.raises(ValueError, match="Hidden dimension mismatch"):
        dec(encoder_hidden_states=wrong_hs)


def test_decoder_module_does_not_import_encoder() -> None:
    """Verify decoder service imports without pulling in app.encoder."""
    removed = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("app.encoder")}
    try:
        import importlib
        import app.decoder.service as dec_svc

        importlib.reload(dec_svc)
        assert not any(k.startswith("app.encoder") for k in sys.modules)
    finally:
        sys.modules.update(removed)


def test_decoder_postprocessor() -> None:
    pp = DecoderPostprocessor()
    cleaned = pp.clean_text("  Summary: Plants use light.\x00  ")
    assert cleaned == "Summary: Plants use light."
    parsed = pp.parse_sections("Summary: A\nExplanation: B", ("Summary", "Explanation"))
    assert parsed == {"Summary": "A", "Explanation": "B"}
