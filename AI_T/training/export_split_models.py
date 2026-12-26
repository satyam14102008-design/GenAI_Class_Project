"""Export independent Encoder and Decoder models from pretrained FLAN-T5 (+ optional LoRA merge).

Splits the combined T5ForConditionalGeneration checkpoint cleanly into:
  - models/encoder/: IndependentT5Encoder weights (shared + encoder.* only)
  - models/decoder/: IndependentT5Decoder weights (shared + decoder.* + lm_head.* only)

Handles untied shared.weight / lm_head.weight and scale_decoder_outputs accurately.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.config import PROJECT_ROOT
from app.decoder.model import IndependentT5Decoder
from app.encoder.model import IndependentT5Encoder


def export_split_models(
    *,
    base_model_name: str = "google/flan-t5-small",
    lora_adapter_path: Path | None = PROJECT_ROOT / "models" / "flan_t5_lora",
    encoder_output_dir: Path = PROJECT_ROOT / "models" / "encoder",
    decoder_output_dir: Path = PROJECT_ROOT / "models" / "decoder",
    merge_lora: bool = True,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Extract real pretrained weights into separate Encoder and Decoder checkpoints."""
    use_lora = bool(
        merge_lora
        and lora_adapter_path is not None
        and (Path(lora_adapter_path) / "adapter_config.json").exists()
    )

    tokenizer_source = (
        str(lora_adapter_path)
        if use_lora and (Path(lora_adapter_path) / "tokenizer_config.json").exists()
        else base_model_name
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=local_files_only)

    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_name,
        dtype=torch.float32,
        local_files_only=local_files_only,
    )
    if use_lora:
        peft_model = PeftModel.from_pretrained(base_model, str(lora_adapter_path))
        combined = peft_model.merge_and_unload()
        weight_source = f"{base_model_name} + merged LoRA ({Path(lora_adapter_path).name})"
    else:
        combined = base_model
        weight_source = base_model_name

    combined.eval()

    # Inspect actual weight tying & scaling on the loaded checkpoint
    shared_eq_lm_head = bool(torch.equal(combined.shared.weight, combined.lm_head.weight))
    scale_decoder_outputs = bool(
        getattr(combined.config, "scale_decoder_outputs", shared_eq_lm_head)
    )
    vocab_size = int(combined.config.vocab_size)
    d_model = int(combined.config.d_model)

    # 1. Build and populate IndependentT5Encoder
    enc_cfg = copy.deepcopy(combined.config)
    enc_cfg.is_decoder = False
    enc_cfg.is_encoder_decoder = False
    enc_cfg.use_cache = False
    encoder = IndependentT5Encoder(enc_cfg)
    encoder_state = {
        "shared.weight": combined.shared.weight.detach().cpu().clone(),
        "encoder.embed_tokens.weight": combined.shared.weight.detach().cpu().clone(),
    }
    for key, val in combined.encoder.state_dict().items():
        if key == "embed_tokens.weight":
            continue
        encoder_state[f"encoder.{key}"] = val.detach().cpu().clone()
    missing_e, unexpected_e = encoder.load_state_dict(encoder_state, strict=False)
    real_missing_e = [k for k in missing_e if k != "encoder.embed_tokens.weight"]
    if real_missing_e or unexpected_e:
        raise RuntimeError(
            f"Encoder export mismatch: missing={real_missing_e[:5]}, unexpected={unexpected_e[:5]}"
        )
    encoder.encoder.embed_tokens = encoder.shared
    encoder.assert_no_decoder_weights()

    # 2. Build and populate IndependentT5Decoder
    dec_cfg = copy.deepcopy(combined.config)
    dec_cfg.is_decoder = True
    dec_cfg.is_encoder_decoder = False
    dec_cfg.use_cache = True
    dec_cfg.tie_word_embeddings = shared_eq_lm_head
    dec_cfg.scale_decoder_outputs = scale_decoder_outputs
    decoder = IndependentT5Decoder(dec_cfg)
    decoder_state = {
        "shared.weight": combined.shared.weight.detach().cpu().clone(),
        "decoder.embed_tokens.weight": combined.shared.weight.detach().cpu().clone(),
        "lm_head.weight": combined.lm_head.weight.detach().cpu().clone(),
    }
    for key, val in combined.decoder.state_dict().items():
        if key == "embed_tokens.weight":
            continue
        decoder_state[f"decoder.{key}"] = val.detach().cpu().clone()
    missing_d, unexpected_d = decoder.load_state_dict(decoder_state, strict=False)
    real_missing_d = [k for k in missing_d if k not in {"decoder.embed_tokens.weight", "lm_head.weight"}]
    if real_missing_d or unexpected_d:
        raise RuntimeError(
            f"Decoder export mismatch: missing={real_missing_d[:5]}, unexpected={unexpected_d[:5]}"
        )
    decoder.decoder.embed_tokens = decoder.shared
    if shared_eq_lm_head:
        decoder.tie_weights()
    decoder.assert_no_encoder_weights()

    exported_at = datetime.now(timezone.utc).isoformat()
    shared_meta = {
        "base_model": base_model_name,
        "lora_merged": use_lora,
        "lora_adapter_path": str(lora_adapter_path) if use_lora else None,
        "weight_source": weight_source,
        "exported_at": exported_at,
        "version": "2.0.0",
        "tokenizer_name": base_model_name,
        "shared_embeddings_tied_to_lm_head": shared_eq_lm_head,
        "scale_decoder_outputs": scale_decoder_outputs,
        "compatible_d_model": d_model,
        "compatible_vocab_size": vocab_size,
    }

    encoder.save_pretrained(encoder_output_dir, tokenizer=tokenizer, metadata=shared_meta)
    decoder.save_pretrained(decoder_output_dir, tokenizer=tokenizer, metadata=shared_meta)

    # 3. Numerical forward-pass verification immediately after reload
    test_inputs = tokenizer("Explain photosynthesis simply.", return_tensors="pt")
    dec_start = torch.tensor([[int(combined.config.decoder_start_token_id or 0)]], dtype=torch.long)

    with torch.inference_mode():
        orig_out = combined(
            input_ids=test_inputs["input_ids"],
            attention_mask=test_inputs["attention_mask"],
            decoder_input_ids=dec_start,
        )
        reloaded_enc = IndependentT5Encoder.from_pretrained(encoder_output_dir)
        reloaded_dec = IndependentT5Decoder.from_pretrained(decoder_output_dir)
        reloaded_enc.eval()
        reloaded_dec.eval()

        enc_out = reloaded_enc(
            input_ids=test_inputs["input_ids"],
            attention_mask=test_inputs["attention_mask"],
        )
        dec_out = reloaded_dec(
            encoder_hidden_states=enc_out.last_hidden_state,
            encoder_attention_mask=enc_out.attention_mask,
            decoder_input_ids=dec_start,
        )

    enc_max_diff = float((orig_out.encoder_last_hidden_state - enc_out.last_hidden_state).abs().max().item())
    logits_max_diff = float((orig_out.logits - dec_out.logits).abs().max().item())

    return {
        "weight_source": weight_source,
        "lora_merged": use_lora,
        "shared_eq_lm_head": shared_eq_lm_head,
        "scale_decoder_outputs": scale_decoder_outputs,
        "encoder_output_dir": str(encoder_output_dir),
        "decoder_output_dir": str(decoder_output_dir),
        "encoder_params": encoder.parameter_summary(),
        "decoder_params": decoder.parameter_summary(),
        "verification": {
            "encoder_hidden_state_max_abs_diff": enc_max_diff,
            "decoder_logits_max_abs_diff": logits_max_diff,
            "parity_ok": enc_max_diff < 1e-4 and logits_max_diff < 1e-4,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split pretrained FLAN-T5 (+optional LoRA) into independent Encoder and Decoder."
    )
    parser.add_argument("--base-model", default="google/flan-t5-small")
    parser.add_argument("--lora-path", default=str(PROJECT_ROOT / "models" / "flan_t5_lora"))
    parser.add_argument("--encoder-out", default=str(PROJECT_ROOT / "models" / "encoder"))
    parser.add_argument("--decoder-out", default=str(PROJECT_ROOT / "models" / "decoder"))
    parser.add_argument("--no-merge-lora", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    summary = export_split_models(
        base_model_name=args.base_model,
        lora_adapter_path=Path(args.lora_path) if args.lora_path else None,
        encoder_output_dir=Path(args.encoder_out),
        decoder_output_dir=Path(args.decoder_out),
        merge_lora=not args.no_merge_lora,
        local_files_only=args.local_only,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
