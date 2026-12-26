"""Shared checkpoint compatibility validation utilities for split training scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors import safe_open


def validate_checkpoint_pair(
    encoder_dir: Path,
    decoder_dir: Path,
) -> dict[str, Any]:
    """Validate that independently saved encoder and decoder checkpoints are compatible."""
    enc_cfg_path = encoder_dir / "config.json"
    dec_cfg_path = decoder_dir / "config.json"
    enc_w_path = encoder_dir / "model.safetensors"
    dec_w_path = decoder_dir / "model.safetensors"

    errors: list[str] = []
    for label, path in (
        ("encoder config", enc_cfg_path),
        ("decoder config", dec_cfg_path),
        ("encoder weights", enc_w_path),
        ("decoder weights", dec_w_path),
    ):
        if not path.exists():
            errors.append(f"Missing {label}: {path}")

    if errors:
        return {"compatible": False, "errors": errors}

    enc_cfg = json.loads(enc_cfg_path.read_text(encoding="utf-8"))
    dec_cfg = json.loads(dec_cfg_path.read_text(encoding="utf-8"))

    for field in ("d_model", "vocab_size", "pad_token_id", "eos_token_id"):
        if enc_cfg.get(field) != dec_cfg.get(field):
            errors.append(
                f"{field} mismatch: encoder={enc_cfg.get(field)} vs decoder={dec_cfg.get(field)}"
            )

    with safe_open(str(enc_w_path), framework="pt", device="cpu") as fh:
        enc_keys = list(fh.keys())
    with safe_open(str(dec_w_path), framework="pt", device="cpu") as fh:
        dec_keys = list(fh.keys())

    leaked_in_enc = [k for k in enc_keys if k.startswith("decoder.") or k.startswith("lm_head.")]
    leaked_in_dec = [k for k in dec_keys if k.startswith("encoder.")]
    if leaked_in_enc:
        errors.append(f"Encoder checkpoint contains decoder keys: {leaked_in_enc[:5]}")
    if leaked_in_dec:
        errors.append(f"Decoder checkpoint contains encoder keys: {leaked_in_dec[:5]}")

    return {
        "compatible": len(errors) == 0,
        "errors": errors,
        "encoder_tensor_count": len(enc_keys),
        "decoder_tensor_count": len(dec_keys),
        "d_model": enc_cfg.get("d_model"),
        "vocab_size": enc_cfg.get("vocab_size"),
        "encoder_dir": str(encoder_dir),
        "decoder_dir": str(decoder_dir),
    }
