"""Genuine standalone T5 Encoder model with zero decoder layers or lm_head."""

from __future__ import annotations

import copy
import inspect
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import T5Config
from transformers.models.t5.modeling_t5 import T5Stack

logger = logging.getLogger(__name__)

_T5_STACK_PARAMS = set(inspect.signature(T5Stack.forward).parameters.keys())


@dataclass
class EncoderOutput:
    """Outputs emitted by the independent Encoder."""

    last_hidden_state: torch.Tensor
    attention_mask: torch.Tensor
    pooled_output: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class IndependentT5Encoder(nn.Module):
    """Standalone T5 Encoder architecture containing only embedding + encoder stack.

    Components:
      - Token embedding table (`shared`, aliased to `encoder.embed_tokens`)
      - Multi-layer bidirectional self-attention + FFN encoder (`T5Stack`, `is_decoder=False`)
      - Attention-masked mean pooling helper for encoder-only training/analytics

    Strictly excludes any decoder layers, cross-attention blocks, or LM head.
    """

    def __init__(self, config: T5Config) -> None:
        super().__init__()
        enc_cfg = copy.deepcopy(config)
        enc_cfg.is_decoder = False
        enc_cfg.use_cache = False
        enc_cfg.is_encoder_decoder = False
        self.config = enc_cfg

        self.shared = nn.Embedding(enc_cfg.vocab_size, enc_cfg.d_model)
        self.encoder = T5Stack(enc_cfg)

        # Ensure embed_tokens shares the exact storage of self.shared
        self.encoder.embed_tokens = self.shared
        self.metadata: dict[str, Any] = {}

    @property
    def d_model(self) -> int:
        return int(self.config.d_model)

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    @property
    def num_layers(self) -> int:
        return int(self.config.num_layers)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> EncoderOutput:
        """Compute contextual hidden states from token IDs or multimodal input embeddings."""
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided to the encoder.")

        if attention_mask is None:
            if input_ids is not None:
                attention_mask = (input_ids != self.config.pad_token_id).long()
            else:
                attention_mask = torch.ones(
                    inputs_embeds.shape[:2],
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )

        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "inputs_embeds": inputs_embeds,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
        }
        if "return_dict" in _T5_STACK_PARAMS:
            kwargs["return_dict"] = True

        outputs = self.encoder(**kwargs)
        last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

        mask_float = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
        summed = (last_hidden * mask_float).sum(dim=1)
        denom = mask_float.sum(dim=1).clamp(min=1e-6)
        pooled = summed / denom

        return EncoderOutput(
            last_hidden_state=last_hidden,
            attention_mask=attention_mask,
            pooled_output=pooled,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )

    def freeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def freeze_embeddings(self, freeze: bool = True) -> None:
        for param in self.shared.parameters():
            param.requires_grad = not freeze

    def freeze_bottom_layers(self, num_layers_to_freeze: int) -> None:
        for idx, block in enumerate(self.encoder.block):
            req_grad = idx >= num_layers_to_freeze
            for param in block.parameters():
                param.requires_grad = req_grad

    def parameter_summary(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "frozen_params": int(total - trainable),
        }

    def assert_no_decoder_weights(self) -> None:
        """Fail fast if any decoder or lm_head parameter leaked into the encoder."""
        forbidden = [
            name
            for name in self.state_dict().keys()
            if name.startswith("decoder.") or name.startswith("lm_head.")
        ]
        if forbidden:
            raise RuntimeError(f"Encoder contains forbidden decoder weights: {forbidden[:5]}")

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        tokenizer: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save encoder config, safetensors weights, optional tokenizer, and metadata."""
        self.assert_no_decoder_weights()
        target = Path(save_dir)
        target.mkdir(parents=True, exist_ok=True)

        self.config.save_pretrained(str(target))
        # Deduplicate aliased embed_tokens tensor so safetensors stays compact & valid
        state: dict[str, torch.Tensor] = {}
        for key, tensor in self.state_dict().items():
            if key == "encoder.embed_tokens.weight":
                continue
            state[key] = tensor.detach().cpu().contiguous()
        save_file(state, str(target / "model.safetensors"))

        merged_meta = dict(self.metadata)
        if metadata:
            merged_meta.update(metadata)
        merged_meta.update(
            {
                "component": "encoder",
                "architecture": "IndependentT5Encoder",
                "d_model": self.d_model,
                "num_layers": self.num_layers,
                "vocab_size": self.vocab_size,
                "pad_token_id": int(self.config.pad_token_id or 0),
                "eos_token_id": int(self.config.eos_token_id or 1),
                "parameter_summary": self.parameter_summary(),
                "has_decoder_weights": False,
                "has_lm_head": False,
            }
        )
        (target / "encoder_metadata.json").write_text(
            json.dumps(merged_meta, indent=2),
            encoding="utf-8",
        )
        self.metadata = merged_meta

        if tokenizer is not None:
            tokenizer.save_pretrained(str(target))
        return target

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> "IndependentT5Encoder":
        """Load a standalone encoder strictly from its own saved directory."""
        source = Path(load_dir)
        config_path = source / "config.json"
        weights_path = source / "model.safetensors"
        if not config_path.exists():
            raise FileNotFoundError(f"Encoder config not found at '{config_path}'.")
        if not weights_path.exists():
            raise FileNotFoundError(f"Encoder weights not found at '{weights_path}'.")

        config = T5Config.from_pretrained(str(source))
        model = cls(config)

        raw_state = load_file(str(weights_path), device=str(map_location))
        forbidden = [k for k in raw_state if k.startswith("decoder.") or k.startswith("lm_head.")]
        if forbidden:
            raise ValueError(
                f"Encoder checkpoint at '{source}' contains forbidden decoder keys: {forbidden[:5]}"
            )

        # Re-link shared embedding storage to encoder.embed_tokens
        if "shared.weight" in raw_state and "encoder.embed_tokens.weight" not in raw_state:
            raw_state["encoder.embed_tokens.weight"] = raw_state["shared.weight"]

        missing, unexpected = model.load_state_dict(raw_state, strict=False)
        real_missing = [k for k in missing if k != "encoder.embed_tokens.weight"]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Encoder state_dict mismatch. missing={real_missing[:5]}, unexpected={unexpected[:5]}"
            )
        model.encoder.embed_tokens = model.shared

        meta_path = source / "encoder_metadata.json"
        if meta_path.exists():
            model.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        model.assert_no_decoder_weights()
        return model
