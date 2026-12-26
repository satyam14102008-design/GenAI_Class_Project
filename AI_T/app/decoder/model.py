"""Genuine standalone T5 Decoder model with zero encoder layers."""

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

from app.decoder.generation import GenerationConfig, generate_autoregressive

logger = logging.getLogger(__name__)

_T5_STACK_PARAMS = set(inspect.signature(T5Stack.forward).parameters.keys())
_USES_CACHE_ARG = "cache" in _T5_STACK_PARAMS


@dataclass
class DecoderOutput:
    """Outputs emitted by the independent Decoder forward pass."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    cache: Any = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None
    cross_attentions: tuple[torch.Tensor, ...] | None = None


class IndependentT5Decoder(nn.Module):
    """Standalone T5 Decoder architecture containing only embeddings + decoder stack + LM head.

    Components:
      - Token embedding table (`shared`, aliased to `decoder.embed_tokens`)
      - Multi-layer causal masked self-attention + cross-attention + FFN (`T5Stack`, `is_decoder=True`)
      - Language modeling projection head (`lm_head`) with explicit weight-tying handling

    Note on FLAN-T5-small:
      `google/flan-t5-small` ships with DIFFERENT values in `shared.weight` and
      `lm_head.weight` and `scale_decoder_outputs=False`. We preserve the exact
      `tie_word_embeddings` and `scale_decoder_outputs` flags from the exported
      checkpoint so greedy/beam outputs match the original combined model.

    Strictly excludes all encoder layers.
    """

    def __init__(self, config: T5Config) -> None:
        super().__init__()
        dec_cfg = copy.deepcopy(config)
        dec_cfg.is_decoder = True
        dec_cfg.is_encoder_decoder = True
        dec_cfg.use_cache = True
        dec_cfg.num_layers = int(getattr(dec_cfg, "num_decoder_layers", dec_cfg.num_layers))
        if not hasattr(dec_cfg, "scale_decoder_outputs"):
            dec_cfg.scale_decoder_outputs = bool(getattr(dec_cfg, "tie_word_embeddings", True))

        self.config = dec_cfg
        self.model_dim = int(dec_cfg.d_model)

        self.shared = nn.Embedding(dec_cfg.vocab_size, dec_cfg.d_model)
        self.decoder = T5Stack(dec_cfg)
        self.decoder.embed_tokens = self.shared
        self.lm_head = nn.Linear(dec_cfg.d_model, dec_cfg.vocab_size, bias=False)

        if bool(getattr(dec_cfg, "tie_word_embeddings", False)):
            self.tie_weights()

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

    @property
    def weights_tied(self) -> bool:
        return self.lm_head.weight.data_ptr() == self.shared.weight.data_ptr()

    def tie_weights(self) -> None:
        """Tie lm_head weight to shared input embeddings when explicitly configured."""
        self.lm_head.weight = self.shared.weight

    def untie_weights(self) -> None:
        """Decouple lm_head weight from shared input embeddings."""
        if self.weights_tied:
            self.lm_head.weight = nn.Parameter(self.shared.weight.detach().clone())

    def shift_right(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Shift target label token IDs right and prepend decoder_start_token_id."""
        decoder_start_token_id = int(self.config.decoder_start_token_id or 0)
        pad_token_id = int(self.config.pad_token_id or 0)
        shifted = input_ids.new_zeros(input_ids.shape)
        shifted[..., 1:] = input_ids[..., :-1].clone()
        shifted[..., 0] = decoder_start_token_id
        # Replace -100 ignore index values with pad token ID
        shifted.masked_fill_(shifted == -100, pad_token_id)
        return shifted

    def forward(
        self,
        *,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        decoder_inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        cache: Any = None,
        use_cache: bool | None = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> DecoderOutput:
        """Run masked self-attention + cross-attention over precomputed encoder hidden states."""
        if encoder_hidden_states.ndim != 3:
            raise ValueError(
                f"encoder_hidden_states must be 3D (B, S, H), got {tuple(encoder_hidden_states.shape)}."
            )
        if encoder_hidden_states.size(-1) != self.d_model:
            raise ValueError(
                f"Hidden dimension mismatch: encoder provided {encoder_hidden_states.size(-1)}, "
                f"decoder expects {self.d_model}."
            )

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self.shift_right(labels)

        if decoder_input_ids is None and decoder_inputs_embeds is None:
            batch_size = encoder_hidden_states.size(0)
            decoder_input_ids = torch.full(
                (batch_size, 1),
                fill_value=int(self.config.decoder_start_token_id or 0),
                dtype=torch.long,
                device=encoder_hidden_states.device,
            )

        if encoder_attention_mask is None:
            encoder_attention_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                dtype=torch.long,
                device=encoder_hidden_states.device,
            )

        stack_kwargs: dict[str, Any] = {
            "input_ids": decoder_input_ids,
            "attention_mask": decoder_attention_mask,
            "inputs_embeds": decoder_inputs_embeds,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_attention_mask": encoder_attention_mask,
            "use_cache": self.config.use_cache if use_cache is None else use_cache,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
        }
        if _USES_CACHE_ARG:
            stack_kwargs["cache"] = cache
        else:
            stack_kwargs["past_key_values"] = cache
        if "return_dict" in _T5_STACK_PARAMS:
            stack_kwargs["return_dict"] = True

        dec_out = self.decoder(**stack_kwargs)
        sequence_output = dec_out.last_hidden_state if hasattr(dec_out, "last_hidden_state") else dec_out[0]

        if bool(getattr(self.config, "scale_decoder_outputs", False)):
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)

        loss: torch.Tensor | None = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            target = labels.to(lm_logits.device)
            loss = loss_fct(lm_logits.view(-1, lm_logits.size(-1)), target.view(-1))

        return DecoderOutput(
            logits=lm_logits,
            loss=loss,
            last_hidden_state=sequence_output,
            cache=getattr(dec_out, "cache", getattr(dec_out, "past_key_values", None)),
            hidden_states=getattr(dec_out, "hidden_states", None),
            attentions=getattr(dec_out, "attentions", None),
            cross_attentions=getattr(dec_out, "cross_attentions", None),
        )

    @torch.inference_mode()
    def generate(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        *,
        generation_config: GenerationConfig | None = None,
        **overrides: Any,
    ) -> torch.Tensor:
        """Generate token IDs autoregressively from encoder hidden states only."""
        if encoder_attention_mask is None:
            encoder_attention_mask = torch.ones(
                encoder_hidden_states.shape[:2],
                dtype=torch.long,
                device=encoder_hidden_states.device,
            )
        cfg = generation_config or GenerationConfig(
            eos_token_id=int(self.config.eos_token_id or 1),
            pad_token_id=int(self.config.pad_token_id or 0),
            decoder_start_token_id=int(self.config.decoder_start_token_id or 0),
        )
        if overrides:
            cfg = GenerationConfig(
                **{
                    **cfg.to_dict(),
                    **{k: v for k, v in overrides.items() if v is not None},
                }
            )
        return generate_autoregressive(
            decoder_model=self,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            config=cfg,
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

    def freeze_lm_head(self, freeze: bool = True) -> None:
        for param in self.lm_head.parameters():
            param.requires_grad = not freeze

    def freeze_bottom_layers(self, num_layers_to_freeze: int) -> None:
        for idx, block in enumerate(self.decoder.block):
            req_grad = idx >= num_layers_to_freeze
            for param in block.parameters():
                param.requires_grad = req_grad

    def parameter_summary(self) -> dict[str, int]:
        unique_params: dict[int, int] = {}
        trainable_unique: dict[int, int] = {}
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in unique_params:
                unique_params[ptr] = p.numel()
                if p.requires_grad:
                    trainable_unique[ptr] = p.numel()
        total = sum(unique_params.values())
        trainable = sum(trainable_unique.values())
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "frozen_params": int(total - trainable),
        }

    def assert_no_encoder_weights(self) -> None:
        """Fail fast if any encoder parameter leaked into the decoder."""
        forbidden = [name for name in self.state_dict().keys() if name.startswith("encoder.")]
        if forbidden:
            raise RuntimeError(f"Decoder contains forbidden encoder weights: {forbidden[:5]}")

    def save_pretrained(
        self,
        save_dir: str | Path,
        *,
        tokenizer: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save decoder config, safetensors weights, optional tokenizer, and metadata."""
        self.assert_no_encoder_weights()
        target = Path(save_dir)
        target.mkdir(parents=True, exist_ok=True)

        is_tied = self.weights_tied
        self.config.tie_word_embeddings = is_tied
        self.config.save_pretrained(str(target))

        state: dict[str, torch.Tensor] = {}
        for key, tensor in self.state_dict().items():
            if key == "decoder.embed_tokens.weight":
                continue
            if is_tied and key == "lm_head.weight":
                continue
            state[key] = tensor.detach().cpu().contiguous()
        save_file(state, str(target / "model.safetensors"))

        merged_meta = dict(self.metadata)
        if metadata:
            merged_meta.update(metadata)
        merged_meta.update(
            {
                "component": "decoder",
                "architecture": "IndependentT5Decoder",
                "d_model": self.d_model,
                "num_layers": self.num_layers,
                "vocab_size": self.vocab_size,
                "pad_token_id": int(self.config.pad_token_id or 0),
                "eos_token_id": int(self.config.eos_token_id or 1),
                "decoder_start_token_id": int(self.config.decoder_start_token_id or 0),
                "tie_word_embeddings": is_tied,
                "scale_decoder_outputs": bool(getattr(self.config, "scale_decoder_outputs", False)),
                "parameter_summary": self.parameter_summary(),
                "has_encoder_weights": False,
                "has_lm_head": True,
            }
        )
        (target / "decoder_metadata.json").write_text(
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
    ) -> "IndependentT5Decoder":
        """Load a standalone decoder strictly from its own saved directory."""
        source = Path(load_dir)
        config_path = source / "config.json"
        weights_path = source / "model.safetensors"
        if not config_path.exists():
            raise FileNotFoundError(f"Decoder config not found at '{config_path}'.")
        if not weights_path.exists():
            raise FileNotFoundError(f"Decoder weights not found at '{weights_path}'.")

        config = T5Config.from_pretrained(str(source))
        raw_state = load_file(str(weights_path), device=str(map_location))
        forbidden = [k for k in raw_state if k.startswith("encoder.")]
        if forbidden:
            raise ValueError(
                f"Decoder checkpoint at '{source}' contains forbidden encoder keys: {forbidden[:5]}"
            )

        # Always honor explicit tensor equality on load; fall back to config only if lm_head absent.
        if "shared.weight" in raw_state and "lm_head.weight" in raw_state:
            tie_flag = bool(torch.equal(raw_state["shared.weight"], raw_state["lm_head.weight"]))
        elif "lm_head.weight" not in raw_state:
            tie_flag = True
        else:
            tie_flag = bool(getattr(config, "tie_word_embeddings", False))
        config.tie_word_embeddings = tie_flag

        meta_path = source / "decoder_metadata.json"
        if meta_path.exists():
            meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
            if "scale_decoder_outputs" in meta_json:
                config.scale_decoder_outputs = bool(meta_json["scale_decoder_outputs"])
        else:
            meta_json = {}

        model = cls(config)

        if "shared.weight" in raw_state and "decoder.embed_tokens.weight" not in raw_state:
            raw_state["decoder.embed_tokens.weight"] = raw_state["shared.weight"]
        if tie_flag and "lm_head.weight" not in raw_state and "shared.weight" in raw_state:
            raw_state["lm_head.weight"] = raw_state["shared.weight"]

        missing, unexpected = model.load_state_dict(raw_state, strict=False)
        real_missing = [k for k in missing if k not in {"decoder.embed_tokens.weight", "lm_head.weight"}]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Decoder state_dict mismatch. missing={real_missing[:5]}, unexpected={unexpected[:5]}"
            )

        model.decoder.embed_tokens = model.shared
        if tie_flag:
            model.tie_weights()
        else:
            model.untie_weights()

        model.metadata = meta_json
        model.assert_no_encoder_weights()
        return model
