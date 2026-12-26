"""Standalone autoregressive generation engine for the independent Decoder.

Implements greedy decoding, beam search, top-p/temperature sampling, repetition
penalty, and no-repeat n-gram blocking using encoder hidden states only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class GenerationConfig:
    """Configurable decoding hyperparameters."""

    max_new_tokens: int = 256
    min_new_tokens: int = 0
    num_beams: int = 2
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.2
    no_repeat_ngram_size: int = 3
    length_penalty: float = 1.0
    early_stopping: bool = False
    eos_token_id: int = 1
    pad_token_id: int = 0
    decoder_start_token_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": self.min_new_tokens,
            "num_beams": self.num_beams,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "length_penalty": self.length_penalty,
            "early_stopping": self.early_stopping,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "decoder_start_token_id": self.decoder_start_token_id,
        }


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """HF-compatible multiplicative repetition penalty."""
    if penalty == 1.0 or generated_ids.numel() == 0:
        return logits
    out = logits.clone()
    for row in range(out.size(0)):
        seen = generated_ids[row].unique()
        score = out[row, seen]
        out[row, seen] = torch.where(score < 0, score * penalty, score / penalty)
    return out


def _apply_no_repeat_ngram(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    ngram_size: int,
) -> torch.Tensor:
    """Block any token that would complete an already-seen n-gram."""
    if ngram_size <= 0 or generated_ids.size(1) < ngram_size:
        return logits
    out = logits.clone()
    seq_len = generated_ids.size(1)
    for row in range(out.size(0)):
        tokens = generated_ids[row].tolist()
        prefix = tuple(tokens[-(ngram_size - 1) :]) if ngram_size > 1 else ()
        banned: set[int] = set()
        for i in range(seq_len - ngram_size + 1):
            ng = tokens[i : i + ngram_size]
            if tuple(ng[:-1]) == prefix:
                banned.add(ng[-1])
        if banned:
            out[row, list(banned)] = float("-inf")
    return out


def _filter_top_k_top_p(
    logits: torch.Tensor,
    *,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Apply top-k and nucleus (top-p) filtering to logits."""
    filtered = logits
    if top_k > 0:
        top_k = min(top_k, filtered.size(-1))
        threshold = torch.topk(filtered, top_k).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove_mask = sorted_remove.scatter(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered = filtered.masked_fill(remove_mask, float("-inf"))
    return filtered


def _process_logits(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    cfg: GenerationConfig,
    generated_len: int,
) -> torch.Tensor:
    processed = _apply_repetition_penalty(logits, generated_ids, cfg.repetition_penalty)
    processed = _apply_no_repeat_ngram(processed, generated_ids, cfg.no_repeat_ngram_size)
    if generated_len < cfg.min_new_tokens:
        processed[:, cfg.eos_token_id] = float("-inf")
    return processed


@torch.inference_mode()
def generate_autoregressive(
    decoder_model: Any,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
    config: GenerationConfig | None = None,
) -> torch.Tensor:
    """Autoregressively generate token IDs from precomputed encoder hidden states.

    Supports:
      - Greedy decoding (do_sample=False, num_beams=1)
      - Beam search (do_sample=False, num_beams>1)
      - Nucleus / temperature sampling (do_sample=True)
    """
    cfg = config or GenerationConfig()
    device = encoder_hidden_states.device
    batch_size = encoder_hidden_states.size(0)

    start_ids = torch.full(
        (batch_size, 1),
        fill_value=cfg.decoder_start_token_id,
        dtype=torch.long,
        device=device,
    )

    if cfg.max_new_tokens <= 0:
        return start_ids

    if not cfg.do_sample and cfg.num_beams > 1:
        return _beam_search(
            decoder_model=decoder_model,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            start_ids=start_ids,
            cfg=cfg,
        )

    return _greedy_or_sample(
        decoder_model=decoder_model,
        encoder_hidden_states=encoder_hidden_states,
        encoder_attention_mask=encoder_attention_mask,
        start_ids=start_ids,
        cfg=cfg,
    )


def _greedy_or_sample(
    *,
    decoder_model: Any,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
    start_ids: torch.Tensor,
    cfg: GenerationConfig,
) -> torch.Tensor:
    device = start_ids.device
    batch_size = start_ids.size(0)
    generated = start_ids
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for step in range(cfg.max_new_tokens):
        out = decoder_model(
            decoder_input_ids=generated,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=False,
        )
        next_logits = out.logits[:, -1, :]
        # Track repetition/ngram over the full generated prefix (matches HF T5 generate)
        next_logits = _process_logits(next_logits, generated, cfg, generated_len=step)

        if cfg.do_sample:
            temp = max(float(cfg.temperature), 1e-5)
            scaled = next_logits / temp
            filtered = _filter_top_k_top_p(scaled, top_k=cfg.top_k, top_p=cfg.top_p)
            probs = F.softmax(filtered, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_token = torch.argmax(next_logits, dim=-1)

        next_token = torch.where(
            finished,
            torch.full_like(next_token, cfg.pad_token_id),
            next_token,
        )
        generated = torch.cat([generated, next_token.unsqueeze(-1)], dim=-1)
        finished = finished | (next_token == cfg.eos_token_id)
        if bool(finished.all()):
            break

    return generated


def _beam_search(
    *,
    decoder_model: Any,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
    start_ids: torch.Tensor,
    cfg: GenerationConfig,
) -> torch.Tensor:
    """Deterministic batched beam search over standalone decoder forward passes."""
    device = start_ids.device
    batch_size = start_ids.size(0)
    num_beams = int(cfg.num_beams)
    results: list[torch.Tensor] = []

    for b in range(batch_size):
        enc_h = encoder_hidden_states[b : b + 1].expand(num_beams, -1, -1).contiguous()
        enc_m = encoder_attention_mask[b : b + 1].expand(num_beams, -1).contiguous()

        seqs = start_ids[b : b + 1].expand(num_beams, -1).contiguous()
        scores = torch.full((num_beams,), float("-inf"), device=device)
        scores[0] = 0.0
        finished: list[tuple[float, torch.Tensor]] = []

        for step in range(cfg.max_new_tokens):
            out = decoder_model(
                decoder_input_ids=seqs,
                encoder_hidden_states=enc_h,
                encoder_attention_mask=enc_m,
                use_cache=False,
            )
            logits = out.logits[:, -1, :]
            logits = _process_logits(logits, seqs, cfg, generated_len=step)
            log_probs = F.log_softmax(logits, dim=-1)
            vocab_size = log_probs.size(-1)

            total_scores = (scores.unsqueeze(-1) + log_probs).view(-1)
            top_scores, top_indices = torch.topk(
                total_scores, k=min(num_beams * 2, total_scores.numel())
            )

            next_seqs: list[torch.Tensor] = []
            next_scores: list[float] = []

            for cand_score, cand_idx in zip(top_scores.tolist(), top_indices.tolist()):
                beam_idx = cand_idx // vocab_size
                tok_id = cand_idx % vocab_size
                new_seq = torch.cat(
                    [seqs[beam_idx], torch.tensor([tok_id], dtype=torch.long, device=device)],
                    dim=0,
                )
                if tok_id == cfg.eos_token_id:
                    gen_len = max(1, new_seq.numel() - 1)
                    norm_score = cand_score / (gen_len ** cfg.length_penalty)
                    finished.append((norm_score, new_seq))
                else:
                    next_seqs.append(new_seq)
                    next_scores.append(cand_score)
                    if len(next_seqs) == num_beams:
                        break

            if not next_seqs:
                break

            # Pad back to num_beams if fewer active hypotheses remain
            while len(next_seqs) < num_beams:
                next_seqs.append(next_seqs[-1].clone())
                next_scores.append(float("-inf"))

            seqs = torch.stack(next_seqs, dim=0)
            scores = torch.tensor(next_scores, dtype=torch.float32, device=device)

            if cfg.early_stopping and len(finished) >= num_beams:
                break

        if finished:
            finished.sort(key=lambda item: item[0], reverse=True)
            best_seq = finished[0][1]
        else:
            best_idx = int(torch.argmax(scores).item())
            best_seq = seqs[best_idx]
        results.append(best_seq)

    max_len = max(seq.numel() for seq in results)
    padded = torch.full((batch_size, max_len), cfg.pad_token_id, dtype=torch.long, device=device)
    for b, seq in enumerate(results):
        padded[b, : seq.numel()] = seq
    return padded
