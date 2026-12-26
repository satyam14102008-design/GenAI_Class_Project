"""Benchmark & parity comparison: original combined FLAN-T5 (+LoRA) vs split Encoder/Decoder."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import empty_device_cache, resolve_device
from app.decoder.generation import GenerationConfig
from app.decoder.model import IndependentT5Decoder
from app.encoder.model import IndependentT5Encoder
from training.checkpoint_utils import validate_checkpoint_pair


def _token_f1(pred: str, ref: str) -> float:
    pt = re.findall(r"[a-z0-9]+", pred.lower())
    rt = re.findall(r"[a-z0-9]+", ref.lower())
    if not pt and not rt:
        return 1.0
    if not pt or not rt:
        return 0.0
    counts: dict[str, int] = {}
    for tok in pt:
        counts[tok] = counts.get(tok, 0) + 1
    overlap = 0
    for tok in rt:
        if counts.get(tok, 0) > 0:
            overlap += 1
            counts[tok] -= 1
    if overlap == 0:
        return 0.0
    p = overlap / len(pt)
    r = overlap / len(rt)
    return 2 * p * r / (p + r)


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def run_comparison(
    *,
    base_model_name: str = "google/flan-t5-small",
    lora_path: Path = PROJECT_ROOT / "models" / "flan_t5_lora",
    encoder_dir: Path = PROJECT_ROOT / "models" / "encoder",
    decoder_dir: Path = PROJECT_ROOT / "models" / "decoder",
    test_path: Path = PROJECT_ROOT / "data" / "processed" / "test.jsonl",
    report_path: Path = PROJECT_ROOT / "artifacts" / "parity_report.json",
    num_samples: int = 7,
    max_new_tokens: int = 96,
    device_pref: str = "auto",
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Compare original combined model vs separated Encoder+Decoder under deterministic settings."""
    device = resolve_device(device_pref)
    compat = validate_checkpoint_pair(encoder_dir, decoder_dir)
    if not compat["compatible"]:
        raise RuntimeError(f"Split checkpoints incompatible: {compat}")

    rows: list[dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    # Pick one example per task_type first for full coverage
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if row["task_type"] not in seen:
            seen.add(row["task_type"])
            selected.append(row)
        if len(selected) >= num_samples:
            break

    tokenizer = AutoTokenizer.from_pretrained(str(encoder_dir), local_files_only=local_files_only)

    # 1. Original combined model (base + LoRA)
    rss_before_combined = _rss_mb()
    base = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, dtype=torch.float32, local_files_only=local_files_only)
    combined = PeftModel.from_pretrained(base, str(lora_path)).merge_and_unload()
    combined.to(device)
    combined.eval()
    rss_after_combined = _rss_mb()
    combined_params = sum(p.numel() for p in combined.parameters())

    combined_outputs: list[str] = []
    combined_times_ms: list[float] = []
    orig_hidden_states: list[torch.Tensor] = []
    orig_first_logits: list[torch.Tensor] = []
    dec_start_id = int(combined.config.decoder_start_token_id or 0)

    with torch.inference_mode():
        for row in selected:
            enc_in = tokenizer(row["input_text"], return_tensors="pt", truncation=True, max_length=256).to(device)
            fwd = combined(
                input_ids=enc_in["input_ids"],
                attention_mask=enc_in["attention_mask"],
                decoder_input_ids=torch.tensor([[dec_start_id]], dtype=torch.long, device=device),
            )
            orig_hidden_states.append(fwd.encoder_last_hidden_state.detach().cpu())
            orig_first_logits.append(fwd.logits.detach().cpu())

            t0 = time.perf_counter()
            gen_ids = combined.generate(
                **enc_in,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )
            combined_times_ms.append((time.perf_counter() - t0) * 1000.0)
            combined_outputs.append(tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip())

    # Unload combined before measuring split memory footprint
    del combined, base
    empty_device_cache(device)

    # 2. Separated Independent Encoder + Independent Decoder
    rss_before_split = _rss_mb()
    encoder = IndependentT5Encoder.from_pretrained(encoder_dir, map_location="cpu").to(device).eval()
    decoder = IndependentT5Decoder.from_pretrained(decoder_dir, map_location="cpu").to(device).eval()
    rss_after_split = _rss_mb()
    enc_params = encoder.parameter_summary()["total_params"]
    dec_params = decoder.parameter_summary()["total_params"]

    split_outputs: list[str] = []
    enc_times_ms: list[float] = []
    dec_times_ms: list[float] = []
    hs_diffs: list[float] = []
    logit_diffs: list[float] = []

    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        eos_token_id=int(decoder.config.eos_token_id or 1),
        pad_token_id=int(decoder.config.pad_token_id or 0),
        decoder_start_token_id=int(decoder.config.decoder_start_token_id or 0),
    )

    with torch.inference_mode():
        for idx, row in enumerate(selected):
            enc_in = tokenizer(row["input_text"], return_tensors="pt", truncation=True, max_length=256).to(device)
            t0 = time.perf_counter()
            enc_out = encoder(input_ids=enc_in["input_ids"], attention_mask=enc_in["attention_mask"])
            t1 = time.perf_counter()
            dec_fwd = decoder(
                encoder_hidden_states=enc_out.last_hidden_state,
                encoder_attention_mask=enc_out.attention_mask,
                decoder_input_ids=torch.tensor([[dec_start_id]], dtype=torch.long, device=device),
            )
            hs_diffs.append(float((orig_hidden_states[idx] - enc_out.last_hidden_state.cpu()).abs().max().item()))
            logit_diffs.append(float((orig_first_logits[idx] - dec_fwd.logits.cpu()).abs().max().item()))

            t2 = time.perf_counter()
            gen_ids = decoder.generate(
                encoder_hidden_states=enc_out.last_hidden_state,
                encoder_attention_mask=enc_out.attention_mask,
                generation_config=gen_cfg,
            )
            t3 = time.perf_counter()
            enc_times_ms.append((t1 - t0) * 1000.0)
            dec_times_ms.append((t3 - t2) * 1000.0)
            split_outputs.append(tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip())

    comparisons = []
    exact_matches = 0
    f1_scores = []
    for row, orig_txt, split_txt, ct, et, dt, hd, ld in zip(
        selected,
        combined_outputs,
        split_outputs,
        combined_times_ms,
        enc_times_ms,
        dec_times_ms,
        hs_diffs,
        logit_diffs,
    ):
        exact = orig_txt == split_txt
        if exact:
            exact_matches += 1
        f1 = _token_f1(split_txt, orig_txt)
        f1_scores.append(f1)
        comparisons.append(
            {
                "id": row["id"],
                "task_type": row["task_type"],
                "exact_match": exact,
                "combined_vs_split_token_f1": round(f1, 4),
                "encoder_hidden_max_abs_diff": round(hd, 8),
                "decoder_logits_max_abs_diff": round(ld, 8),
                "combined_latency_ms": round(ct, 2),
                "split_encoder_latency_ms": round(et, 2),
                "split_decoder_latency_ms": round(dt, 2),
                "split_total_latency_ms": round(et + dt, 2),
                "combined_output": orig_txt,
                "split_output": split_txt,
            }
        )

    report = {
        "device": device.type,
        "deterministic_settings": {"num_beams": 1, "do_sample": False, "max_new_tokens": max_new_tokens},
        "num_samples": len(selected),
        "checkpoint_compatibility": compat,
        "parameters": {
            "combined_params": combined_params,
            "encoder_params": enc_params,
            "decoder_params": dec_params,
            "split_total_params": enc_params + dec_params,
            "note": (
                "Split total includes an independent shared embedding copy inside the Decoder "
                "(+16.4M params for 32128x512) so both processes run with zero shared memory."
            ),
        },
        "memory_rss_mb": {
            "combined_delta_mb": round(rss_after_combined - rss_before_combined, 2),
            "split_delta_mb": round(rss_after_split - rss_before_split, 2),
        },
        "summary": {
            "exact_match_count": exact_matches,
            "exact_match_rate": round(exact_matches / max(1, len(selected)), 4),
            "mean_token_f1_vs_combined": round(sum(f1_scores) / max(1, len(f1_scores)), 4),
            "max_encoder_hidden_abs_diff": round(max(hs_diffs), 8),
            "max_decoder_logits_abs_diff": round(max(logit_diffs), 8),
            "avg_combined_latency_ms": round(sum(combined_times_ms) / max(1, len(combined_times_ms)), 2),
            "avg_split_encoder_latency_ms": round(sum(enc_times_ms) / max(1, len(enc_times_ms)), 2),
            "avg_split_decoder_latency_ms": round(sum(dec_times_ms) / max(1, len(dec_times_ms)), 2),
            "avg_split_total_latency_ms": round(
                (sum(enc_times_ms) + sum(dec_times_ms)) / max(1, len(enc_times_ms)), 2
            ),
        },
        "comparisons": comparisons,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare combined FLAN-T5 vs split Encoder+Decoder.")
    parser.add_argument("--num-samples", type=int, default=7)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()
    report = run_comparison(
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        device_pref=args.device,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
