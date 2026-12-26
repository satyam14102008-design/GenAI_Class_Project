"""Evaluate base FLAN-T5 vs LoRA fine-tuned FLAN-T5 on the independent held-out test set."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import resolve_device
from data.validate_dataset import FORMAT_MARKERS, load_jsonl


def _tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 between prediction and reference."""
    pred_tokens = _tokenize_simple(prediction)
    ref_tokens = _tokenize_simple(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    common: dict[str, int] = {}
    for tok in pred_tokens:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in ref_tokens:
        if common.get(tok, 0) > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def check_format_compliance(task_type: str, text: str) -> float:
    """Return fraction of required structural markers present for structured tasks (1.0 for free-form)."""
    markers = FORMAT_MARKERS.get(task_type)
    if not markers:
        return 1.0
    hits = sum(1 for m in markers if m in text)
    return hits / len(markers)


def generate_predictions(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    device: torch.device,
    max_input_length: int = 256,
    max_new_tokens: int = 192,
) -> list[str]:
    model.to(device)
    model.eval()
    predictions: list[str] = []
    for row in rows:
        encoded = tokenizer(
            row["input_text"],
            return_tensors="pt",
            truncation=True,
            max_length=max_input_length,
        ).to(device)
        with torch.inference_mode():
            out_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                num_beams=2,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )
        predictions.append(tokenizer.decode(out_ids[0], skip_special_tokens=True).strip())
    return predictions


def score_predictions(rows: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L, token F1, and format compliance overall & per task."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "token_f1": 0.0, "format_compliance": 0.0, "avg_words": 0.0}
    per_task: dict[str, list[dict[str, float]]] = defaultdict(list)

    for row, pred in zip(rows, preds):
        ref = row["target_text"]
        r_scores = scorer.score(ref, pred)
        r1 = r_scores["rouge1"].fmeasure
        r2 = r_scores["rouge2"].fmeasure
        rl = r_scores["rougeL"].fmeasure
        tf1 = compute_token_f1(pred, ref)
        fmt = check_format_compliance(row["task_type"], pred)
        words = float(len(pred.split()))

        item_metrics = {
            "rouge1": r1,
            "rouge2": r2,
            "rougeL": rl,
            "token_f1": tf1,
            "format_compliance": fmt,
            "avg_words": words,
        }
        for k, v in item_metrics.items():
            agg[k] += v
        per_task[row["task_type"]].append(item_metrics)

    n = max(1, len(rows))
    overall = {k: round(v / n, 4) for k, v in agg.items()}
    task_breakdown: dict[str, dict[str, float]] = {}
    for task, entries in sorted(per_task.items()):
        m = len(entries)
        task_breakdown[task] = {
            k: round(sum(e[k] for e in entries) / m, 4)
            for k in ("rouge1", "rouge2", "rougeL", "token_f1", "format_compliance")
        }
        task_breakdown[task]["count"] = m
    return {"overall": overall, "by_task": task_breakdown}


def evaluate_models(
    *,
    base_model_name: str = "google/flan-t5-small",
    adapter_dir: Path = PROJECT_ROOT / "models" / "flan_t5_lora",
    test_path: Path = PROJECT_ROOT / "data" / "processed" / "test.jsonl",
    report_path: Path = PROJECT_ROOT / "artifacts" / "eval_report.json",
    device_pref: str = "auto",
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Compare base FLAN-T5 vs LoRA fine-tuned model on independent test examples."""
    device = resolve_device(device_pref)
    test_rows = load_jsonl(test_path)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=local_files_only)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_name,
        dtype=torch.float32,
        local_files_only=local_files_only,
    )
    base_preds = generate_predictions(base_model, tokenizer, test_rows, device=device)
    base_metrics = score_predictions(test_rows, base_preds)

    # Load fresh base + LoRA adapter
    lora_base = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_name,
        dtype=torch.float32,
        local_files_only=local_files_only,
    )
    lora_model = PeftModel.from_pretrained(lora_base, str(adapter_dir))
    lora_preds = generate_predictions(lora_model, tokenizer, test_rows, device=device)
    lora_metrics = score_predictions(test_rows, lora_preds)

    samples = []
    seen_tasks: set[str] = set()
    for row, bp, lp in zip(test_rows, base_preds, lora_preds):
        if row["task_type"] not in seen_tasks:
            seen_tasks.add(row["task_type"])
            samples.append(
                {
                    "id": row["id"],
                    "task_type": row["task_type"],
                    "difficulty": row["difficulty"],
                    "subject": row["subject"],
                    "input_text": row["input_text"],
                    "reference": row["target_text"],
                    "base_prediction": bp,
                    "lora_prediction": lp,
                }
            )

    report = {
        "device": device.type,
        "test_examples": len(test_rows),
        "base_model": base_model_name,
        "adapter_dir": str(adapter_dir),
        "base_metrics": base_metrics,
        "lora_metrics": lora_metrics,
        "deltas": {
            k: round(lora_metrics["overall"][k] - base_metrics["overall"][k], 4)
            for k in ("rouge1", "rouge2", "rougeL", "token_f1", "format_compliance")
        },
        "sample_comparisons": samples,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA FLAN-T5 on independent test set.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    report = evaluate_models(device_pref=args.device, local_files_only=args.local_only)
    summary = {
        "device": report["device"],
        "test_examples": report["test_examples"],
        "base_overall": report["base_metrics"]["overall"],
        "lora_overall": report["lora_metrics"]["overall"],
        "deltas": report["deltas"],
        "lora_by_task": report["lora_metrics"]["by_task"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
