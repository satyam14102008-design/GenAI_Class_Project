"""Validate JSONL dataset schema, quality, deduplication, split integrity, and token lengths."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from app.core.prompts import DIFFICULTY_LEVELS, TASK_TYPES

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"
REQUIRED_KEYS = {"id", "task_type", "difficulty", "subject", "input_text", "target_text"}

FORMAT_MARKERS: dict[str, tuple[str, ...]] = {
    "audio_evaluation": ("Assessment:", "Feedback:", "Key Concept:"),
    "video_analysis": ("Summary:", "Key Concepts:", "Explanation:"),
    "document_analysis": ("Summary:", "Key Takeaways:", "Explanation:"),
    "mock_test_generation": ("Q1:", "A)", "B)", "C)", "D)", "Answer:", "Explanation:"),
    "knowledge_gap_identification": ("Missing Concepts:", "Misconceptions:", "Next Steps:"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                raise ValueError(f"{path}:{line_no}: empty line in JSONL.")
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: row must be a JSON object.")
            rows.append(obj)
    return rows


def _char_trigrams(text: str) -> set[str]:
    norm = " ".join(text.lower().split())
    if len(norm) < 3:
        return {norm}
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def jaccard_similarity(a: str, b: str) -> float:
    ta = _char_trigrams(a)
    tb = _char_trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def validate_dataset(
    processed_dir: Path = PROCESSED_DIR,
    *,
    check_token_lengths: bool = True,
) -> dict[str, Any]:
    """Run comprehensive validation checks and return summary statistics."""
    full_rows = load_jsonl(processed_dir / "full_dataset.jsonl")
    train_rows = load_jsonl(processed_dir / "train.jsonl")
    val_rows = load_jsonl(processed_dir / "val.jsonl")
    test_rows = load_jsonl(processed_dir / "test.jsonl")

    if len(full_rows) != 500:
        raise ValueError(f"Expected 500 total examples, found {len(full_rows)}.")
    if len(train_rows) + len(val_rows) + len(test_rows) != len(full_rows):
        raise ValueError("Train/val/test split sizes do not sum to full dataset size.")

    seen_ids: set[str] = set()
    seen_inputs: set[str] = set()
    seen_targets: set[str] = set()
    task_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    subject_counts: Counter[str] = Counter()

    for idx, row in enumerate(full_rows):
        missing = REQUIRED_KEYS - set(row.keys())
        if missing:
            raise ValueError(f"Row {idx} missing keys: {sorted(missing)}")

        rid = row["id"]
        if rid in seen_ids:
            raise ValueError(f"Duplicate ID: {rid}")
        seen_ids.add(rid)

        task = row["task_type"]
        diff = row["difficulty"]
        if task not in TASK_TYPES:
            raise ValueError(f"Invalid task_type '{task}' on {rid}")
        if diff not in DIFFICULTY_LEVELS:
            raise ValueError(f"Invalid difficulty '{diff}' on {rid}")

        inp = row["input_text"].strip()
        tgt = row["target_text"].strip()
        if len(inp) < 25 or len(tgt) < 25:
            raise ValueError(f"Row {rid} has overly short input/target text.")

        norm_inp = inp.lower()
        norm_tgt = tgt.lower()
        if norm_inp in seen_inputs:
            raise ValueError(f"Duplicate input_text detected on {rid}")
        if norm_tgt in seen_targets:
            raise ValueError(f"Duplicate target_text detected on {rid}")
        seen_inputs.add(norm_inp)
        seen_targets.add(norm_tgt)

        for marker in FORMAT_MARKERS.get(task, ()):
            if marker not in tgt:
                raise ValueError(f"Row {rid} ({task}) missing required output marker '{marker}'.")

        task_counts[task] += 1
        diff_counts[diff] += 1
        subject_counts[row["subject"]] += 1

    # Check split disjointness (no data leakage)
    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    test_ids = {r["id"] for r in test_rows}
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("Data leakage: overlapping IDs found between train/val/test splits.")
    if (train_ids | val_ids | test_ids) != seen_ids:
        raise ValueError("Split IDs do not match full_dataset IDs.")

    # Check within-task near-duplicate outputs (Jaccard >= 0.90)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in full_rows:
        by_task.setdefault(row["task_type"], []).append(row)
    for task, items in by_task.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                sim = jaccard_similarity(items[i]["target_text"], items[j]["target_text"])
                if sim >= 0.90:
                    raise ValueError(
                        f"Near-duplicate target_text ({sim:.2f}) in {task}: "
                        f"{items[i]['id']} vs {items[j]['id']}"
                    )

    max_input_tokens = 0
    max_target_tokens = 0
    if check_token_lengths:
        tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small", local_files_only=True)
        for row in full_rows:
            in_len = len(tokenizer.encode(row["input_text"]))
            out_len = len(tokenizer.encode(row["target_text"]))
            max_input_tokens = max(max_input_tokens, in_len)
            max_target_tokens = max(max_target_tokens, out_len)
            if in_len > 512:
                raise ValueError(f"Row {row['id']} input_text exceeds 512 tokens ({in_len}).")
            if out_len > 256:
                raise ValueError(f"Row {row['id']} target_text exceeds 256 tokens ({out_len}).")

    return {
        "total": len(full_rows),
        "splits": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "task_counts": dict(task_counts),
        "difficulty_counts": dict(diff_counts),
        "subject_counts": dict(subject_counts),
        "max_input_tokens": max_input_tokens,
        "max_target_tokens": max_target_tokens,
    }


def main() -> None:
    try:
        summary = validate_dataset()
    except Exception as exc:
        print(f"Dataset validation FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    print("Dataset validation PASSED:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
