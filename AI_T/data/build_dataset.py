"""Build the 500-example educational JSONL dataset and stratified train/val/test splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.core.prompts import (
    build_audio_evaluation_prompt,
    build_document_analysis_prompt,
    build_image_analysis_prompt,
    build_knowledge_gap_prompt,
    build_mock_test_prompt,
    build_text_tutor_prompt,
    build_video_analysis_prompt,
)
from data.banks.audio_evaluation_bank import AUDIO_EVALUATION_ENTRIES
from data.banks.document_analysis_bank import DOCUMENT_ANALYSIS_ENTRIES
from data.banks.image_analysis_bank import IMAGE_ANALYSIS_ENTRIES
from data.banks.knowledge_gap_bank import KNOWLEDGE_GAP_ENTRIES
from data.banks.mock_test_bank import MOCK_TEST_ENTRIES
from data.banks.text_tutoring_bank import TEXT_TUTORING_ENTRIES
from data.banks.video_analysis_bank import VIDEO_ANALYSIS_ENTRIES

PROCESSED_DIR = Path(__file__).resolve().parent / "processed"


def assemble_records() -> list[dict[str, Any]]:
    """Assemble all 500 curated records using canonical inference prompt templates."""
    records: list[dict[str, Any]] = []
    idx = 1

    def _add(task_type: str, difficulty: str, subject: str, input_text: str, target_text: str) -> None:
        nonlocal idx
        records.append(
            {
                "id": f"edu_{idx:04d}",
                "task_type": task_type,
                "difficulty": difficulty,
                "subject": subject,
                "input_text": input_text.strip(),
                "target_text": target_text.strip(),
            }
        )
        idx += 1

    for subject, difficulty, question, answer in TEXT_TUTORING_ENTRIES:
        _add(
            "text_tutoring",
            difficulty,
            subject,
            build_text_tutor_prompt(question=question, level=difficulty, subject=subject),
            answer,
        )

    for subject, difficulty, visual_desc, question, explanation in IMAGE_ANALYSIS_ENTRIES:
        _add(
            "image_analysis",
            difficulty,
            subject,
            build_image_analysis_prompt(visual_description=visual_desc, level=difficulty, question=question),
            explanation,
        )

    for subject, difficulty, question, expected, transcript, output in AUDIO_EVALUATION_ENTRIES:
        _add(
            "audio_evaluation",
            difficulty,
            subject,
            build_audio_evaluation_prompt(
                question=question,
                transcript=transcript,
                level=difficulty,
                expected_answer=expected,
            ),
            output,
        )

    for subject, difficulty, frames, question, output in VIDEO_ANALYSIS_ENTRIES:
        _add(
            "video_analysis",
            difficulty,
            subject,
            build_video_analysis_prompt(frame_descriptions=frames, level=difficulty, question=question),
            output,
        )

    for subject, difficulty, doc_text, question, output in DOCUMENT_ANALYSIS_ENTRIES:
        _add(
            "document_analysis",
            difficulty,
            subject,
            build_document_analysis_prompt(document_text=doc_text, level=difficulty, question=question),
            output,
        )

    for subject, difficulty, topic, focus_hint, output in MOCK_TEST_ENTRIES:
        _add(
            "mock_test_generation",
            difficulty,
            subject,
            build_mock_test_prompt(topic=topic, level=difficulty, num_questions=1, focus_hint=focus_hint),
            output,
        )

    for subject, difficulty, topic, student_resp, ref_ans, output in KNOWLEDGE_GAP_ENTRIES:
        _add(
            "knowledge_gap_identification",
            difficulty,
            subject,
            build_knowledge_gap_prompt(
                topic=topic,
                student_response=student_resp,
                level=difficulty,
                reference_answer=ref_ans,
            ),
            output,
        )

    return records


def stratified_split(
    records: list[dict[str, Any]],
    *,
    val_count: int = 50,
    test_count: int = 50,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records into train, val, and test stratified by (task_type, difficulty)."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[(rec["task_type"], rec["difficulty"])].append(rec)

    for items in buckets.values():
        rng.shuffle(items)

    # Round-robin proportional allocation from shuffled strata
    strata_keys = sorted(buckets.keys())
    val_set: list[dict[str, Any]] = []
    test_set: list[dict[str, Any]] = []
    train_set: list[dict[str, Any]] = []

    # First pick 2 items per (task_type) where available, balancing difficulties
    task_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key in strata_keys:
        task_groups[key[0]].extend(buckets[key])

    # Interleave strata inside each task so val/test draw across beginner/intermediate/advanced
    interleaved_by_task: dict[str, list[dict[str, Any]]] = {}
    for task in sorted(task_groups.keys()):
        diff_lists = [buckets[(task, d)] for d in ("beginner", "intermediate", "advanced") if (task, d) in buckets]
        merged: list[dict[str, Any]] = []
        max_len = max((len(lst) for lst in diff_lists), default=0)
        for i in range(max_len):
            for lst in diff_lists:
                if i < len(lst):
                    merged.append(lst[i])
        interleaved_by_task[task] = merged

    total = len(records)
    tasks = sorted(interleaved_by_task.keys())

    # Allocate exact val_count and test_count proportionally per task
    val_quotas = {t: max(1, round(val_count * len(interleaved_by_task[t]) / total)) for t in tasks}
    test_quotas = {t: max(1, round(test_count * len(interleaved_by_task[t]) / total)) for t in tasks}

    def _adjust_quota(quotas: dict[str, int], target: int) -> None:
        while sum(quotas.values()) > target:
            largest = max(tasks, key=lambda t: quotas[t])
            quotas[largest] -= 1
        while sum(quotas.values()) < target:
            smallest = min(tasks, key=lambda t: quotas[t])
            quotas[smallest] += 1

    _adjust_quota(val_quotas, val_count)
    _adjust_quota(test_quotas, test_count)

    for task in tasks:
        items = interleaved_by_task[task]
        vq = val_quotas[task]
        tq = test_quotas[task]
        test_set.extend(items[:tq])
        val_set.extend(items[tq : tq + vq])
        train_set.extend(items[tq + vq :])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)
    return train_set, val_set, test_set


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write list of dicts to UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    records = assemble_records()
    train_rows, val_rows, test_rows = stratified_split(records, val_count=50, test_count=50, seed=42)

    write_jsonl(PROCESSED_DIR / "full_dataset.jsonl", records)
    write_jsonl(PROCESSED_DIR / "train.jsonl", train_rows)
    write_jsonl(PROCESSED_DIR / "val.jsonl", val_rows)
    write_jsonl(PROCESSED_DIR / "test.jsonl", test_rows)

    print(
        f"Built dataset: total={len(records)}, train={len(train_rows)}, "
        f"val={len(val_rows)}, test={len(test_rows)} in {PROCESSED_DIR}"
    )


if __name__ == "__main__":
    main()
