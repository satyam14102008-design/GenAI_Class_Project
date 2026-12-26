"""Build clean AI Tutor datasets for BERT MLM Encoder (/predict) and GPT-2 CLM Decoder (/generate).

Derived directly from the curated 500-example educational dataset in data/processed/,
stripping prompt-template boilerplate so:
  - BERT MLM trains on pure educational statements & key concepts for accurate [MASK] predictions.
  - GPT-2 CLM trains on clean AI Tutor Q&A and factual explanations for accurate text generation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

_NOISE_PREFIXES = (
    "[Task:",
    "Generate multiple-choice questions",
    "Evaluate the answer using this format",
    "Respond using this format",
    "Identify learning gaps using this exact format",
    "Explain the concept and answer",
    "Provide a clear educational explanation",
    "Number of Questions:",
    "Q1: <question>",
    "A) <option>",
    "B) <option>",
    "C) <option>",
    "D) <option>",
    "Answer: <",
    "Explanation: <",
    "Assessment: <",
    "Feedback: <",
    "Key Concept: <",
    "Summary: <",
    "Key Concepts: <",
    "Key Takeaways: <",
    "Missing Concepts: <",
    "Misconceptions: <",
    "Next Steps: <",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _extract_field(text: str, prefix: str) -> str:
    match = re.search(rf"(?im)^{re.escape(prefix)}\s*:\s*(.+)$", text)
    return " ".join(match.group(1).split()) if match else ""


def _clean_sentence(text: str) -> str:
    return " ".join((text or "").strip().split())


def extract_mlm_sentences(rows: list[dict[str, Any]]) -> list[str]:
    """Extract clean academic sentences suitable for BERT Masked Language Modeling."""
    sentences: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = _clean_sentence(raw)
        # Strip leading labels like "Explanation:" or "Summary:"
        cleaned = re.sub(
            r"^(Summary|Key Takeaways|Key Concepts|Key Concept|Explanation|Feedback|Next Steps|Expected Key Points|Reference Concept|Document Excerpt)\s*:\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if len(cleaned) < 25 or any(cleaned.startswith(p) for p in _NOISE_PREFIXES):
            return
        if "<" in cleaned and ">" in cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            sentences.append(cleaned)

    for row in rows:
        inp = row.get("input_text", "")
        tgt = row.get("target_text", "")
        task = row.get("task_type", "")

        if task == "text_tutoring":
            for part in re.split(r"(?<=[.!?])\s+", tgt):
                _add(part)
        elif task == "mock_test_generation":
            exp = _extract_field(tgt, "Explanation")
            if exp:
                _add(exp)
        elif task == "audio_evaluation":
            ref = _extract_field(inp, "Expected Key Points")
            kc = _extract_field(tgt, "Key Concept")
            fb = _extract_field(tgt, "Feedback")
            for item in (ref, kc, fb):
                if item:
                    _add(item)
        elif task in ("document_analysis", "video_analysis"):
            for lbl in ("Summary", "Key Takeaways", "Key Concepts", "Explanation"):
                val = _extract_field(tgt, lbl)
                if val:
                    _add(val)
            if task == "document_analysis":
                excerpt = _extract_field(inp, "Document Excerpt")
                if excerpt:
                    for part in re.split(r"(?<=[.!?])\s+", excerpt):
                        _add(part)
        elif task == "image_analysis":
            for part in re.split(r"(?<=[.!?])\s+", tgt):
                _add(part)
        elif task == "knowledge_gap_identification":
            ref = _extract_field(inp, "Reference Concept")
            ns = _extract_field(tgt, "Next Steps")
            for item in (ref, ns):
                if item:
                    _add(item)

    return sentences


def extract_clm_documents(rows: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, str]]]:
    """Extract clean AI Tutor factual text & Q/A documents for GPT-2 fine-tuning."""
    docs: list[str] = []
    qa_pairs: list[dict[str, str]] = []

    for row in rows:
        inp = row.get("input_text", "")
        tgt = row.get("target_text", "")
        task = row.get("task_type", "")
        subject = row.get("subject", "General")
        level = row.get("difficulty", "beginner")

        if task == "text_tutoring":
            q = _extract_field(inp, "Question")
            a = _clean_sentence(tgt)
            if q and a:
                docs.append(f"Question: {q}\nAnswer: {a}")
                docs.append(a)
                qa_pairs.append({"subject": subject, "level": level, "task": task, "prompt": q, "response": a})
        elif task == "document_analysis":
            excerpt = _extract_field(inp, "Document Excerpt")
            q = _extract_field(inp, "Question")
            summary = _extract_field(tgt, "Summary")
            takeaways = _extract_field(tgt, "Key Takeaways")
            explanation = _extract_field(tgt, "Explanation")
            body = " ".join(p for p in (summary, takeaways, explanation) if p)
            if excerpt:
                docs.append(excerpt)
            if body:
                if q:
                    docs.append(f"Question: {q}\nAnswer: {body}")
                    qa_pairs.append({"subject": subject, "level": level, "task": task, "prompt": q, "response": body})
                else:
                    docs.append(body)
        elif task == "image_analysis":
            q = _extract_field(inp, "Student Question")
            a = _clean_sentence(tgt)
            if a:
                docs.append(f"Question: {q}\nAnswer: {a}" if q else a)
                if q:
                    qa_pairs.append({"subject": subject, "level": level, "task": task, "prompt": q, "response": a})
        elif task == "audio_evaluation":
            q = _extract_field(inp, "Question")
            ref = _extract_field(inp, "Expected Key Points")
            kc = _extract_field(tgt, "Key Concept")
            if q and ref:
                docs.append(f"Question: {q}\nAnswer: {ref} {kc}".strip())
                qa_pairs.append({"subject": subject, "level": level, "task": task, "prompt": q, "response": ref})
        elif task == "video_analysis":
            summary = _extract_field(tgt, "Summary")
            concepts = _extract_field(tgt, "Key Concepts")
            explanation = _extract_field(tgt, "Explanation")
            body = " ".join(p for p in (summary, concepts, explanation) if p)
            if body:
                docs.append(body)
        elif task == "mock_test_generation":
            exp = _extract_field(tgt, "Explanation")
            q_match = re.search(r"(?im)^Q1:\s*(.+)$", tgt)
            if q_match and exp:
                q_txt = _clean_sentence(q_match.group(1))
                docs.append(f"Question: {q_txt}\nAnswer: {exp}")
                docs.append(exp)
                qa_pairs.append({"subject": subject, "level": level, "task": task, "prompt": q_txt, "response": exp})
        elif task == "knowledge_gap_identification":
            ref = _extract_field(inp, "Reference Concept")
            topic = _extract_field(inp, "Topic")
            ns = _extract_field(tgt, "Next Steps")
            if ref:
                docs.append(f"{topic}: {ref}" if topic else ref)
                if ns:
                    docs.append(f"{ref} {ns}")

    return docs, qa_pairs


def build_datasets(processed_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    all_qa: list[dict[str, str]] = []

    for split in ("train", "val", "test"):
        rows = _load_jsonl(processed_dir / f"{split}.jsonl")
        mlm_sents = extract_mlm_sentences(rows)
        clm_docs, qa_pairs = extract_clm_documents(rows)
        all_qa.extend(qa_pairs)

        (processed_dir / f"encoder_mlm_{split}.txt").write_text(
            "\n".join(mlm_sents) + "\n", encoding="utf-8"
        )
        (processed_dir / f"decoder_clm_{split}.txt").write_text(
            "\n\n<|endoftext|>\n\n".join(clm_docs) + "\n", encoding="utf-8"
        )
        summary[split] = {
            "source_rows": len(rows),
            "encoder_mlm_sentences": len(mlm_sents),
            "decoder_clm_documents": len(clm_docs),
            "qa_pairs": len(qa_pairs),
        }

    qa_path = processed_dir / "ai_tutor_qa_pairs.jsonl"
    with qa_path.open("w", encoding="utf-8") as fh:
        for pair in all_qa:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    summary["total_qa_pairs"] = len(all_qa)
    summary["qa_path"] = str(qa_path)
    return summary


if __name__ == "__main__":
    print(json.dumps(build_datasets(), indent=2))
