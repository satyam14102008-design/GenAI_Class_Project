"""Shared output parsers for structured FLAN-T5 responses."""

from __future__ import annotations

import re

from app.schemas.tutor import MCQItem


def extract_labeled_sections(text: str, labels: tuple[str, ...]) -> dict[str, str]:
    """Parse 'Label: value' sections from model output with graceful fallback."""
    results = {label: "" for label in labels}
    if not text.strip():
        return results

    pattern = re.compile(
        r"(?im)^(" + "|".join(re.escape(lbl) for lbl in labels) + r")\s*:\s*",
    )
    matches = list(pattern.finditer(text))
    if not matches:
        # Also support inline label occurrences separated by spaces
        inline_pattern = re.compile(
            r"(?i)(" + "|".join(re.escape(lbl) for lbl in labels) + r")\s*:\s*",
        )
        matches = list(inline_pattern.finditer(text))

    if not matches:
        results[labels[0]] = text.strip()
        return results

    for idx, match in enumerate(matches):
        matched_label_lower = match.group(1).lower()
        canonical_label = next(lbl for lbl in labels if lbl.lower() == matched_label_lower)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        value = " ".join(text[start:end].strip().split())
        if value and not results[canonical_label]:
            results[canonical_label] = value

    return results


def parse_mcq_output(raw_text: str) -> list[MCQItem]:
    """Parse structured MCQ output into validated MCQItem records."""
    text = raw_text.strip()
    if not text:
        return []

    # Split on Q1:, Q2:, etc.
    blocks = re.split(r"(?im)(?=^\s*Q\d+\s*:)", text)
    if len(blocks) == 1:
        blocks = re.split(r"(?i)(?=Q\d+\s*:)", text)

    items: list[MCQItem] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        q_match = re.search(r"(?is)Q\d+\s*:\s*(.+?)(?=\n?\s*A\))", block)
        opt_a = re.search(r"(?is)A\)\s*(.+?)(?=\n?\s*B\))", block)
        opt_b = re.search(r"(?is)B\)\s*(.+?)(?=\n?\s*C\))", block)
        opt_c = re.search(r"(?is)C\)\s*(.+?)(?=\n?\s*D\))", block)
        opt_d = re.search(r"(?is)D\)\s*(.+?)(?=\n?\s*Answer\s*:)", block)
        ans = re.search(r"(?is)Answer\s*:\s*([A-D])\b", block)
        exp = re.search(r"(?is)Explanation\s*:\s*(.+)$", block)

        if not (q_match and opt_a and opt_b and opt_c and opt_d and ans):
            continue

        items.append(
            MCQItem(
                question=" ".join(q_match.group(1).split()),
                options={
                    "A": " ".join(opt_a.group(1).split()),
                    "B": " ".join(opt_b.group(1).split()),
                    "C": " ".join(opt_c.group(1).split()),
                    "D": " ".join(opt_d.group(1).split()),
                },
                correct_answer=ans.group(1).upper(),
                explanation=" ".join(exp.group(1).split()) if exp else "See correct option above.",
            )
        )
    return items
