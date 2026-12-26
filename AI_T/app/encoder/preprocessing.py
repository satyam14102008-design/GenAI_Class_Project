"""Input preprocessing and multimodal prompt adapters for the independent Encoder."""

from __future__ import annotations

import re
from dataclasses import dataclass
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

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class PreprocessedInput:
    """Normalized encoder input ready for tokenization."""

    text: str
    modality: str = "text"
    task_type: str | None = None
    char_count: int = 0
    metadata: dict[str, Any] | None = None


class EncoderPreprocessor:
    """Normalizes raw text and multimodal context into encoder-compatible prompts."""

    def __init__(self, *, max_chars: int = 8000) -> None:
        self.max_chars = max_chars

    def normalize_text(self, text: str) -> str:
        """Clean excessive whitespace and control characters while preserving structure."""
        if not text:
            return ""
        cleaned = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
        cleaned = "\n".join(_WHITESPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n"))
        cleaned = _NEWLINE_RE.sub("\n\n", cleaned).strip()
        if len(cleaned) > self.max_chars:
            cleaned = cleaned[: self.max_chars].rstrip()
        return cleaned

    def prepare(
        self,
        text: str,
        *,
        modality: str = "text",
        task_type: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> PreprocessedInput:
        """Normalize text or adapt multimodal context dictionaries into encoder input."""
        ctx = context or {}
        if modality == "image" and "visual_description" in ctx:
            formatted = build_image_analysis_prompt(
                visual_description=str(ctx["visual_description"]),
                level=str(ctx.get("level", "beginner")),
                question=text or ctx.get("question"),
            )
        elif modality == "audio" and "transcript" in ctx:
            formatted = build_audio_evaluation_prompt(
                question=text or str(ctx.get("question", "")),
                transcript=str(ctx["transcript"]),
                level=str(ctx.get("level", "beginner")),
                expected_answer=ctx.get("expected_answer"),
            )
        elif modality == "video" and "frame_descriptions" in ctx:
            formatted = build_video_analysis_prompt(
                frame_descriptions=list(ctx["frame_descriptions"]),
                level=str(ctx.get("level", "beginner")),
                question=text or ctx.get("question"),
            )
        elif modality == "document" and "document_text" in ctx:
            formatted = build_document_analysis_prompt(
                document_text=str(ctx["document_text"]),
                level=str(ctx.get("level", "beginner")),
                question=text or ctx.get("question"),
            )
        elif task_type == "text_tutoring" and ctx.get("wrap_prompt", False):
            formatted = build_text_tutor_prompt(
                question=text,
                level=str(ctx.get("level", "beginner")),
                subject=ctx.get("subject"),
            )
        elif task_type == "mock_test_generation" and ctx.get("wrap_prompt", False):
            formatted = build_mock_test_prompt(
                topic=text,
                level=str(ctx.get("level", "beginner")),
                num_questions=int(ctx.get("num_questions", 1)),
                focus_hint=ctx.get("focus_hint"),
            )
        elif task_type == "knowledge_gap_identification" and "student_response" in ctx:
            formatted = build_knowledge_gap_prompt(
                topic=text,
                student_response=str(ctx["student_response"]),
                level=str(ctx.get("level", "beginner")),
                reference_answer=ctx.get("reference_answer"),
            )
        else:
            formatted = self.normalize_text(text)

        normalized = self.normalize_text(formatted)
        if not normalized:
            raise ValueError("Preprocessed encoder input is empty.")

        return PreprocessedInput(
            text=normalized,
            modality=modality,
            task_type=task_type,
            char_count=len(normalized),
            metadata=ctx or None,
        )

    def prepare_batch(
        self,
        texts: list[str],
        *,
        modality: str = "text",
        task_type: str | None = None,
    ) -> list[PreprocessedInput]:
        """Preprocess a batch of text inputs."""
        return [
            self.prepare(item, modality=modality, task_type=task_type)
            for item in texts
        ]
