"""Tests for canonical prompt builders, output parsers, device selection, and file utilities."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import pytest
from starlette.datastructures import UploadFile

from app.core.device import resolve_device
from app.core.exceptions import FileTooLargeError, UnsupportedFileError
from app.core.prompts import (
    build_audio_evaluation_prompt,
    build_document_analysis_prompt,
    build_image_analysis_prompt,
    build_knowledge_gap_prompt,
    build_mock_test_prompt,
    build_text_tutor_prompt,
    build_video_analysis_prompt,
)
from app.services.parsing import extract_labeled_sections, parse_mcq_output
from app.utils.file_utils import IMAGE_EXTENSIONS, temporary_upload_file, validate_extension


def test_prompt_builders_include_task_tags_and_content() -> None:
    assert "[Task: Text Tutoring | Level: beginner]" in build_text_tutor_prompt("What is DNA?", "beginner", "Biology")
    assert "[Task: Image Analysis | Level: intermediate]" in build_image_analysis_prompt("a circuit", "intermediate")
    assert "[Task: Audio Answer Evaluation | Level: advanced]" in build_audio_evaluation_prompt("Q", "Ans", "advanced")
    assert "Frame 1: start" in build_video_analysis_prompt(["start", "end"], "beginner")
    assert "[Task: Document Analysis | Level: beginner]" in build_document_analysis_prompt("Some PDF text", "beginner")
    assert "Number of Questions: 1" in build_mock_test_prompt("Gravity", "beginner", 1)
    assert "[Task: Knowledge Gap Identification | Level: intermediate]" in build_knowledge_gap_prompt(
        "Fractions", "1/2 + 1/3 = 2/5", "intermediate"
    )


def test_extract_labeled_sections_and_fallback() -> None:
    text = (
        "Missing Concepts: Common denominators\n"
        "Misconceptions: Adding bottoms directly\n"
        "Next Steps: Practice fraction bars"
    )
    parsed = extract_labeled_sections(text, ("Missing Concepts", "Misconceptions", "Next Steps"))
    assert parsed["Missing Concepts"] == "Common denominators"
    assert parsed["Misconceptions"] == "Adding bottoms directly"
    assert parsed["Next Steps"] == "Practice fraction bars"

    fallback = extract_labeled_sections("Unstructured summary text", ("Summary", "Explanation"))
    assert fallback["Summary"] == "Unstructured summary text"


def test_parse_mcq_output() -> None:
    raw = (
        "Q1: What is 2 + 2?\n"
        "A) 3\nB) 4\nC) 5\nD) 6\n"
        "Answer: B\n"
        "Explanation: Two plus two equals four."
    )
    items = parse_mcq_output(raw)
    assert len(items) == 1
    assert items[0].correct_answer == "B"
    assert items[0].options["B"] == "4"


def test_resolve_device_cpu_fallback() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("invalid_device").type == "cpu"


def test_validate_extension_rejects_bad_suffix() -> None:
    assert validate_extension("diagram.PNG", IMAGE_EXTENSIONS) == ".png"
    with pytest.raises(UnsupportedFileError):
        validate_extension("malware.exe", IMAGE_EXTENSIONS)


def test_temporary_upload_file_cleans_up_and_enforces_limit() -> None:
    async def _run() -> None:
        upload = UploadFile(filename="photo.png", file=io.BytesIO(b"12345678"))
        captured_path: Path | None = None
        async with temporary_upload_file(upload, allowed_extensions=IMAGE_EXTENSIONS, max_bytes=1024) as path:
            captured_path = path
            assert path.exists()
            assert path.read_bytes() == b"12345678"
        assert captured_path is not None and not captured_path.exists()

        oversized = UploadFile(filename="big.png", file=io.BytesIO(b"x" * 200))
        with pytest.raises(FileTooLargeError):
            async with temporary_upload_file(oversized, allowed_extensions=IMAGE_EXTENSIONS, max_bytes=50):
                pass

    asyncio.run(_run())
