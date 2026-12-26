"""Feature 5: Document Analysis service using PyMuPDF + FLAN-T5."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from app.config import Settings
from app.core.exceptions import EmptyContentError, MediaProcessingError
from app.core.model_manager import ModelManager
from app.multimodal.document_adapter import DocumentAdapter
from app.schemas.common import DifficultyLevel
from app.schemas.tutor import DocumentAnalysisResponse
from app.services.parsing import extract_labeled_sections


def extract_pdf_text(pdf_path: Path, *, max_pages: int = 30) -> tuple[int, int, str]:
    """Extract embedded text from up to max_pages of a PDF using PyMuPDF."""
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise MediaProcessingError(f"Failed to open PDF file: {exc}") from exc

    try:
        total_pages = doc.page_count
        if total_pages == 0:
            raise EmptyContentError("The uploaded PDF contains zero pages.")

        pages_to_read = min(total_pages, max_pages)
        chunks: list[str] = []
        for page_idx in range(pages_to_read):
            page_text = doc.load_page(page_idx).get_text("text").strip()
            if page_text:
                chunks.append(page_text)

        combined = "\n".join(chunks).strip()
        if len(combined) < 20:
            raise EmptyContentError(
                "No extractable digital text found in this PDF. "
                "Scanned image-only PDFs require OCR, which is not supported."
            )
        return total_pages, pages_to_read, combined
    finally:
        doc.close()


def select_relevant_excerpt(text: str, question: str | None = None, max_chars: int = 1200) -> str:
    """Split text into bounded chunks and pick the best-matching chunk for FLAN-T5's context window."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized

    words = normalized.split()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for w in words:
        if current_len + len(w) + 1 > max_chars and current:
            chunks.append(" ".join(current))
            current = [w]
            current_len = len(w)
        else:
            current.append(w)
            current_len += len(w) + 1
    if current:
        chunks.append(" ".join(current))

    if not question:
        return chunks[0]

    q_terms = {t for t in re.findall(r"[a-z0-9]{3,}", question.lower())}
    if not q_terms:
        return chunks[0]

    best_chunk = max(
        chunks,
        key=lambda ch: sum(1 for t in q_terms if t in ch.lower()),
    )
    return best_chunk


class DocumentAnalyzerService:
    """Extracts digital PDF content via PyMuPDF and explains it via the split pipeline."""

    def __init__(self, models: ModelManager, settings: Settings) -> None:
        self.models = models
        self.settings = settings
        self.adapter = DocumentAdapter(max_pages=settings.max_pdf_pages, max_excerpt_chars=1200)

    def analyze(
        self,
        pdf_path: Path,
        *,
        filename: str,
        level: DifficultyLevel,
        question: str | None = None,
    ) -> DocumentAnalysisResponse:
        total_pages, pages_processed, extracted_chars, prompt = self.adapter.process(
            pdf_path,
            level=level.value,
            question=question,
        )
        raw_output = self.models.generate_text(prompt)
        sections = extract_labeled_sections(raw_output, ("Summary", "Key Takeaways", "Explanation"))

        return DocumentAnalysisResponse(
            filename=filename,
            level=level,
            page_count=total_pages,
            pages_processed=pages_processed,
            extracted_chars=extracted_chars,
            summary=sections["Summary"] or raw_output,
            key_takeaways=sections["Key Takeaways"] or "Core points extracted from document.",
            explanation=sections["Explanation"] or raw_output,
        )
