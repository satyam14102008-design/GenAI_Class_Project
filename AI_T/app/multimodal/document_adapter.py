"""PDF document extraction adapter producing encoder-compatible input."""

from __future__ import annotations

from pathlib import Path

from app.core.prompts import build_document_analysis_prompt


class DocumentAdapter:
    """Extracts embedded PDF text via PyMuPDF and builds bounded encoder prompts."""

    def __init__(self, max_pages: int = 30, max_excerpt_chars: int = 1200) -> None:
        self.max_pages = max_pages
        self.max_excerpt_chars = max_excerpt_chars

    def process(
        self,
        pdf_path: Path,
        *,
        level: str = "beginner",
        question: str | None = None,
    ) -> tuple[int, int, int, str]:
        from app.services.document_analyzer import extract_pdf_text, select_relevant_excerpt

        total_pages, pages_processed, full_text = extract_pdf_text(
            pdf_path,
            max_pages=self.max_pages,
        )
        excerpt = select_relevant_excerpt(
            full_text,
            question=question,
            max_chars=self.max_excerpt_chars,
        )
        prompt = build_document_analysis_prompt(
            document_text=excerpt,
            level=level,
            question=question,
        )
        return total_pages, pages_processed, len(full_text), prompt
