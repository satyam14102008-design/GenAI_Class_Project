"""Feature 1: Text Tutoring service."""

from __future__ import annotations

from app.core.model_manager import ModelManager
from app.core.prompts import build_text_tutor_prompt
from app.schemas.tutor import TextTutorRequest, TextTutorResponse


class TextTutorService:
    """Answers conceptual questions tailored to student learning level."""

    def __init__(self, models: ModelManager) -> None:
        self.models = models

    def answer(self, request: TextTutorRequest) -> TextTutorResponse:
        prompt = build_text_tutor_prompt(
            question=request.question,
            level=request.level.value,
            subject=request.subject,
        )
        answer_text = self.models.generate_text(prompt)
        return TextTutorResponse(
            question=request.question,
            level=request.level,
            subject=request.subject,
            answer=answer_text,
            model_used=self.models.active_t5_label(),
        )
