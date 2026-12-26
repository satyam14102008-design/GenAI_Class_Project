"""Feature 7: Knowledge Gap Identification service using FLAN-T5 (+LoRA)."""

from __future__ import annotations

from app.core.model_manager import ModelManager
from app.core.prompts import build_knowledge_gap_prompt
from app.schemas.tutor import KnowledgeGapRequest, KnowledgeGapResponse
from app.services.parsing import extract_labeled_sections


class KnowledgeGapService:
    """Identifies missing concepts, misconceptions, and next study steps from student responses."""

    def __init__(self, models: ModelManager) -> None:
        self.models = models

    def analyze(self, request: KnowledgeGapRequest) -> KnowledgeGapResponse:
        prompt = build_knowledge_gap_prompt(
            topic=request.topic,
            student_response=request.student_response,
            level=request.level.value,
            reference_answer=request.reference_answer,
        )
        raw_output = self.models.generate_text(prompt)
        sections = extract_labeled_sections(
            raw_output,
            ("Missing Concepts", "Misconceptions", "Next Steps"),
        )
        return KnowledgeGapResponse(
            topic=request.topic,
            level=request.level,
            missing_concepts=sections["Missing Concepts"] or raw_output,
            misconceptions=sections["Misconceptions"] or "None explicitly identified",
            next_steps=sections["Next Steps"] or "Review core concepts and practice examples.",
            raw_analysis=raw_output,
        )
