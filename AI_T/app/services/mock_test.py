"""Feature 6: Mock Test Generation service using FLAN-T5 (+LoRA)."""

from __future__ import annotations

from app.core.model_manager import ModelManager
from app.core.prompts import build_mock_test_prompt
from app.schemas.tutor import MCQItem, MockTestRequest, MockTestResponse
from app.services.parsing import parse_mcq_output

FOCUS_ANGLES = (
    "Core definitions and fundamentals",
    "Practical application or calculation",
    "Conceptual mechanism or cause and effect",
    "Comparison and edge cases",
    "Problem solving and interpretation",
)


class MockTestService:
    """Generates structured multiple-choice questions with answers and explanations."""

    def __init__(self, models: ModelManager) -> None:
        self.models = models

    def generate(self, request: MockTestRequest) -> MockTestResponse:
        questions: list[MCQItem] = []
        raw_outputs: list[str] = []
        seen_stems: set[str] = set()

        # Generate one MCQ per focus angle so flan-t5-small stays within token budget without truncation
        for idx in range(request.num_questions):
            angle = FOCUS_ANGLES[idx % len(FOCUS_ANGLES)]
            prompt = build_mock_test_prompt(
                topic=request.topic,
                level=request.level.value,
                num_questions=1,
                focus_hint=angle,
            )
            use_sampling = idx > 0
            raw = self.models.generate_text(
                prompt,
                do_sample=use_sampling,
                temperature=0.75,
                top_p=0.9,
            )
            raw_outputs.append(raw)
            parsed = parse_mcq_output(raw)
            for item in parsed:
                stem = item.question.lower().strip()
                if stem not in seen_stems:
                    seen_stems.add(stem)
                    questions.append(item)
                    break

        return MockTestResponse(
            topic=request.topic,
            level=request.level,
            requested_questions=request.num_questions,
            questions=questions,
            raw_outputs=raw_outputs,
        )
