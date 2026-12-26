"""Feature 2: Image Analysis service using ImageAdapter (BLIP) + separated Encoder-Decoder."""

from __future__ import annotations

from pathlib import Path

from app.core.model_manager import ModelManager
from app.multimodal.image_adapter import ImageAdapter
from app.schemas.common import DifficultyLevel
from app.schemas.tutor import ImageAnalysisResponse


class ImageAnalyzerService:
    """Generates visual captions via BLIP and educational explanations via the split pipeline."""

    def __init__(self, models: ModelManager) -> None:
        self.models = models
        self.adapter = ImageAdapter(caption_fn=models.caption_image)

    def analyze(
        self,
        image_path: Path,
        *,
        filename: str,
        level: DifficultyLevel,
        question: str | None = None,
    ) -> ImageAnalysisResponse:
        caption, prompt = self.adapter.process(
            image_path,
            filename=filename,
            level=level.value,
            question=question,
        )
        explanation = self.models.generate_text(prompt)
        return ImageAnalysisResponse(
            filename=filename,
            level=level,
            question=question,
            visual_caption=caption,
            explanation=explanation,
        )
