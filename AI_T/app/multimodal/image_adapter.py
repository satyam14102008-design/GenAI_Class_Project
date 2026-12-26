"""Image preprocessing + BLIP caption adapter producing encoder-compatible input."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from app.core.exceptions import EmptyContentError, MediaProcessingError
from app.core.prompts import build_image_analysis_prompt


class ImageAdapter:
    """Converts uploaded images into BLIP captions and encoder-ready prompts."""

    def __init__(self, caption_fn: Any) -> None:
        self._caption_fn = caption_fn

    def load_rgb(self, image_path: Path, filename: str) -> Image.Image:
        try:
            with Image.open(image_path) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise MediaProcessingError(f"Could not decode image '{filename}': {exc}") from exc

    def process(
        self,
        image_path: Path,
        *,
        filename: str,
        level: str = "beginner",
        question: str | None = None,
    ) -> tuple[str, str]:
        rgb = self.load_rgb(image_path, filename)
        caption = self._caption_fn(rgb)
        if not caption.strip():
            raise EmptyContentError("BLIP produced an empty description for the uploaded image.")
        prompt = build_image_analysis_prompt(
            visual_description=caption,
            level=level,
            question=question,
        )
        return caption, prompt
