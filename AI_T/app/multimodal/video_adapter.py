"""Video frame sampling + BLIP caption adapter producing encoder-compatible input."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.exceptions import EmptyContentError
from app.core.prompts import build_video_analysis_prompt
from app.schemas.tutor import FrameObservation


class VideoAdapter:
    """Samples video frames with OpenCV, captions with BLIP, and builds encoder prompts."""

    def __init__(self, caption_fn: Any, sample_fps: float = 0.5, max_frames: int = 6) -> None:
        self._caption_fn = caption_fn
        self.sample_fps = sample_fps
        self.max_frames = max_frames

    def process(
        self,
        video_path: Path,
        *,
        level: str = "beginner",
        question: str | None = None,
    ) -> tuple[float, list[FrameObservation], str]:
        from app.services.video_analyzer import extract_video_frames

        duration_sec, sampled = extract_video_frames(
            video_path,
            sample_fps=self.sample_fps,
            max_frames=self.max_frames,
        )
        observations: list[FrameObservation] = []
        captions: list[str] = []
        for ts, img in sampled:
            caption = self._caption_fn(img)
            if caption:
                observations.append(FrameObservation(timestamp_sec=ts, caption=caption))
                captions.append(caption)

        if not captions:
            raise EmptyContentError("BLIP did not produce descriptions for any extracted video frames.")

        prompt = build_video_analysis_prompt(
            frame_descriptions=captions,
            level=level,
            question=question,
        )
        return duration_sec, observations, prompt
