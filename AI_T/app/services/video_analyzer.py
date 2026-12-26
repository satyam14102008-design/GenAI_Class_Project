"""Feature 4: Video Analysis service using OpenCV frame extraction + BLIP + FLAN-T5."""

from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image

from app.config import Settings
from app.core.exceptions import EmptyContentError, MediaProcessingError
from app.core.model_manager import ModelManager
from app.multimodal.video_adapter import VideoAdapter
from app.schemas.common import DifficultyLevel
from app.schemas.tutor import FrameObservation, VideoAnalysisResponse
from app.services.parsing import extract_labeled_sections


def extract_video_frames(
    video_path: Path,
    *,
    sample_fps: float = 0.5,
    max_frames: int = 6,
) -> tuple[float, list[tuple[float, Image.Image]]]:
    """Sample evenly spaced RGB frames from a video using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError("OpenCV could not open the uploaded video file.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            fps = 24.0
        duration = total_frames / fps if total_frames > 0 else 0.0

        frames: list[tuple[float, Image.Image]] = []
        if total_frames > 0:
            step = max(1, int(round(fps / max(sample_fps, 0.1))))
            indices = list(range(0, total_frames, step))
            if len(indices) > max_frames:
                # Evenly sample across the whole video duration
                indices = sorted(
                    {int(round(i * (total_frames - 1) / (max_frames - 1))) for i in range(max_frames)}
                )

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append((round(idx / fps, 2), Image.fromarray(rgb)))
        else:
            # Fallback sequential read when container omits frame count metadata
            frame_idx = 0
            stride = max(1, int(round(fps / max(sample_fps, 0.1))))
            while len(frames) < max_frames:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if frame_idx % stride == 0:
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frames.append((round(frame_idx / fps, 2), Image.fromarray(rgb)))
                frame_idx += 1
            duration = round(frame_idx / fps, 2)

        if not frames:
            raise EmptyContentError("No readable video frames could be extracted from the file.")

        return round(duration, 2), frames
    finally:
        cap.release()


class VideoAnalyzerService:
    """Samples video frames with OpenCV, captions with BLIP, and summarizes via the split pipeline."""

    def __init__(self, models: ModelManager, settings: Settings) -> None:
        self.models = models
        self.settings = settings
        self.adapter = VideoAdapter(
            caption_fn=models.caption_image,
            sample_fps=settings.video_sample_fps,
            max_frames=settings.video_max_frames,
        )

    def analyze(
        self,
        video_path: Path,
        *,
        filename: str,
        level: DifficultyLevel,
        question: str | None = None,
    ) -> VideoAnalysisResponse:
        duration_sec, observations, prompt = self.adapter.process(
            video_path,
            level=level.value,
            question=question,
        )
        raw_output = self.models.generate_text(prompt)
        sections = extract_labeled_sections(raw_output, ("Summary", "Key Concepts", "Explanation"))

        return VideoAnalysisResponse(
            filename=filename,
            level=level,
            duration_sec=duration_sec,
            frames_analyzed=len(observations),
            frame_observations=observations,
            summary=sections["Summary"] or raw_output,
            key_concepts=sections["Key Concepts"] or "Visual sequence concepts",
            explanation=sections["Explanation"] or raw_output,
        )
