"""Feature 3: Audio Answer Evaluation service using Whisper + FLAN-T5."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from app.core.exceptions import EmptyContentError, MediaProcessingError
from app.core.model_manager import ModelManager
from app.multimodal.audio_adapter import AudioAdapter
from app.schemas.common import DifficultyLevel
from app.schemas.tutor import AudioEvaluationResponse
from app.services.parsing import extract_labeled_sections

TARGET_SAMPLE_RATE = 16000
CHUNK_SECONDS = 30


def _resample_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32)
    duration = len(samples) / float(orig_sr)
    target_len = max(1, int(round(duration * target_sr)))
    old_idx = np.linspace(0.0, len(samples) - 1, num=len(samples), dtype=np.float64)
    new_idx = np.linspace(0.0, len(samples) - 1, num=target_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, samples).astype(np.float32)


def load_audio_mono_16k(audio_path: Path) -> np.ndarray:
    """Load audio into 16 kHz mono float32 array using soundfile or ffmpeg conversion."""
    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        return _resample_linear(mono, sr, TARGET_SAMPLE_RATE)
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise MediaProcessingError(
                "Unable to decode audio format directly and ffmpeg is not available on PATH."
            )

        fd, tmp_wav_raw = tempfile.mkstemp(prefix="ai_tutor_wav_", suffix=".wav")
        os.close(fd)
        tmp_wav = Path(tmp_wav_raw)
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(audio_path),
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-f",
                    "wav",
                    str(tmp_wav),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise MediaProcessingError(f"ffmpeg audio decoding failed: {proc.stderr.strip()[:200]}")
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
            return _resample_linear(data.mean(axis=1), sr, TARGET_SAMPLE_RATE)
        except MediaProcessingError:
            raise
        except Exception as exc:
            raise MediaProcessingError(f"Failed to decode audio file: {exc}") from exc
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)


class AudioEvaluatorService:
    """Transcribes student spoken answers via Whisper and evaluates via the split pipeline."""

    def __init__(self, models: ModelManager) -> None:
        self.models = models
        self.adapter = AudioAdapter(
            transcribe_fn=models.transcribe_audio,
            sample_rate=TARGET_SAMPLE_RATE,
            chunk_seconds=CHUNK_SECONDS,
        )

    def evaluate(
        self,
        audio_path: Path,
        *,
        filename: str,
        question: str,
        level: DifficultyLevel,
        expected_answer: str | None = None,
    ) -> AudioEvaluationResponse:
        transcript, prompt = self.adapter.process(
            audio_path,
            question=question,
            level=level.value,
            expected_answer=expected_answer,
        )
        raw_eval = self.models.generate_text(prompt)
        sections = extract_labeled_sections(raw_eval, ("Assessment", "Feedback", "Key Concept"))

        return AudioEvaluationResponse(
            filename=filename,
            question=question,
            level=level,
            transcript=transcript,
            assessment=sections["Assessment"] or "Partially Correct",
            feedback=sections["Feedback"] or raw_eval,
            key_concept=sections["Key Concept"] or question,
            raw_evaluation=raw_eval,
        )
