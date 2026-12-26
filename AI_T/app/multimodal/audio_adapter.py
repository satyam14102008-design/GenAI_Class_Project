"""Audio transcription adapter converting spoken answers into encoder-compatible prompts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.exceptions import EmptyContentError
from app.core.prompts import build_audio_evaluation_prompt


class AudioAdapter:
    """Chunks 16 kHz mono audio, runs Whisper transcription, and builds encoder prompts."""

    def __init__(self, transcribe_fn: Any, sample_rate: int = 16000, chunk_seconds: int = 30) -> None:
        self._transcribe_fn = transcribe_fn
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds

    def process(
        self,
        audio_path: Path,
        *,
        question: str,
        level: str = "beginner",
        expected_answer: str | None = None,
    ) -> tuple[str, str]:
        from app.services.audio_evaluator import load_audio_mono_16k

        audio = load_audio_mono_16k(audio_path)
        if len(audio) == 0:
            raise EmptyContentError("Audio file contains zero audio samples.")

        chunk_len = self.sample_rate * self.chunk_seconds
        parts: list[str] = []
        for start in range(0, len(audio), chunk_len):
            segment = audio[start : start + chunk_len]
            if len(segment) < int(0.1 * self.sample_rate):
                continue
            part = self._transcribe_fn(segment, sampling_rate=self.sample_rate)
            if part:
                parts.append(part)

        transcript = " ".join(parts).strip()
        if not transcript:
            raise EmptyContentError("No recognizable speech was transcribed from the audio file.")

        prompt = build_audio_evaluation_prompt(
            question=question,
            transcript=transcript,
            level=level,
            expected_answer=expected_answer,
        )
        return transcript, prompt
