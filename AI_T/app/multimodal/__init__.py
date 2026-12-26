"""Multimodal preprocessing and model adapters feeding the independent Encoder."""

from app.multimodal.audio_adapter import AudioAdapter
from app.multimodal.document_adapter import DocumentAdapter
from app.multimodal.image_adapter import ImageAdapter
from app.multimodal.video_adapter import VideoAdapter

__all__ = [
    "AudioAdapter",
    "DocumentAdapter",
    "ImageAdapter",
    "VideoAdapter",
]
