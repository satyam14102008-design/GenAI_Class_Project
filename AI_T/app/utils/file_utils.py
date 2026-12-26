"""File upload validation and automatic temporary-file cleanup utilities."""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import UploadFile

from app.core.exceptions import FileTooLargeError, UnsupportedFileError

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
PDF_EXTENSIONS = {".pdf"}


def validate_extension(filename: str | None, allowed_extensions: Iterable[str]) -> str:
    """Validate that filename has an allowed lowercase extension and return it."""
    if not filename:
        raise UnsupportedFileError("Uploaded file must include a filename.")
    suffix = Path(filename).suffix.lower()
    allowed = {ext.lower() for ext in allowed_extensions}
    if suffix not in allowed:
        raise UnsupportedFileError(
            f"Unsupported file type '{suffix or 'unknown'}'. Allowed: {sorted(allowed)}",
            details={"extension": suffix, "allowed": sorted(allowed)},
        )
    return suffix


@asynccontextmanager
async def temporary_upload_file(
    upload: UploadFile,
    *,
    allowed_extensions: Iterable[str],
    max_bytes: int,
) -> AsyncIterator[Path]:
    """Stream an UploadFile to a secure temporary file with size checking and cleanup."""
    suffix = validate_extension(upload.filename, allowed_extensions)
    temp_path: Path | None = None
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MiB chunks

    try:
        fd, raw_path = tempfile.mkstemp(prefix="ai_tutor_", suffix=suffix)
        temp_path = Path(raw_path)
        with os.fdopen(fd, "wb") as handle:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise FileTooLargeError(
                        f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
                        details={"max_bytes": max_bytes, "received_bytes": total_bytes},
                    )
                handle.write(chunk)

        if total_bytes == 0:
            raise UnsupportedFileError("Uploaded file is empty (0 bytes).")

        yield temp_path
    finally:
        await upload.close()
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
