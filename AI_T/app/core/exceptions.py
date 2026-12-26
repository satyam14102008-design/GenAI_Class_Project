"""Domain exceptions and FastAPI error handlers."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class TutorError(Exception):
    """Base application error with HTTP status code and machine-readable code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "tutor_error",
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class UnsupportedFileError(TutorError):
    """Raised when an uploaded file has an unsupported extension or format."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=400,
            error_code="unsupported_file",
            details=details,
        )


class FileTooLargeError(TutorError):
    """Raised when an uploaded file exceeds configured maximum byte limits."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=413,
            error_code="file_too_large",
            details=details,
        )


class EmptyContentError(TutorError):
    """Raised when extracted media/document text is empty (e.g., scanned PDF)."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_code="empty_content",
            details=details,
        )


class MediaProcessingError(TutorError):
    """Raised when image, audio, video, or PDF decoding fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_code="media_processing_error",
            details=details,
        )


class ModelLoadError(TutorError):
    """Raised when a local ML model fails to load or run."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="model_load_error",
            details=details,
        )


class RepresentationNotFoundError(TutorError):
    """Raised when a requested encoded representation ID does not exist or expired."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=404,
            error_code="representation_not_found",
            details=details,
        )


class RepresentationIntegrityError(TutorError):
    """Raised when a serialized encoded representation fails validation or checksum."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_code="representation_integrity_error",
            details=details,
        )


class CompatibilityError(TutorError):
    """Raised when encoder and decoder configurations or dimensions are incompatible."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            status_code=409,
            error_code="compatibility_error",
            details=details,
        )


class RemoteServiceError(TutorError):
    """Raised when calling an independent Encoder or Decoder HTTP service fails."""

    def __init__(self, message: str, details: dict | None = None, status_code: int = 502) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code="remote_service_error",
            details=details,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception handlers to the FastAPI app."""

    @app.exception_handler(TutorError)
    async def handle_tutor_error(_: Request, exc: TutorError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "message": "Invalid request parameters.",
                "details": {"errors": jsonable_encoder(exc.errors())},
            },
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "http_error",
                "message": str(exc.detail),
                "details": {},
            },
        )
