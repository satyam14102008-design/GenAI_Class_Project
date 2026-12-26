"""All seven AI Tutor FastAPI feature endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.dependencies import get_app_settings, get_model_manager
from app.config import Settings
from app.core.model_manager import ModelManager
from app.schemas.common import DifficultyLevel
from app.schemas.tutor import (
    AudioEvaluationResponse,
    DocumentAnalysisResponse,
    ImageAnalysisResponse,
    KnowledgeGapRequest,
    KnowledgeGapResponse,
    MockTestRequest,
    MockTestResponse,
    TextTutorRequest,
    TextTutorResponse,
    VideoAnalysisResponse,
)
from app.services.audio_evaluator import AudioEvaluatorService
from app.services.document_analyzer import DocumentAnalyzerService
from app.services.image_analyzer import ImageAnalyzerService
from app.services.knowledge_gap import KnowledgeGapService
from app.services.mock_test import MockTestService
from app.services.text_tutor import TextTutorService
from app.services.video_analyzer import VideoAnalyzerService
from app.utils.file_utils import (
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PDF_EXTENSIONS,
    VIDEO_EXTENSIONS,
    temporary_upload_file,
)

router = APIRouter(prefix="/api/v1/tutor", tags=["AI Tutor"])


@router.post("/text", response_model=TextTutorResponse, summary="1. Text Tutoring")
async def text_tutoring(
    payload: TextTutorRequest,
    models: ModelManager = Depends(get_model_manager),
) -> TextTutorResponse:
    """Explain concepts and answer student questions at the requested learning level."""
    service = TextTutorService(models)
    return await run_in_threadpool(service.answer, payload)


@router.post("/image", response_model=ImageAnalysisResponse, summary="2. Image Analysis (BLIP + FLAN-T5)")
async def analyze_image(
    file: UploadFile = File(..., description="Educational diagram or image file."),
    level: DifficultyLevel = Form(default=DifficultyLevel.BEGINNER),
    question: str | None = Form(default=None, max_length=500),
    settings: Settings = Depends(get_app_settings),
    models: ModelManager = Depends(get_model_manager),
) -> ImageAnalysisResponse:
    """Analyze an uploaded image using BLIP captioning and FLAN-T5 explanation."""
    service = ImageAnalyzerService(models)
    async with temporary_upload_file(
        file,
        allowed_extensions=IMAGE_EXTENSIONS,
        max_bytes=settings.max_image_bytes,
    ) as temp_path:
        return await run_in_threadpool(
            service.analyze,
            temp_path,
            filename=file.filename or "image",
            level=level,
            question=question,
        )


@router.post("/audio", response_model=AudioEvaluationResponse, summary="3. Audio Answer Evaluation (Whisper + FLAN-T5)")
async def evaluate_audio_answer(
    file: UploadFile = File(..., description="Recorded student spoken answer."),
    question: str = Form(..., min_length=3, max_length=500, description="Question the student answered."),
    level: DifficultyLevel = Form(default=DifficultyLevel.BEGINNER),
    expected_answer: str | None = Form(default=None, max_length=1000),
    settings: Settings = Depends(get_app_settings),
    models: ModelManager = Depends(get_model_manager),
) -> AudioEvaluationResponse:
    """Transcribe spoken student answers with Whisper and provide tutoring feedback via FLAN-T5."""
    service = AudioEvaluatorService(models)
    async with temporary_upload_file(
        file,
        allowed_extensions=AUDIO_EXTENSIONS,
        max_bytes=settings.max_audio_bytes,
    ) as temp_path:
        return await run_in_threadpool(
            service.evaluate,
            temp_path,
            filename=file.filename or "audio",
            question=question,
            level=level,
            expected_answer=expected_answer,
        )


@router.post("/video", response_model=VideoAnalysisResponse, summary="4. Video Analysis (OpenCV + BLIP + FLAN-T5)")
async def analyze_video(
    file: UploadFile = File(..., description="Educational video clip."),
    level: DifficultyLevel = Form(default=DifficultyLevel.BEGINNER),
    question: str | None = Form(default=None, max_length=500),
    settings: Settings = Depends(get_app_settings),
    models: ModelManager = Depends(get_model_manager),
) -> VideoAnalysisResponse:
    """Sample frames via OpenCV, caption them with BLIP, and summarize educational content with FLAN-T5."""
    service = VideoAnalyzerService(models, settings)
    async with temporary_upload_file(
        file,
        allowed_extensions=VIDEO_EXTENSIONS,
        max_bytes=settings.max_video_bytes,
    ) as temp_path:
        return await run_in_threadpool(
            service.analyze,
            temp_path,
            filename=file.filename or "video",
            level=level,
            question=question,
        )


@router.post("/document", response_model=DocumentAnalysisResponse, summary="5. PDF Document Analysis (PyMuPDF + FLAN-T5)")
async def analyze_document(
    file: UploadFile = File(..., description="Digital PDF study document."),
    level: DifficultyLevel = Form(default=DifficultyLevel.BEGINNER),
    question: str | None = Form(default=None, max_length=500),
    settings: Settings = Depends(get_app_settings),
    models: ModelManager = Depends(get_model_manager),
) -> DocumentAnalysisResponse:
    """Extract embedded PDF text with PyMuPDF and generate level-tailored explanations."""
    service = DocumentAnalyzerService(models, settings)
    async with temporary_upload_file(
        file,
        allowed_extensions=PDF_EXTENSIONS,
        max_bytes=settings.max_pdf_bytes,
    ) as temp_path:
        return await run_in_threadpool(
            service.analyze,
            temp_path,
            filename=file.filename or "document.pdf",
            level=level,
            question=question,
        )


@router.post("/mock-test", response_model=MockTestResponse, summary="6. Mock Test Generation")
async def generate_mock_test(
    payload: MockTestRequest,
    models: ModelManager = Depends(get_model_manager),
) -> MockTestResponse:
    """Generate structured multiple-choice questions with answers and explanations."""
    service = MockTestService(models)
    return await run_in_threadpool(service.generate, payload)


@router.post("/knowledge-gaps", response_model=KnowledgeGapResponse, summary="7. Knowledge Gap Identification")
async def identify_knowledge_gaps(
    payload: KnowledgeGapRequest,
    models: ModelManager = Depends(get_model_manager),
) -> KnowledgeGapResponse:
    """Identify missing concepts, misconceptions, and next study steps from student responses."""
    service = KnowledgeGapService(models)
    return await run_in_threadpool(service.analyze, payload)
