"""Request and response schemas for all seven AI Tutor endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.common import DifficultyLevel


# 1. Text Tutoring
class TextTutorRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1500, description="Student question or concept to explain.")
    level: DifficultyLevel = Field(default=DifficultyLevel.BEGINNER)
    subject: str | None = Field(default=None, max_length=100, description="Optional academic subject.")


class TextTutorResponse(BaseModel):
    question: str
    level: DifficultyLevel
    subject: str | None = None
    answer: str
    model_used: str


# 2. Image Analysis
class ImageAnalysisResponse(BaseModel):
    filename: str
    level: DifficultyLevel
    question: str | None = None
    visual_caption: str
    explanation: str
    limitations: str = (
        "BLIP provides visual scene/object captioning rather than dense OCR text extraction."
    )


# 3. Audio Answer Evaluation
class AudioEvaluationResponse(BaseModel):
    filename: str
    question: str
    level: DifficultyLevel
    transcript: str
    assessment: str
    feedback: str
    key_concept: str
    raw_evaluation: str


# 4. Video Analysis
class FrameObservation(BaseModel):
    timestamp_sec: float
    caption: str


class VideoAnalysisResponse(BaseModel):
    filename: str
    level: DifficultyLevel
    duration_sec: float
    frames_analyzed: int
    frame_observations: list[FrameObservation]
    summary: str
    key_concepts: str
    explanation: str
    limitations: str = (
        "Video analysis inspects sampled visual frames only; audio tracks are not transcribed here."
    )


# 5. Document Analysis
class DocumentAnalysisResponse(BaseModel):
    filename: str
    level: DifficultyLevel
    page_count: int
    pages_processed: int
    extracted_chars: int
    summary: str
    key_takeaways: str
    explanation: str
    limitations: str = (
        "PyMuPDF extracts embedded digital text only; scanned image-only PDFs without OCR are unsupported."
    )


# 6. Mock Test Generation
class MockTestRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200, description="Topic for the mock test.")
    level: DifficultyLevel = Field(default=DifficultyLevel.BEGINNER)
    num_questions: int = Field(default=3, ge=1, le=5, description="Number of MCQs to generate (1-5).")


class MCQItem(BaseModel):
    question: str
    options: dict[str, str]
    correct_answer: str
    explanation: str


class MockTestResponse(BaseModel):
    topic: str
    level: DifficultyLevel
    requested_questions: int
    questions: list[MCQItem]
    raw_outputs: list[str]


# 7. Knowledge Gap Identification
class KnowledgeGapRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=200, description="Concept or question topic.")
    student_response: str = Field(..., min_length=3, max_length=2000, description="Student's written answer.")
    level: DifficultyLevel = Field(default=DifficultyLevel.BEGINNER)
    reference_answer: str | None = Field(default=None, max_length=1500, description="Optional reference answer.")


class KnowledgeGapResponse(BaseModel):
    topic: str
    level: DifficultyLevel
    missing_concepts: str
    misconceptions: str
    next_steps: str
    raw_analysis: str
