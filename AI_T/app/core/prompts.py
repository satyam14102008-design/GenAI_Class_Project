"""Canonical task-specific prompts shared across dataset generation, training, and inference."""

from __future__ import annotations

TASK_TYPES = (
    "text_tutoring",
    "image_analysis",
    "audio_evaluation",
    "video_analysis",
    "document_analysis",
    "mock_test_generation",
    "knowledge_gap_identification",
)

DIFFICULTY_LEVELS = ("beginner", "intermediate", "advanced")


def _clean(text: str | None) -> str:
    return " ".join((text or "").strip().split())


def build_text_tutor_prompt(
    question: str,
    level: str = "beginner",
    subject: str | None = None,
) -> str:
    """Build prompt for Text Tutoring."""
    subject_line = f"Subject: {_clean(subject)}\n" if _clean(subject) else ""
    return (
        f"[Task: Text Tutoring | Level: {level}]\n"
        f"{subject_line}"
        f"Explain the concept and answer the student's question clearly for a {level} learner.\n"
        f"Question: {_clean(question)}"
    )


def build_image_analysis_prompt(
    visual_description: str,
    level: str = "beginner",
    question: str | None = None,
) -> str:
    """Build prompt for BLIP-caption-grounded Image Analysis."""
    q_text = _clean(question) or "Explain what this educational image shows and its key concept."
    return (
        f"[Task: Image Analysis | Level: {level}]\n"
        f"Visual Description: {_clean(visual_description)}\n"
        f"Student Question: {q_text}\n"
        "Provide a clear educational explanation based on the visual description."
    )


def build_audio_evaluation_prompt(
    question: str,
    transcript: str,
    level: str = "beginner",
    expected_answer: str | None = None,
) -> str:
    """Build prompt for Audio Answer Evaluation from Whisper transcript."""
    ref = f"Expected Key Points: {_clean(expected_answer)}\n" if _clean(expected_answer) else ""
    return (
        f"[Task: Audio Answer Evaluation | Level: {level}]\n"
        f"Question: {_clean(question)}\n"
        f"{ref}"
        f"Student Spoken Answer: {_clean(transcript)}\n"
        "Evaluate the answer using this format:\n"
        "Assessment: <Correct | Partially Correct | Needs Improvement>\n"
        "Feedback: <constructive explanation>\n"
        "Key Concept: <core takeaway>"
    )


def build_video_analysis_prompt(
    frame_descriptions: list[str],
    level: str = "beginner",
    question: str | None = None,
) -> str:
    """Build prompt for OpenCV+BLIP Video Analysis."""
    timeline = " | ".join(
        f"Frame {idx + 1}: {_clean(desc)}" for idx, desc in enumerate(frame_descriptions) if _clean(desc)
    )
    q_text = _clean(question) or "Summarize the educational content shown across these video frames."
    return (
        f"[Task: Video Analysis | Level: {level}]\n"
        f"Frame Observations: {timeline}\n"
        f"Focus: {q_text}\n"
        "Respond using this format:\n"
        "Summary: <concise overview>\n"
        "Key Concepts: <main educational topics>\n"
        "Explanation: <level-appropriate teaching note>"
    )


def build_document_analysis_prompt(
    document_text: str,
    level: str = "beginner",
    question: str | None = None,
) -> str:
    """Build prompt for PyMuPDF Document Analysis."""
    q_text = _clean(question) or "Summarize the excerpt and explain the main concepts."
    return (
        f"[Task: Document Analysis | Level: {level}]\n"
        f"Document Excerpt: {_clean(document_text)}\n"
        f"Question: {q_text}\n"
        "Respond using this format:\n"
        "Summary: <clear summary>\n"
        "Key Takeaways: <core points>\n"
        "Explanation: <conceptual explanation>"
    )


def build_mock_test_prompt(
    topic: str,
    level: str = "beginner",
    num_questions: int = 1,
    focus_hint: str | None = None,
) -> str:
    """Build prompt for Mock Test MCQ Generation."""
    hint = f"Focus Subtopic: {_clean(focus_hint)}\n" if _clean(focus_hint) else ""
    return (
        f"[Task: Mock Test Generation | Level: {level}]\n"
        f"Topic: {_clean(topic)}\n"
        f"{hint}"
        f"Number of Questions: {num_questions}\n"
        "Generate multiple-choice questions using this exact format:\n"
        "Q1: <question>\n"
        "A) <option>\n"
        "B) <option>\n"
        "C) <option>\n"
        "D) <option>\n"
        "Answer: <A|B|C|D>\n"
        "Explanation: <why the answer is correct>"
    )


def build_knowledge_gap_prompt(
    topic: str,
    student_response: str,
    level: str = "beginner",
    reference_answer: str | None = None,
) -> str:
    """Build prompt for Knowledge Gap Identification."""
    ref = f"Reference Concept: {_clean(reference_answer)}\n" if _clean(reference_answer) else ""
    return (
        f"[Task: Knowledge Gap Identification | Level: {level}]\n"
        f"Topic: {_clean(topic)}\n"
        f"{ref}"
        f"Student Response: {_clean(student_response)}\n"
        "Identify learning gaps using this exact format:\n"
        "Missing Concepts: <missing ideas or None>\n"
        "Misconceptions: <incorrect beliefs or None>\n"
        "Next Steps: <targeted study recommendation>"
    )
