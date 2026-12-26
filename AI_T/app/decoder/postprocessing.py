"""Output detokenization and structured postprocessing for the independent Decoder."""

from __future__ import annotations

from typing import Any

import torch

from app.schemas.tutor import MCQItem
from app.services.parsing import extract_labeled_sections, parse_mcq_output


class DecoderPostprocessor:
    """Decodes generated token IDs into clean strings and structured tutor payloads."""

    def decode_ids(
        self,
        tokenizer: Any,
        token_ids: torch.Tensor | list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a single token sequence into cleaned text."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().tolist()
        else:
            ids = list(token_ids)
        text = tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        return self.clean_text(text)

    def decode_batch(
        self,
        tokenizer: Any,
        token_ids: torch.Tensor,
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        """Decode a batch of token sequences into cleaned strings."""
        raw_list = tokenizer.batch_decode(
            token_ids.detach().cpu(),
            skip_special_tokens=skip_special_tokens,
        )
        return [self.clean_text(item) for item in raw_list]

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize spacing around generated output without altering structure."""
        if not text:
            return ""
        return text.replace("\x00", "").strip()

    @staticmethod
    def parse_sections(text: str, labels: tuple[str, ...]) -> dict[str, str]:
        """Parse labeled sections such as Summary / Key Takeaways / Explanation."""
        return extract_labeled_sections(text, labels)

    @staticmethod
    def parse_mcqs(text: str) -> list[MCQItem]:
        """Parse generated MCQ text into validated MCQItem objects."""
        return parse_mcq_output(text)
