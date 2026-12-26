"""Independent tokenizer wrapper for the Encoder component."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class EncoderTokenizer:
    """Loads and caches the T5 tokenizer independently of any decoder model."""

    def __init__(
        self,
        source: str | Path,
        *,
        max_length: int = 512,
        local_files_only: bool = False,
    ) -> None:
        self.source = str(source)
        self.max_length = max_length
        self.local_files_only = local_files_only
        self._tokenizer: Any = None

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            logger.info("Loading independent encoder tokenizer from '%s'.", self.source)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.source,
                local_files_only=self.local_files_only,
            )
        return self._tokenizer

    @property
    def vocab_size(self) -> int:
        return int(len(self.tokenizer))

    @property
    def pad_token_id(self) -> int:
        return int(self.tokenizer.pad_token_id or 0)

    @property
    def eos_token_id(self) -> int:
        return int(self.tokenizer.eos_token_id or 1)

    def encode_batch(
        self,
        texts: list[str],
        *,
        max_length: int | None = None,
        padding: bool | str = True,
        truncation: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Tokenize a batch of strings into input_ids and attention_mask tensors."""
        if not texts:
            raise ValueError("Cannot tokenize an empty batch of texts.")
        resolved_max = max_length or self.max_length
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=padding if len(texts) > 1 else False,
            truncation=truncation,
            max_length=resolved_max,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    def info(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "loaded": self._tokenizer is not None,
            "max_length": self.max_length,
            "vocab_size": self.vocab_size if self._tokenizer is not None else None,
            "pad_token_id": self.pad_token_id if self._tokenizer is not None else None,
            "eos_token_id": self.eos_token_id if self._tokenizer is not None else None,
        }
