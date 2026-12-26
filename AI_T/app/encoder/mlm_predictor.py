"""Standalone Fine-Tuned BERT Masked Language Model predictor for POST /predict."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from app.core.device import resolve_device
from app.core.exceptions import ModelLoadError

logger = logging.getLogger(__name__)

_CLEAN_WORD_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9'-]*$")


class BertMaskPredictor:
    """Lazy thread-safe BERT MLM predictor fine-tuned on AI Tutor educational data."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        fallback_model: str = "bert-base-uncased",
        device_pref: str = "auto",
        local_files_only: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.fallback_model = fallback_model
        self.device = resolve_device(device_pref)
        self.local_files_only = local_files_only
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._active_source: str = ""

    def _resolve_source(self) -> str:
        if (self.model_path / "config.json").exists():
            return str(self.model_path)
        return self.fallback_model

    def ensure_loaded(self) -> tuple[Any, Any]:
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._tokenizer, self._model
            source = self._resolve_source()
            try:
                logger.info("Loading BERT MLM Encoder from '%s' on %s.", source, self.device.type)
                tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=self.local_files_only)
                model = AutoModelForMaskedLM.from_pretrained(source, local_files_only=self.local_files_only)
                if hasattr(model, "set_use_kernels"):
                    model.set_use_kernels(False)
                model.to(self.device)
                model.eval()
                self._tokenizer = tokenizer
                self._model = model
                self._active_source = source
                return tokenizer, model
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load BERT MLM Encoder from '{source}': {exc}",
                    details={"source": source},
                ) from exc

    def predict(self, text: str, *, top_k: int = 5) -> dict[str, Any]:
        """Return top-k clean word predictions for [MASK] token(s) in text."""
        tokenizer, model = self.ensure_loaded()
        mask_token = tokenizer.mask_token or "[MASK]"
        normalized = text.strip()
        if not normalized:
            raise ValueError("Input text cannot be empty.")

        # Support case-insensitive [mask] convenience while keeping original input echoed
        working = re.sub(r"\[mask\]", mask_token, normalized, flags=re.IGNORECASE)
        if mask_token not in working:
            working = f"{working} {mask_token}"

        enc = tokenizer(working, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        mask_positions = (enc["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=False)

        with torch.inference_mode():
            logits = model(**enc).logits

        predictions: list[str] = []
        seen: set[str] = set()
        if len(mask_positions) > 0:
            # Score the first [MASK] token cleanly (matches standard fill-mask behavior)
            row, col = mask_positions[0].tolist()
            probs = torch.softmax(logits[row, col], dim=-1)
            candidates = torch.topk(probs, k=min(40, probs.size(-1))).indices.tolist()
            for tok_id in candidates:
                word = tokenizer.decode([tok_id]).strip()
                if word.startswith("##") or not _CLEAN_WORD_RE.match(word):
                    continue
                low = word.lower()
                if low in seen:
                    continue
                seen.add(low)
                predictions.append(word)
                if len(predictions) >= top_k:
                    break

        return {
            "input": normalized,
            "predictions": predictions,
        }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
