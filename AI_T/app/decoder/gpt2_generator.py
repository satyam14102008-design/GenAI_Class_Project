"""Standalone Fine-Tuned GPT-2 Causal LM generator for POST /generate."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.core.device import resolve_device
from app.core.exceptions import ModelLoadError

logger = logging.getLogger(__name__)


class Gpt2TextGenerator:
    """Lazy thread-safe GPT-2 Decoder fine-tuned on AI Tutor educational data."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        fallback_model: str = "gpt2",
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
                logger.info("Loading GPT-2 Decoder from '%s' on %s.", source, self.device.type)
                tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=self.local_files_only)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(source, local_files_only=self.local_files_only)
                if hasattr(model, "set_use_kernels"):
                    model.set_use_kernels(False)
                model.config.pad_token_id = tokenizer.pad_token_id
                model.to(self.device)
                model.eval()
                self._tokenizer = tokenizer
                self._model = model
                self._active_source = source
                return tokenizer, model
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load GPT-2 Decoder from '{source}': {exc}",
                    details={"source": source},
                ) from exc

    def generate(
        self,
        text: str,
        *,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> dict[str, str]:
        """Generate educational text continuation from the input prompt."""
        tokenizer, model = self.ensure_loaded()
        prompt = text.strip()
        if not prompt:
            raise ValueError("Input prompt text cannot be empty.")

        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max(1, min(int(max_new_tokens), 256)),
                do_sample=temperature > 0.0,
                temperature=max(float(temperature), 1e-5),
                top_p=float(top_p),
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        return {
            "input_prompt": prompt,
            "generated_text": generated,
            "model": "Fine-Tuned GPT-2 Decoder",
        }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
