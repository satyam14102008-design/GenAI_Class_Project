"""Fine-tune local pretrained bert-base-uncased on AI Tutor educational corpus for [MASK] prediction."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextLineMLMDataset(Dataset):
    def __init__(self, lines: list[str], tokenizer: Any, max_length: int = 128) -> None:
        self.encodings = tokenizer(
            lines,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return self.encodings["input_ids"].size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }


def mask_tokens(
    input_ids: torch.Tensor,
    tokenizer: Any,
    mlm_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard BERT 80/10/10 dynamic masking."""
    labels = input_ids.clone()
    prob_matrix = torch.full(labels.shape, mlm_prob)
    special_mask = torch.tensor(
        [
            tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
            for val in labels.tolist()
        ],
        dtype=torch.bool,
    )
    prob_matrix.masked_fill_(special_mask, value=0.0)
    masked_indices = torch.bernoulli(prob_matrix).bool()
    labels[~masked_indices] = -100

    # 80% replace with [MASK]
    indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
    input_ids = input_ids.clone()
    input_ids[indices_replaced] = tokenizer.mask_token_id

    # 10% replace with random token
    indices_random = (
        torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
        & masked_indices
        & ~indices_replaced
    )
    random_words = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)
    input_ids[indices_random] = random_words[indices_random]
    return input_ids, labels


def train_bert_encoder(
    *,
    base_model: str = "bert-base-uncased",
    train_file: Path = PROJECT_ROOT / "data" / "processed" / "encoder_mlm_train.txt",
    val_file: Path = PROJECT_ROOT / "data" / "processed" / "encoder_mlm_val.txt",
    output_dir: Path = PROJECT_ROOT / "models" / "bert_encoder_tutor",
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = 128,
    seed: int = 42,
    device_pref: str = "auto",
    local_files_only: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    device = resolve_device(device_pref)

    train_lines = [l.strip() for l in train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_lines = [l.strip() for l in val_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=local_files_only)
    model = AutoModelForMaskedLM.from_pretrained(base_model, local_files_only=local_files_only)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    model.to(device)

    train_loader = DataLoader(
        TextLineMLMDataset(train_lines, tokenizer, max_length=max_length),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TextLineMLMDataset(val_lines, tokenizer, max_length=max_length),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_steps = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            masked_ids, labels = mask_tokens(batch["input_ids"], tokenizer)
            out = model(
                input_ids=masked_ids.to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=labels.to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(out.loss.item())
            tr_steps += 1

        model.eval()
        va_loss = 0.0
        va_steps = 0
        with torch.inference_mode():
            for batch in val_loader:
                masked_ids, labels = mask_tokens(batch["input_ids"], tokenizer)
                out = model(
                    input_ids=masked_ids.to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=labels.to(device),
                )
                if torch.isfinite(out.loss):
                    va_loss += float(out.loss.item())
                    va_steps += 1

        avg_val = va_loss / max(1, va_steps)
        metrics = {
            "epoch": epoch,
            "train_loss": round(tr_loss / max(1, tr_steps), 4),
            "val_loss": round(avg_val, 4),
            "val_perplexity": round(math.exp(min(avg_val, 20.0)), 2),
        }
        history.append(metrics)
        print(json.dumps(metrics), flush=True)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            model.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))

    # Run quick sample [MASK] verification
    best_model = AutoModelForMaskedLM.from_pretrained(str(output_dir), local_files_only=True)
    if hasattr(best_model, "set_use_kernels"):
        best_model.set_use_kernels(False)
    best_model = best_model.to(device).eval()
    samples: dict[str, list[str]] = {}
    for sent in (
        "Photosynthesis converts [MASK] into glucose.",
        "Gravity pulls objects with [MASK] toward each other.",
        "Birds can [MASK] in the sky.",
    ):
        enc = tokenizer(sent, return_tensors="pt").to(device)
        mask_pos = (enc["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=False)
        with torch.inference_mode():
            logits = best_model(**enc).logits
        preds: list[str] = []
        if len(mask_pos) > 0:
            row, col = mask_pos[0].tolist()
            top_ids = torch.topk(logits[row, col], k=5).indices.tolist()
            preds = [tokenizer.decode([i]).strip() for i in top_ids]
        samples[sent] = preds

    summary = {
        "model_name": "Fine-Tuned BERT Encoder (AI Tutor)",
        "base_model": base_model,
        "device": device.type,
        "epochs": epochs,
        "train_sentences": len(train_lines),
        "val_sentences": len(val_lines),
        "best_val_loss": round(best_val_loss, 4),
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "output_dir": str(output_dir),
        "history": history,
        "sample_predictions": samples,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(train_bert_encoder(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device_pref=args.device), indent=2))
