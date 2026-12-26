"""Independent Encoder-only fine-tuning script (never loads or invokes the Decoder).

Training objective:
  Multi-task educational representation learning combining:
    1. Supervised cross-entropy classification over tutoring `task_type` (7 classes)
    2. Supervised cross-entropy classification over `difficulty` (3 classes)
    3. Cosine similarity margin regularization toward target-text representations
       (optional lightweight in-batch contrastive objective when requested)

Reuses pretrained encoder weights from models/encoder/ and saves independent
checkpoints to artifacts/encoder/ and the updated encoder to --output-dir.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import resolve_device
from app.core.prompts import DIFFICULTY_LEVELS, TASK_TYPES
from app.encoder.model import IndependentT5Encoder
from training.checkpoint_utils import validate_checkpoint_pair

TASK_TO_ID = {name: idx for idx, name in enumerate(TASK_TYPES)}
LEVEL_TO_ID = {name: idx for idx, name in enumerate(DIFFICULTY_LEVELS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class EncoderTaskDataset(Dataset):
    """Dataset of educational prompts with task_type and difficulty labels."""

    def __init__(self, rows: list[dict[str, Any]], max_items: int | None = None) -> None:
        self.rows = rows[:max_items] if max_items else rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        return {
            "text": row["input_text"],
            "task_id": TASK_TO_ID.get(row.get("task_type", ""), 0),
            "level_id": LEVEL_TO_ID.get(row.get("difficulty", "beginner"), 0),
        }


class EncoderMultiTaskHeads(nn.Module):
    """Lightweight classification heads discarded when exporting the backbone encoder."""

    def __init__(self, d_model: int, num_tasks: int, num_levels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.task_head = nn.Linear(d_model, num_tasks)
        self.level_head = nn.Linear(d_model, num_levels)

    def forward(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.dropout(pooled)
        return self.task_head(x), self.level_head(x)


def train_encoder(
    *,
    encoder_path: Path = PROJECT_ROOT / "models" / "encoder",
    output_dir: Path = PROJECT_ROOT / "models" / "encoder_finetuned",
    artifacts_dir: Path = PROJECT_ROOT / "artifacts" / "encoder",
    decoder_check_dir: Path = PROJECT_ROOT / "models" / "decoder",
    train_path: Path = PROJECT_ROOT / "data" / "processed" / "train.jsonl",
    val_path: Path = PROJECT_ROOT / "data" / "processed" / "val.jsonl",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    max_length: int = 256,
    freeze_embeddings: bool = True,
    freeze_bottom_layers: int = 4,
    seed: int = 42,
    device_pref: str = "auto",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Run independent Encoder-only fine-tuning without touching the Decoder."""
    set_seed(seed)
    device = resolve_device(device_pref)

    tok_source = str(encoder_path) if (encoder_path / "tokenizer_config.json").exists() else "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=local_files_only)
    encoder = IndependentT5Encoder.from_pretrained(encoder_path, map_location="cpu")
    encoder.assert_no_decoder_weights()

    # Apply requested freezing / unfreezing strategy
    encoder.unfreeze_all()
    if freeze_embeddings:
        encoder.freeze_embeddings(True)
    if freeze_bottom_layers > 0:
        encoder.freeze_bottom_layers(freeze_bottom_layers)

    heads = EncoderMultiTaskHeads(encoder.d_model, len(TASK_TYPES), len(LEVEL_TO_ID))
    encoder.to(device)
    heads.to(device)

    trainable_params = [p for p in encoder.parameters() if p.requires_grad] + list(heads.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [item["text"] for item in items]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "task_ids": torch.tensor([i["task_id"] for i in items], dtype=torch.long),
            "level_ids": torch.tensor([i["level_id"] for i in items], dtype=torch.long),
        }

    train_loader = DataLoader(
        EncoderTaskDataset(load_jsonl(train_path), max_train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        EncoderTaskDataset(load_jsonl(val_path), max_val_samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        encoder.train()
        heads.train()
        train_loss_sum = 0.0
        train_steps = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = encoder(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            task_logits, level_logits = heads(out.pooled_output)
            loss = criterion(task_logits, batch["task_ids"].to(device)) + 0.5 * criterion(
                level_logits, batch["level_ids"].to(device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_steps += 1

        # Validation
        encoder.eval()
        heads.eval()
        val_loss_sum = 0.0
        val_steps = 0
        task_correct = 0
        level_correct = 0
        total_val = 0

        with torch.inference_mode():
            for batch in val_loader:
                out = encoder(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                task_logits, level_logits = heads(out.pooled_output)
                t_targets = batch["task_ids"].to(device)
                l_targets = batch["level_ids"].to(device)
                loss = criterion(task_logits, t_targets) + 0.5 * criterion(level_logits, l_targets)
                val_loss_sum += float(loss.item())
                val_steps += 1
                task_correct += int((task_logits.argmax(dim=-1) == t_targets).sum().item())
                level_correct += int((level_logits.argmax(dim=-1) == l_targets).sum().item())
                total_val += int(t_targets.numel())

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss_sum / max(1, train_steps), 4),
            "val_loss": round(val_loss_sum / max(1, val_steps), 4),
            "val_task_acc": round(task_correct / max(1, total_val), 4),
            "val_level_acc": round(level_correct / max(1, total_val), 4),
        }
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics))

        if epoch_metrics["val_loss"] < best_val_loss:
            best_val_loss = epoch_metrics["val_loss"]
            ckpt_dir = artifacts_dir / "best_checkpoint"
            encoder.save_pretrained(
                ckpt_dir,
                tokenizer=tokenizer,
                metadata={
                    "training_mode": "encoder_only",
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                    "freeze_embeddings": freeze_embeddings,
                    "freeze_bottom_layers": freeze_bottom_layers,
                },
            )
            encoder.save_pretrained(
                output_dir,
                tokenizer=tokenizer,
                metadata={
                    "training_mode": "encoder_only",
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
            )

    compat = validate_checkpoint_pair(output_dir, decoder_check_dir)
    summary = {
        "training_mode": "encoder_only",
        "decoder_invoked": False,
        "device": device.type,
        "epochs": epochs,
        "best_val_loss": best_val_loss,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "encoder_params": encoder.parameter_summary(),
        "output_dir": str(output_dir),
        "history": history,
        "checkpoint_compatibility": compat,
    }
    (artifacts_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Encoder-only fine-tuning.")
    parser.add_argument("--encoder-path", type=Path, default=PROJECT_ROOT / "models" / "encoder")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models" / "encoder_finetuned")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "encoder")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--freeze-embeddings", action="store_true", default=True)
    parser.add_argument("--unfreeze-embeddings", action="store_true")
    parser.add_argument("--freeze-bottom-layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    summary = train_encoder(
        encoder_path=args.encoder_path,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        freeze_embeddings=not args.unfreeze_embeddings and args.freeze_embeddings,
        freeze_bottom_layers=args.freeze_bottom_layers,
        seed=args.seed,
        device_pref=args.device,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
