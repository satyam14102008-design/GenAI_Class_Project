"""Joint fine-tuning of IndependentT5Encoder and IndependentT5Decoder.

Supports independent freeze/unfreeze controls, separate encoder/decoder learning rates,
separate checkpoint persistence, validation loss/perplexity, and compatibility verification.
"""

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
from transformers import AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import resolve_device
from app.decoder.model import IndependentT5Decoder
from app.encoder.model import IndependentT5Encoder
from training.checkpoint_utils import validate_checkpoint_pair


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


class Seq2SeqTextDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], max_items: int | None = None) -> None:
        self.rows = rows[:max_items] if max_items else rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, str]:
        row = self.rows[idx]
        return {
            "input_text": row["input_text"],
            "target_text": row["target_text"],
        }


def train_joint(
    *,
    encoder_path: Path = PROJECT_ROOT / "models" / "encoder",
    decoder_path: Path = PROJECT_ROOT / "models" / "decoder",
    encoder_output_dir: Path = PROJECT_ROOT / "models" / "encoder_joint",
    decoder_output_dir: Path = PROJECT_ROOT / "models" / "decoder_joint",
    artifacts_dir: Path = PROJECT_ROOT / "artifacts",
    train_path: Path = PROJECT_ROOT / "data" / "processed" / "train.jsonl",
    val_path: Path = PROJECT_ROOT / "data" / "processed" / "val.jsonl",
    epochs: int = 3,
    batch_size: int = 4,
    encoder_lr: float = 2e-5,
    decoder_lr: float = 5e-5,
    weight_decay: float = 0.01,
    max_input_length: int = 256,
    max_target_length: int = 192,
    freeze_encoder: bool = False,
    freeze_decoder: bool = False,
    freeze_embeddings: bool = True,
    seed: int = 42,
    device_pref: str = "auto",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Fine-tune independent Encoder and Decoder jointly and save separate checkpoints."""
    set_seed(seed)
    device = resolve_device(device_pref)

    tok_source = str(encoder_path) if (encoder_path / "tokenizer_config.json").exists() else "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=local_files_only)

    encoder = IndependentT5Encoder.from_pretrained(encoder_path, map_location="cpu")
    decoder = IndependentT5Decoder.from_pretrained(decoder_path, map_location="cpu")
    encoder.assert_no_decoder_weights()
    decoder.assert_no_encoder_weights()

    if freeze_encoder:
        encoder.freeze_all()
    else:
        encoder.unfreeze_all()
        if freeze_embeddings:
            encoder.freeze_embeddings(True)

    if freeze_decoder:
        decoder.freeze_all()
    else:
        decoder.unfreeze_all()
        if freeze_embeddings:
            decoder.freeze_embeddings(True)

    encoder.to(device)
    decoder.to(device)

    param_groups: list[dict[str, Any]] = []
    enc_trainable = [p for p in encoder.parameters() if p.requires_grad]
    dec_trainable = [p for p in decoder.parameters() if p.requires_grad]
    if enc_trainable:
        param_groups.append({"params": enc_trainable, "lr": encoder_lr})
    if dec_trainable:
        param_groups.append({"params": dec_trainable, "lr": decoder_lr})
    if not param_groups:
        raise ValueError("Cannot train jointly when both encoder and decoder are completely frozen.")

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    all_trainable = enc_trainable + dec_trainable

    def collate(items: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        enc_in = tokenizer(
            [item["input_text"] for item in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )
        labels = tokenizer(
            [item["target_text"] for item in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_target_length,
        )["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            "input_ids": enc_in["input_ids"],
            "attention_mask": enc_in["attention_mask"],
            "labels": labels,
        }

    train_loader = DataLoader(
        Seq2SeqTextDataset(load_jsonl(train_path), max_train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        Seq2SeqTextDataset(load_jsonl(val_path), max_val_samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        encoder.train(not freeze_encoder)
        decoder.train(not freeze_decoder)
        train_loss_sum = 0.0
        train_steps = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            enc_out = encoder(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            dec_out = decoder(
                encoder_hidden_states=enc_out.last_hidden_state,
                encoder_attention_mask=enc_out.attention_mask,
                labels=batch["labels"].to(device),
                use_cache=False,
            )
            assert dec_out.loss is not None
            dec_out.loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(dec_out.loss.item())
            train_steps += 1

        encoder.eval()
        decoder.eval()
        val_loss_sum = 0.0
        val_steps = 0
        with torch.inference_mode():
            for batch in val_loader:
                enc_out = encoder(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                dec_out = decoder(
                    encoder_hidden_states=enc_out.last_hidden_state,
                    encoder_attention_mask=enc_out.attention_mask,
                    labels=batch["labels"].to(device),
                    use_cache=False,
                )
                assert dec_out.loss is not None
                val_loss_sum += float(dec_out.loss.item())
                val_steps += 1

        val_loss = val_loss_sum / max(1, val_steps)
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss_sum / max(1, train_steps), 4),
            "val_loss": round(val_loss, 4),
            "val_perplexity": round(math.exp(min(val_loss, 20.0)), 4),
        }
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics))

        if val_loss < best_val_loss:
            best_val_loss = round(val_loss, 4)
            meta = {
                "training_mode": "joint_encoder_decoder",
                "best_val_loss": best_val_loss,
                "epoch": epoch,
                "encoder_lr": encoder_lr,
                "decoder_lr": decoder_lr,
                "freeze_encoder": freeze_encoder,
                "freeze_decoder": freeze_decoder,
                "freeze_embeddings": freeze_embeddings,
            }
            encoder.save_pretrained(encoder_output_dir, tokenizer=tokenizer, metadata=meta)
            decoder.save_pretrained(decoder_output_dir, tokenizer=tokenizer, metadata=meta)
            encoder.save_pretrained(artifacts_dir / "encoder" / "best_joint_checkpoint", tokenizer=tokenizer, metadata=meta)
            decoder.save_pretrained(artifacts_dir / "decoder" / "best_joint_checkpoint", tokenizer=tokenizer, metadata=meta)

    compat = validate_checkpoint_pair(encoder_output_dir, decoder_output_dir)
    summary = {
        "training_mode": "joint_encoder_decoder",
        "device": device.type,
        "epochs": epochs,
        "best_val_loss": best_val_loss,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "encoder_params": encoder.parameter_summary(),
        "decoder_params": decoder.parameter_summary(),
        "encoder_output_dir": str(encoder_output_dir),
        "decoder_output_dir": str(decoder_output_dir),
        "history": history,
        "checkpoint_compatibility": compat,
    }
    (artifacts_dir / "joint_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint fine-tuning of separated Encoder and Decoder.")
    parser.add_argument("--encoder-path", type=Path, default=PROJECT_ROOT / "models" / "encoder")
    parser.add_argument("--decoder-path", type=Path, default=PROJECT_ROOT / "models" / "decoder")
    parser.add_argument("--encoder-out", type=Path, default=PROJECT_ROOT / "models" / "encoder_joint")
    parser.add_argument("--decoder-out", type=Path, default=PROJECT_ROOT / "models" / "decoder_joint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--decoder-lr", type=float, default=5e-5)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--freeze-decoder", action="store_true")
    parser.add_argument("--unfreeze-embeddings", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    summary = train_joint(
        encoder_path=args.encoder_path,
        decoder_path=args.decoder_path,
        encoder_output_dir=args.encoder_out,
        decoder_output_dir=args.decoder_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        freeze_encoder=args.freeze_encoder,
        freeze_decoder=args.freeze_decoder,
        freeze_embeddings=not args.unfreeze_embeddings,
        seed=args.seed,
        device_pref=args.device,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
