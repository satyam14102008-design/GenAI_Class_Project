"""Independent Decoder-only fine-tuning using frozen precomputed encoder representations.

Two-stage decoupled workflow:
  Stage 1 (optional, runs once): Precompute and cache frozen encoder hidden states as
                                 safe .safetensors files, then UNLOAD the encoder completely.
  Stage 2 (decoder training):    Load ONLY IndependentT5Decoder and train with teacher-forced
                                 cross-entropy LM loss directly against cached hidden states.

Saves independent checkpoints to artifacts/decoder/ and --output-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import empty_device_cache, resolve_device
from app.decoder.model import IndependentT5Decoder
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


def precompute_frozen_representations(
    *,
    encoder_path: Path,
    rows: list[dict[str, Any]],
    cache_path: Path,
    device: torch.device,
    max_input_length: int = 256,
    local_files_only: bool = True,
) -> Path:
    """Encode dataset inputs once with the frozen encoder and persist safely to safetensors."""
    from app.encoder.model import IndependentT5Encoder

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps([r["input_text"] for r in rows], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("digest") == digest and meta.get("count") == len(rows):
            return cache_path

    tok_source = str(encoder_path) if (encoder_path / "tokenizer_config.json").exists() else "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=local_files_only)
    encoder = IndependentT5Encoder.from_pretrained(encoder_path, map_location="cpu")
    encoder.freeze_all()
    encoder.to(device)
    encoder.eval()

    tensors: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for idx, row in enumerate(rows):
            enc = tokenizer(
                row["input_text"],
                return_tensors="pt",
                truncation=True,
                max_length=max_input_length,
            )
            out = encoder(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )
            tensors[f"hs_{idx}"] = out.last_hidden_state.squeeze(0).detach().cpu().contiguous()
            tensors[f"mask_{idx}"] = out.attention_mask.squeeze(0).detach().cpu().to(torch.int64).contiguous()

    save_file(tensors, str(cache_path))
    meta_path.write_text(
        json.dumps(
            {
                "digest": digest,
                "count": len(rows),
                "encoder_path": str(encoder_path),
                "d_model": encoder.d_model,
                "max_input_length": max_input_length,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Explicitly drop encoder before decoder training starts
    del encoder
    empty_device_cache(device)
    return cache_path


class CachedEncoderDataset(Dataset):
    """Serves precomputed frozen encoder hidden states paired with target texts."""

    def __init__(self, rows: list[dict[str, Any]], tensors: dict[str, torch.Tensor]) -> None:
        self.rows = rows
        self.tensors = tensors

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "encoder_hidden_states": self.tensors[f"hs_{idx}"],
            "encoder_attention_mask": self.tensors[f"mask_{idx}"],
            "target_text": self.rows[idx]["target_text"],
        }


def train_decoder(
    *,
    encoder_path: Path = PROJECT_ROOT / "models" / "encoder",
    decoder_path: Path = PROJECT_ROOT / "models" / "decoder",
    output_dir: Path = PROJECT_ROOT / "models" / "decoder_finetuned",
    artifacts_dir: Path = PROJECT_ROOT / "artifacts" / "decoder",
    train_path: Path = PROJECT_ROOT / "data" / "processed" / "train.jsonl",
    val_path: Path = PROJECT_ROOT / "data" / "processed" / "val.jsonl",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    max_input_length: int = 256,
    max_target_length: int = 192,
    freeze_embeddings: bool = True,
    freeze_lm_head: bool = False,
    freeze_bottom_layers: int = 0,
    seed: int = 42,
    device_pref: str = "auto",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Train ONLY IndependentT5Decoder using frozen cached encoder hidden states."""
    set_seed(seed)
    device = resolve_device(device_pref)

    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    if max_train_samples:
        train_rows = train_rows[:max_train_samples]
    if max_val_samples:
        val_rows = val_rows[:max_val_samples]

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = artifacts_dir / "frozen_representations"
    train_cache = precompute_frozen_representations(
        encoder_path=encoder_path,
        rows=train_rows,
        cache_path=rep_dir / "train_reps.safetensors",
        device=device,
        max_input_length=max_input_length,
        local_files_only=local_files_only,
    )
    val_cache = precompute_frozen_representations(
        encoder_path=encoder_path,
        rows=val_rows,
        cache_path=rep_dir / "val_reps.safetensors",
        device=device,
        max_input_length=max_input_length,
        local_files_only=local_files_only,
    )

    train_tensors = load_file(str(train_cache), device="cpu")
    val_tensors = load_file(str(val_cache), device="cpu")

    tok_source = str(decoder_path) if (decoder_path / "tokenizer_config.json").exists() else "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(tok_source, local_files_only=local_files_only)
    decoder = IndependentT5Decoder.from_pretrained(decoder_path, map_location="cpu")
    decoder.assert_no_encoder_weights()

    # Apply requested freezing / unfreezing controls
    decoder.unfreeze_all()
    if freeze_embeddings:
        decoder.freeze_embeddings(True)
    if freeze_lm_head:
        decoder.freeze_lm_head(True)
    if freeze_bottom_layers > 0:
        decoder.freeze_bottom_layers(freeze_bottom_layers)

    decoder.to(device)
    trainable_params = [p for p in decoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_s = max(item["encoder_hidden_states"].size(0) for item in items)
        h_dim = items[0]["encoder_hidden_states"].size(1)
        bsz = len(items)
        hs_batch = torch.zeros((bsz, max_s, h_dim), dtype=items[0]["encoder_hidden_states"].dtype)
        mask_batch = torch.zeros((bsz, max_s), dtype=torch.long)
        for i, item in enumerate(items):
            s = item["encoder_hidden_states"].size(0)
            hs_batch[i, :s] = item["encoder_hidden_states"]
            mask_batch[i, :s] = item["encoder_attention_mask"]

        labels = tokenizer(
            [item["target_text"] for item in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_target_length,
        )["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            "encoder_hidden_states": hs_batch,
            "encoder_attention_mask": mask_batch,
            "labels": labels,
        }

    train_loader = DataLoader(
        CachedEncoderDataset(train_rows, train_tensors),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        CachedEncoderDataset(val_rows, val_tensors),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    best_val_loss = float("inf")
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        decoder.train()
        train_loss_sum = 0.0
        train_steps = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = decoder(
                encoder_hidden_states=batch["encoder_hidden_states"].to(device),
                encoder_attention_mask=batch["encoder_attention_mask"].to(device),
                labels=batch["labels"].to(device),
                use_cache=False,
            )
            assert out.loss is not None
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            train_loss_sum += float(out.loss.item())
            train_steps += 1

        decoder.eval()
        val_loss_sum = 0.0
        val_steps = 0
        with torch.inference_mode():
            for batch in val_loader:
                out = decoder(
                    encoder_hidden_states=batch["encoder_hidden_states"].to(device),
                    encoder_attention_mask=batch["encoder_attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                    use_cache=False,
                )
                assert out.loss is not None
                val_loss_sum += float(out.loss.item())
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
                "training_mode": "decoder_only_frozen_encoder",
                "best_val_loss": best_val_loss,
                "epoch": epoch,
                "freeze_embeddings": freeze_embeddings,
                "freeze_lm_head": freeze_lm_head,
                "freeze_bottom_layers": freeze_bottom_layers,
            }
            decoder.save_pretrained(artifacts_dir / "best_checkpoint", tokenizer=tokenizer, metadata=meta)
            decoder.save_pretrained(output_dir, tokenizer=tokenizer, metadata=meta)

    compat = validate_checkpoint_pair(encoder_path, output_dir)
    summary = {
        "training_mode": "decoder_only_frozen_encoder",
        "encoder_invoked_during_training": False,
        "device": device.type,
        "epochs": epochs,
        "best_val_loss": best_val_loss,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "decoder_params": decoder.parameter_summary(),
        "output_dir": str(output_dir),
        "frozen_train_cache": str(train_cache),
        "frozen_val_cache": str(val_cache),
        "history": history,
        "checkpoint_compatibility": compat,
    }
    (artifacts_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Independent Decoder-only fine-tuning with frozen encoder representations."
    )
    parser.add_argument("--encoder-path", type=Path, default=PROJECT_ROOT / "models" / "encoder")
    parser.add_argument("--decoder-path", type=Path, default=PROJECT_ROOT / "models" / "decoder")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models" / "decoder_finetuned")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "decoder")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-input-length", type=int, default=256)
    parser.add_argument("--max-target-length", type=int, default=192)
    parser.add_argument("--unfreeze-embeddings", action="store_true")
    parser.add_argument("--freeze-lm-head", action="store_true")
    parser.add_argument("--freeze-bottom-layers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    summary = train_decoder(
        encoder_path=args.encoder_path,
        decoder_path=args.decoder_path,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_input_length=args.max_input_length,
        max_target_length=args.max_target_length,
        freeze_embeddings=not args.unfreeze_embeddings,
        freeze_lm_head=args.freeze_lm_head,
        freeze_bottom_layers=args.freeze_bottom_layers,
        seed=args.seed,
        device_pref=args.device,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
