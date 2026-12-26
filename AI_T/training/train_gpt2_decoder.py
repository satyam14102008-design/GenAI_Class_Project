"""Fine-tune local pretrained gpt2 on AI Tutor educational explanations & Q/A for /generate."""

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
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import PROJECT_ROOT
from app.core.device import resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CLMDocumentDataset(Dataset):
    def __init__(self, docs: list[str], tokenizer: Any, max_length: int = 160) -> None:
        self.items: list[dict[str, torch.Tensor]] = []
        for doc in docs:
            enc = tokenizer(
                doc,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            ids = enc["input_ids"].squeeze(0)
            mask = enc["attention_mask"].squeeze(0)
            labels = ids.clone()
            labels[mask == 0] = -100
            self.items.append({"input_ids": ids, "attention_mask": mask, "labels": labels})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def train_gpt2_decoder(
    *,
    base_model: str = "gpt2",
    train_file: Path = PROJECT_ROOT / "data" / "processed" / "decoder_clm_train.txt",
    val_file: Path = PROJECT_ROOT / "data" / "processed" / "decoder_clm_val.txt",
    output_dir: Path = PROJECT_ROOT / "models" / "gpt2_decoder_tutor",
    epochs: int = 4,
    batch_size: int = 8,
    lr: float = 3e-5,
    max_length: int = 160,
    seed: int = 42,
    device_pref: str = "auto",
    local_files_only: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    device = resolve_device(device_pref)

    train_docs = [d.strip() for d in train_file.read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]
    val_docs = [d.strip() for d in val_file.read_text(encoding="utf-8").split("<|endoftext|>") if d.strip()]

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=local_files_only)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    train_loader = DataLoader(
        CLMDocumentDataset(train_docs, tokenizer, max_length=max_length),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        CLMDocumentDataset(val_docs, tokenizer, max_length=max_length),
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
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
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
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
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

    # Quick sample generation check
    best_model = AutoModelForCausalLM.from_pretrained(str(output_dir), local_files_only=True)
    if hasattr(best_model, "set_use_kernels"):
        best_model.set_use_kernels(False)
    best_model = best_model.to(device).eval()
    samples: dict[str, str] = {}
    for prompt in (
        "Question: What is photosynthesis?\nAnswer:",
        "Gravity is the force that",
    ):
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            gen = best_model.generate(
                **enc,
                max_new_tokens=50,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        samples[prompt] = tokenizer.decode(gen[0], skip_special_tokens=True).strip()

    summary = {
        "model_name": "Fine-Tuned GPT-2 Decoder",
        "base_model": base_model,
        "device": device.type,
        "epochs": epochs,
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "best_val_loss": round(best_val_loss, 4),
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "output_dir": str(output_dir),
        "history": history,
        "sample_generations": samples,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(train_gpt2_decoder(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device_pref=args.device), indent=2))
