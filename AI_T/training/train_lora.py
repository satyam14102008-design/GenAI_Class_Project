"""Reproducible LoRA fine-tuning script for google/flan-t5-small on Apple Silicon MPS / CPU."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from app.config import PROJECT_ROOT
from app.core.device import resolve_device


def load_jsonl_dataset(path: Path) -> Dataset:
    """Load a JSONL split into a Hugging Face Dataset."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return Dataset.from_list(rows)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def train(
    *,
    base_model_name: str = "google/flan-t5-small",
    train_path: Path = PROJECT_ROOT / "data" / "processed" / "train.jsonl",
    val_path: Path = PROJECT_ROOT / "data" / "processed" / "val.jsonl",
    output_dir: Path = PROJECT_ROOT / "models" / "flan_t5_lora",
    checkpoint_dir: Path = PROJECT_ROOT / "models" / "checkpoints",
    epochs: int = 12,
    batch_size: int = 8,
    grad_accum: int = 1,
    learning_rate: float = 1e-3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_input_length: int = 256,
    max_target_length: int = 192,
    seed: int = 42,
    device_pref: str = "auto",
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Run reproducible LoRA fine-tuning with epoch checkpointing and best-model saving."""
    set_reproducible_seed(seed)
    device = resolve_device(device_pref)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=local_files_only)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        base_model_name,
        dtype=torch.float32,
        local_files_only=local_files_only,
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    trainable_params, total_params = model.get_nb_trainable_parameters()

    raw_train = load_jsonl_dataset(train_path)
    raw_val = load_jsonl_dataset(val_path)

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = raw_train.map(
        tokenize_batch,
        batched=True,
        remove_columns=raw_train.column_names,
    )
    tokenized_val = raw_val.map(
        tokenize_batch,
        batched=True,
        remove_columns=raw_val.column_names,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, pad_to_multiple_of=8)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        warmup_steps=15,
        weight_decay=0.01,
        logging_strategy="epoch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_pin_memory=False,
        fp16=False,
        bf16=False,
        use_cpu=(device.type == "cpu"),
        label_names=["labels"],
        report_to="none",
        seed=seed,
        data_seed=seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "base_model": base_model_name,
        "device": device.type,
        "seed": seed,
        "epochs": epochs,
        "train_examples": len(raw_train),
        "val_examples": len(raw_val),
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "train_loss": round(float(train_result.training_loss), 4),
        "best_val_loss": round(float(eval_metrics["eval_loss"]), 4),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "adapter_output_dir": str(output_dir),
    }

    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune google/flan-t5-small with PEFT LoRA.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu"])
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    summary = train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        device_pref=args.device,
        local_files_only=args.local_only,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
