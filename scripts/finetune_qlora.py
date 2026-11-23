"""
QLoRA fine-tune of a pretrained multilingual instruct model on the AgriLLM Q&A set.
Designed for a free Colab T4 (16 GB, fp16 only, no bf16).

Prereq:
    pip install -r requirements-llm.txt
    python scripts/prepare_sft_data.py

Run (Colab or any CUDA box):
    python scripts/finetune_qlora.py
    python scripts/finetune_qlora.py --model google/gemma-3-1b-it --epochs 3  # smaller / CPU-servable

Output: checkpoints/llm/<run-name>/  (LoRA adapter + tokenizer). Only the assistant
tokens are trained on (prompt tokens are masked with -100).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

DEFAULT_MODEL = "google/gemma-3-4b-it"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def chat_ids(tok, messages, add_generation_prompt: bool) -> list[int]:
    kwargs = dict(tokenize=True, add_generation_prompt=add_generation_prompt)
    out = tok.apply_chat_template(messages, **kwargs)
    if isinstance(out, dict):  # newer transformers may return a BatchEncoding
        out = out["input_ids"]
    return list(out)


def encode(tok, row: dict, max_len: int) -> dict | None:
    msgs = row["messages"]
    prompt = chat_ids(tok, msgs[:-1], add_generation_prompt=True)
    full = chat_ids(tok, msgs, add_generation_prompt=False)
    full = full[:max_len]
    if len(full) <= len(prompt):  # answer got truncated away
        return None
    labels = [-100] * len(prompt) + full[len(prompt):]
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels}


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", default="data/sft")
    ap.add_argument("--run-name", default="agri-gemma-v1")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Run this on Colab (T4) or another GPU machine.")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    data_dir = Path(args.data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    train_ds = [e for e in (encode(tok, r, args.max_len) for r in train_rows) if e]
    val_ds = [e for e in (encode(tok, r, args.max_len) for r in val_rows) if e]
    print(f"train={len(train_ds)} val={len(val_ds)} (max_len={args.max_len})")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=2 * args.lora_r,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()

    out_dir = Path("checkpoints/llm") / args.run_name
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch * args.grad_accum))
    targs = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.0,
        fp16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=max(steps_per_epoch // 2, 10),
        save_strategy="steps",
        save_steps=max(steps_per_epoch // 2, 10),
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ListDataset(train_ds),
        eval_dataset=ListDataset(val_ds),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    (out_dir / "base_model.txt").write_text(args.model, encoding="utf-8")
    print(f"Saved adapter to {out_dir}")


if __name__ == "__main__":
    main()
