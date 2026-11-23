"""
AgriLLM PyTorch Dataset and DataLoader Pipeline

Implements dataset and dataloading utilities for autoregressive causal language modeling:
- AgriDataset: Document-boundary-preserving PyTorch Dataset.
- Fixed-length sequence chunking within document boundaries (no cross-document pollution).
- Causal input/target shifting: x_t -> target y_t = x_{t+1}.
- Dynamic/fixed padding and attention mask generation.
- Loss masking: padded target positions receive ignore_index (-1) so they never contribute to loss.
- Deterministic data loading with seed control.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Any

import torch
from torch.utils.data import Dataset, DataLoader

from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer


class AgriDataset(Dataset):
    """PyTorch Dataset for autoregressive causal language modeling.

    Features:
    - Strictly preserves document boundaries: documents are never concatenated across
      sample boundaries without explicit boundary markers (<bos> / <eos>).
    - Causal shifting: for a sequence of tokens [t_0, t_1, ..., t_k],
        input_ids = [t_0, t_1, ..., t_{k-1}]
        targets   = [t_1, t_2, ..., t_k]
    - Padding: input_ids padded with pad_token_id.
    - Loss masking: target padding positions set to ignore_index (-1).
    - Attention mask: 1 for active tokens, 0 for padding positions.

    Args:
        records: List of document dicts or DocumentMetadata instances.
        tokenizer: AgriTokenizer instance.
        max_seq_length: Maximum sequence length (T) fed into the Transformer.
        ignore_index: Target value for padded tokens (default: -1).
        add_language_token: If True, prepends language token <ar>, <tn>, <fr>, <en>.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: AgriTokenizer,
        max_seq_length: int = 64,
        ignore_index: int = -1,
        add_language_token: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.ignore_index = ignore_index
        self.add_language_token = add_language_token

        self.samples: list[dict[str, Any]] = []
        self._process_records(records)

    def _process_records(self, records: list[dict[str, Any]]) -> None:
        """Tokenize and create chunked training samples strictly respecting document boundaries."""
        for rec in records:
            doc_id = rec.get("doc_id", "UNKNOWN")
            lang = rec.get("language", "unknown")
            text = rec.get("clean_text", rec.get("text", ""))

            if not text or not text.strip():
                # Skip empty text
                continue

            # Tokenize text
            token_ids = self.tokenizer.encode(
                text,
                add_special_tokens=True,
                lang=lang if self.add_language_token and lang in ("ar", "tn", "fr", "en") else None,
            )

            # A valid causal LM sequence needs at least 2 tokens (1 input, 1 target)
            if len(token_ids) < 2:
                # Handle edge case: very short document (< 2 tokens)
                # Pad to at least 2 tokens so causal shift is valid
                if len(token_ids) == 1:
                    token_ids = [self.tokenizer.bos_token_id, token_ids[0]]
                else:
                    token_ids = [self.tokenizer.bos_token_id, self.tokenizer.eos_token_id]

            # Sequence length needed for 1 training sample is max_seq_length + 1
            # (since input is seq[:-1] and target is seq[1:])
            target_chunk_len = self.max_seq_length + 1

            if len(token_ids) <= target_chunk_len:
                # Single sample from this document
                self.samples.append({
                    "doc_id": doc_id,
                    "language": lang,
                    "crops": rec.get("crops", []),
                    "token_ids": token_ids,
                })
            else:
                # Chunk document into segments of length target_chunk_len
                # Chunking strictly WITHIN this document
                for start_idx in range(0, len(token_ids) - 1, self.max_seq_length):
                    chunk = token_ids[start_idx : start_idx + target_chunk_len]
                    if len(chunk) < 2:
                        continue
                    self.samples.append({
                        "doc_id": doc_id,
                        "language": lang,
                        "crops": rec.get("crops", []),
                        "token_ids": chunk,
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        tokens = sample["token_ids"]

        # Causal shift:
        # input_ids: tokens from 0 to N-1
        # targets:   tokens from 1 to N
        raw_inputs = tokens[:-1]
        raw_targets = tokens[1:]

        seq_len = min(len(raw_inputs), self.max_seq_length)
        inputs = raw_inputs[:seq_len]
        targets = raw_targets[:seq_len]

        # Padding
        pad_len = self.max_seq_length - seq_len
        pad_token_id = self.tokenizer.pad_token_id

        input_ids = inputs + [pad_token_id] * pad_len
        # Targets at padding positions receive ignore_index (-1)
        target_ids = targets + [self.ignore_index] * pad_len
        # Attention mask: 1 for active positions, 0 for padded positions
        attention_mask = [1] * seq_len + [0] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "targets": torch.tensor(target_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "doc_id": sample["doc_id"],
            "language": sample["language"],
        }


def agri_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function for DataLoader batches.

    Assembles batch tensors and metadata lists.
    """
    input_ids = torch.stack([item["input_ids"] for item in batch])
    targets = torch.stack([item["targets"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    doc_ids = [item["doc_id"] for item in batch]
    languages = [item["language"] for item in batch]

    return {
        "input_ids": input_ids,
        "targets": targets,
        "attention_mask": attention_mask,
        "doc_ids": doc_ids,
        "languages": languages,
    }


def load_jsonl_records(file_path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of record dicts."""
    records: list[dict[str, Any]] = []
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                records.append(json.loads(line_str))
    return records


def create_dataloaders(
    processed_dir: str | Path,
    tokenizer: AgriTokenizer,
    batch_size: int = 16,
    max_seq_length: int = 64,
    num_workers: int = 0,
    seed: int = 42,
    shuffle_train: bool = True,
) -> dict[str, DataLoader]:
    """Create reproducible PyTorch DataLoaders for train, val, and test splits.

    Args:
        processed_dir: Directory containing train.jsonl, val.jsonl, test.jsonl.
        tokenizer: AgriTokenizer instance.
        batch_size: Batch size for DataLoaders.
        max_seq_length: Context length for sequence chunking.
        num_workers: Number of DataLoader worker threads (0 for main process).
        seed: Random seed for deterministic shuffling.
        shuffle_train: Whether to shuffle the training set.

    Returns:
        dict with keys "train", "val", "test" pointing to respective DataLoaders.
    """
    dir_path = Path(processed_dir)

    train_records = load_jsonl_records(dir_path / "train.jsonl")
    val_records = load_jsonl_records(dir_path / "val.jsonl")
    test_records = load_jsonl_records(dir_path / "test.jsonl")

    train_dataset = AgriDataset(
        records=train_records,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )
    val_dataset = AgriDataset(
        records=val_records,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )
    test_dataset = AgriDataset(
        records=test_records,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )

    # Deterministic generator for shuffling
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        generator=generator if shuffle_train else None,
        collate_fn=agri_collate_fn,
        num_workers=num_workers,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=agri_collate_fn,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=agri_collate_fn,
        num_workers=num_workers,
        pin_memory=False,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
