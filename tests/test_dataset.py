"""
Tests for AgriLLM PyTorch Dataset and DataLoader Pipeline
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from agrillm.config import ModelConfig
from agrillm.data.dataset import (
    AgriDataset,
    agri_collate_fn,
    create_dataloaders,
    load_jsonl_records,
)
from agrillm.model.language_model import AgriLLMModel
from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer


def get_test_tokenizer() -> AgriTokenizer:
    """Load the verified tokenizer trained in Phase 2."""
    tok_dir = Path("data/tokenizer")
    assert tok_dir.exists(), "Tokenizer directory missing, run Phase 2 first"
    return AgriTokenizer.load(tok_dir)


def test_causal_shifting_exact():
    """Verify that targets are shifted by exactly 1 position: target[t] == input[t+1]."""
    tokenizer = get_test_tokenizer()
    record = {
        "doc_id": "TEST-SHIFT",
        "language": "ar",
        "clean_text": "شجرة الزيتون المباركة في تونس",
    }
    dataset = AgriDataset([record], tokenizer=tokenizer, max_seq_length=16)
    sample = dataset[0]

    input_ids = sample["input_ids"]
    targets = sample["targets"]
    mask = sample["attention_mask"]

    # Active length
    active_len = mask.sum().item()
    assert active_len >= 3, f"Expected at least 3 active tokens, got {active_len}"

    # For all active positions except the last, input[t+1] == target[t]
    for t in range(active_len - 1):
        assert targets[t].item() == input_ids[t + 1].item(), (
            f"Causal shift mismatch at pos {t}: target={targets[t].item()} vs input[t+1]={input_ids[t+1].item()}"
        )


def test_padding_and_loss_masking():
    """Verify padding tokens receive pad_token_id in inputs and -1 in targets."""
    tokenizer = get_test_tokenizer()
    record = {
        "doc_id": "TEST-PAD",
        "language": "fr",
        "clean_text": "L'olivier résiste.",
    }
    max_len = 32
    dataset = AgriDataset([record], tokenizer=tokenizer, max_seq_length=max_len)
    sample = dataset[0]

    input_ids = sample["input_ids"]
    targets = sample["targets"]
    mask = sample["attention_mask"]

    active_len = mask.sum().item()
    assert active_len < max_len, "Sample should be shorter than max_seq_length"

    # Active positions must have valid targets (not -1)
    for i in range(active_len):
        assert mask[i].item() == 1
        assert targets[i].item() != -1

    # Padded positions must have pad_token_id in input and -1 in target
    for i in range(active_len, max_len):
        assert mask[i].item() == 0, f"Mask should be 0 at padding position {i}"
        assert input_ids[i].item() == tokenizer.pad_token_id, f"Expected pad_id at input {i}"
        assert targets[i].item() == -1, f"Expected -1 at target {i}, got {targets[i].item()}"


def test_document_boundary_respect():
    """Verify documents are kept separate and not concatenated without boundary tokens."""
    tokenizer = get_test_tokenizer()
    records = [
        {"doc_id": "DOC-1", "language": "ar", "clean_text": "القمح الصلب في باجة."},
        {"doc_id": "DOC-2", "language": "en", "clean_text": "Citrus groves in Nabeul."},
    ]
    dataset = AgriDataset(records, tokenizer=tokenizer, max_seq_length=64)

    assert len(dataset) == 2, f"Expected 2 separate samples, got {len(dataset)}"
    assert dataset[0]["doc_id"] == "DOC-1"
    assert dataset[1]["doc_id"] == "DOC-2"

    # Verify both samples start with <bos> token
    bos_id = tokenizer.bos_token_id
    assert dataset[0]["input_ids"][0].item() == bos_id
    assert dataset[1]["input_ids"][0].item() == bos_id


def test_edge_cases_empty_short_long_special():
    """Test edge cases: empty docs, very short, long requiring chunking, special-token-only."""
    tokenizer = get_test_tokenizer()

    records = [
        # 1. Empty text -> should be skipped gracefully
        {"doc_id": "EDGE-EMPTY", "language": "en", "clean_text": ""},
        {"doc_id": "EDGE-WHITESPACE", "language": "en", "clean_text": "    \n   "},
        # 2. Very short document (single word)
        {"doc_id": "EDGE-SHORT", "language": "ar", "clean_text": "زيتون"},
        # 3. Document with special tokens only
        {"doc_id": "EDGE-SPECIAL", "language": "fr", "clean_text": "<bos> <eos>"},
        # 4. Long document requiring chunking within document boundaries
        {
            "doc_id": "EDGE-LONG",
            "language": "en",
            "clean_text": " " .join(["agricultural"] * 100),  # Long sequence
        },
    ]

    dataset = AgriDataset(records, tokenizer=tokenizer, max_seq_length=16)

    # Empty docs skipped
    doc_ids = [s["doc_id"] for s in dataset.samples]
    assert "EDGE-EMPTY" not in doc_ids
    assert "EDGE-WHITESPACE" not in doc_ids

    # Short doc retained and valid
    assert "EDGE-SHORT" in doc_ids
    # Long doc chunked into multiple segments
    long_chunks = [s for s in dataset.samples if s["doc_id"] == "EDGE-LONG"]
    assert len(long_chunks) > 1, f"Long document should be chunked, got {len(long_chunks)} chunks"

    # All chunks must produce valid tensors
    for i in range(len(dataset)):
        item = dataset[i]
        assert item["input_ids"].shape == (16,)
        assert item["targets"].shape == (16,)
        assert item["attention_mask"].shape == (16,)


def test_dataloader_batching_and_shapes():
    """Verify DataLoader collation, tensor dtypes, and batch shapes."""
    tokenizer = get_test_tokenizer()
    dataloaders = create_dataloaders(
        processed_dir="data/processed",
        tokenizer=tokenizer,
        batch_size=4,
        max_seq_length=32,
        seed=42,
    )

    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]
    test_loader = dataloaders["test"]

    assert len(train_loader) > 0
    assert len(val_loader) > 0
    assert len(test_loader) > 0

    batch = next(iter(train_loader))
    assert batch["input_ids"].shape == (4, 32)
    assert batch["targets"].shape == (4, 32)
    assert batch["attention_mask"].shape == (4, 32)

    assert batch["input_ids"].dtype == torch.long
    assert batch["targets"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.long


def test_deterministic_dataloader_shuffling():
    """Verify that providing a seed makes train dataloader shuffling reproducible."""
    tokenizer = get_test_tokenizer()

    loaders_1 = create_dataloaders(
        processed_dir="data/processed",
        tokenizer=tokenizer,
        batch_size=2,
        max_seq_length=16,
        seed=1337,
    )
    loaders_2 = create_dataloaders(
        processed_dir="data/processed",
        tokenizer=tokenizer,
        batch_size=2,
        max_seq_length=16,
        seed=1337,
    )

    batch_1 = next(iter(loaders_1["train"]))
    batch_2 = next(iter(loaders_2["train"]))

    assert torch.equal(batch_1["input_ids"], batch_2["input_ids"]), "DataLoader not deterministic with same seed!"
    assert batch_1["doc_ids"] == batch_2["doc_ids"]


def test_attention_mask_prevents_padding_influence():
    """Verify that padding positions do not influence representations of active positions."""
    config = ModelConfig(
        vocab_size=get_test_tokenizer().vocab_size,
        context_length=32,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
    )
    model = AgriLLMModel(config)
    model.eval()

    # Create two sequences with IDENTICAL first 5 tokens, but sequence B has different tokens in padded positions
    seq_a = torch.tensor([[10, 20, 30, 40, 50, 0, 0, 0]], dtype=torch.long)
    mask_a = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)

    # seq_b has identical first 5 tokens, but garbage at positions 5, 6, 7 (which are masked as pad)
    seq_b = torch.tensor([[10, 20, 30, 40, 50, 99, 88, 77]], dtype=torch.long)
    mask_b = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)

    with torch.no_grad():
        out_a = model(seq_a, attention_mask=mask_a)["logits"]
        out_b = model(seq_b, attention_mask=mask_b)["logits"]

    # The logits for the first 5 positions should be identical because positions 5..7 are masked out by attention_mask
    diff = (out_a[0, :5, :] - out_b[0, :5, :]).abs().max().item()
    assert diff < 1e-5, f"Padding positions influenced active representations! Max diff: {diff}"


def test_model_forward_backward_on_real_batch():
    """Verify full forward pass, loss calculation, backward gradient flow, and no NaN/Inf."""
    tokenizer = get_test_tokenizer()
    dataloaders = create_dataloaders(
        processed_dir="data/processed",
        tokenizer=tokenizer,
        batch_size=2,
        max_seq_length=32,
        seed=42,
    )

    batch = next(iter(dataloaders["train"]))
    input_ids = batch["input_ids"]
    targets = batch["targets"]
    attention_mask = batch["attention_mask"]

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=32,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        ff_dim=256,
    )
    model = AgriLLMModel(config)
    model.train()

    # Forward pass
    output = model(input_ids, targets=targets, attention_mask=attention_mask)
    loss = output["loss"]
    logits = output["logits"]

    # Verify loss and logits are not NaN or Inf
    assert not torch.isnan(loss).item(), "Loss is NaN!"
    assert not torch.isinf(loss).item(), "Loss is Inf!"
    assert not torch.isnan(logits).any().item(), "Logits contain NaN!"
    assert not torch.isinf(logits).any().item(), "Logits contain Inf!"
    assert loss.item() > 0.0

    # Backward pass
    loss.backward()

    # Verify gradients exist and are free of NaN/Inf
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert not torch.isnan(param.grad).any().item(), f"Gradient for {name} contains NaN!"
            assert not torch.isinf(param.grad).any().item(), f"Gradient for {name} contains Inf!"


def run_all_dataset_tests():
    print("=" * 50)
    print("  AgriLLM PyTorch Dataset & DataLoader Tests")
    print("=" * 50)
    test_causal_shifting_exact()
    print("  ✓ Causal target shifting exactness verified (y_t = x_{t+1})")
    test_padding_and_loss_masking()
    print("  ✓ Padding and loss masking verified (pad target = -1)")
    test_document_boundary_respect()
    print("  ✓ Document boundary preservation verified (no cross-contamination)")
    test_edge_cases_empty_short_long_special()
    print("  ✓ Edge cases verified (empty, short, long chunked, special tokens)")
    test_dataloader_batching_and_shapes()
    print("  ✓ DataLoader batch collation, dtypes, and shapes verified")
    test_deterministic_dataloader_shuffling()
    print("  ✓ Deterministic data loading verified with seeded generator")
    test_attention_mask_prevents_padding_influence()
    print("  ✓ Attention mask prevents padded positions from leaking into predictions")
    test_model_forward_backward_on_real_batch()
    print("  ✓ Model forward and backward passes verified with zero NaN/Inf on real corpus batches")
    print("=" * 50)
    print("  ALL 8 DATASET TESTS PASSED ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_dataset_tests()
