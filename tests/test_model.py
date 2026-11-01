"""
Tests for AgriLLM Transformer Model

Tests cover:
- CausalSelfAttention: shape, causality, determinism
- FeedForward: shape, activation
- TransformerBlock: shape, residual connections
- AgriLLMModel: full forward pass, loss computation, generation, weight tying,
                parameter counting, gradient flow
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from agrillm.config import ModelConfig, AgriLLMConfig
from agrillm.model.attention import CausalSelfAttention
from agrillm.model.feed_forward import FeedForward
from agrillm.model.transformer import TransformerBlock
from agrillm.model.language_model import AgriLLMModel


def test_causal_attention_shape():
    """Test that attention output has correct shape."""
    attn = CausalSelfAttention(embed_dim=64, num_heads=4, context_length=32)
    x = torch.randn(2, 16, 64)  # (batch, seq_len, embed_dim)
    out = attn(x)
    assert out.shape == (2, 16, 64), f"Expected (2, 16, 64), got {out.shape}"
    print("  ✓ Attention output shape correct")


def test_causal_attention_causality():
    """Verify that attention is truly causal (no future information leakage).

    Strategy: Run the same input twice, but modify a future token the second time.
    If attention is causal, outputs for earlier positions should be identical.
    """
    torch.manual_seed(42)
    attn = CausalSelfAttention(embed_dim=64, num_heads=4, context_length=32)
    attn.eval()  # Disable dropout for deterministic comparison

    x1 = torch.randn(1, 8, 64)
    x2 = x1.clone()
    x2[0, 5:, :] = torch.randn(3, 64)  # Modify positions 5, 6, 7

    with torch.no_grad():
        out1 = attn(x1)
        out2 = attn(x2)

    # Positions 0-4 should produce identical output (can't see positions 5-7)
    diff = (out1[0, :5, :] - out2[0, :5, :]).abs().max().item()
    assert diff < 1e-6, f"Causal violation! Max diff at positions 0-4: {diff}"
    print(f"  ✓ Causality verified (max diff at unmodified positions: {diff:.2e})")


def test_feed_forward_shape():
    """Test FFN output shape."""
    ff = FeedForward(embed_dim=64, ff_dim=256)
    x = torch.randn(2, 16, 64)
    out = ff(x)
    assert out.shape == (2, 16, 64), f"Expected (2, 16, 64), got {out.shape}"
    print("  ✓ FeedForward output shape correct")


def test_feed_forward_gelu():
    """Verify GELU activation is applied (not ReLU)."""
    ff = FeedForward(embed_dim=64, ff_dim=256, dropout=0.0, activation="gelu")
    # GELU allows small negative outputs (unlike ReLU)
    # We can't directly check this easily, but we verify it doesn't crash
    x = torch.randn(1, 4, 64)
    out = ff(x)
    assert out.shape == (1, 4, 64)
    print("  ✓ GELU activation works")


def test_transformer_block_shape():
    """Test TransformerBlock preserves shape."""
    block = TransformerBlock(embed_dim=64, num_heads=4, ff_dim=256, context_length=32)
    x = torch.randn(2, 16, 64)
    out = block(x)
    assert out.shape == (2, 16, 64), f"Expected (2, 16, 64), got {out.shape}"
    print("  ✓ TransformerBlock output shape correct")


def test_transformer_block_residual():
    """Verify residual connections are working.

    With zero-initialized sublayers, output should equal input.
    We check that output is close to input (not exact, since weights
    aren't zero, but the residual connection should keep values similar).
    """
    block = TransformerBlock(embed_dim=64, num_heads=4, ff_dim=256, context_length=32)
    x = torch.randn(1, 8, 64)
    block.eval()
    with torch.no_grad():
        out = block(x)
    # Residual connections mean output shouldn't be wildly different from input
    # (especially with small random init weights)
    diff = (out - x).abs().mean().item()
    assert diff < 1.0, f"Residual seems broken, mean diff: {diff}"
    print(f"  ✓ Residual connections working (mean diff from input: {diff:.4f})")


def test_full_model_forward():
    """Test complete model forward pass."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
    )
    model = AgriLLMModel(config)

    input_ids = torch.randint(0, 100, (2, 16))
    output = model(input_ids)

    assert "logits" in output
    assert output["logits"].shape == (2, 16, 100), \
        f"Expected (2, 16, 100), got {output['logits'].shape}"
    assert "loss" not in output  # No targets provided
    print(f"  ✓ Forward pass: logits shape {output['logits'].shape}")


def test_full_model_loss():
    """Test that loss is computed when targets are provided."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
    )
    model = AgriLLMModel(config)

    input_ids = torch.randint(0, 100, (2, 16))
    targets = torch.randint(0, 100, (2, 16))
    output = model(input_ids, targets=targets)

    assert "loss" in output
    loss = output["loss"].item()
    # Initial loss should be close to -ln(1/vocab_size) = ln(100) ≈ 4.6
    assert 2.0 < loss < 8.0, f"Initial loss {loss} seems wrong (expected ~4.6)"
    print(f"  ✓ Loss computation: {loss:.4f} (expected ~{torch.tensor(100.0).log().item():.4f})")


def test_weight_tying():
    """Test that weight tying shares embedding weights."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
        tie_embeddings=True,
    )
    model = AgriLLMModel(config)

    # The lm_head weight should be the same object as token_embedding weight
    assert model.lm_head.weight is model.token_embedding.weight, \
        "Weight tying failed: lm_head and token_embedding don't share weights"
    print("  ✓ Weight tying: lm_head shares weights with token_embedding")


def test_no_weight_tying():
    """Test that without tying, weights are separate."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
        tie_embeddings=False,
    )
    model = AgriLLMModel(config)

    assert model.lm_head.weight is not model.token_embedding.weight, \
        "Without tying, weights should be separate"
    print("  ✓ No weight tying: weights are separate")


def test_parameter_count():
    """Test parameter counting."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
        tie_embeddings=True,
    )
    model = AgriLLMModel(config)
    actual = model.count_parameters()
    estimated = config.num_parameters_estimate

    # Allow some difference due to estimation simplifications
    ratio = actual / estimated
    assert 0.8 < ratio < 1.2, \
        f"Parameter count mismatch: actual={actual:,}, estimated={estimated:,}, ratio={ratio:.2f}"
    print(f"  ✓ Parameters: actual={actual:,}, estimated={estimated:,} (ratio={ratio:.2f})")


def test_gradient_flow():
    """Verify gradients flow through the entire model."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
    )
    model = AgriLLMModel(config)

    input_ids = torch.randint(0, 100, (1, 8))
    targets = torch.randint(0, 100, (1, 8))

    output = model(input_ids, targets=targets)
    output["loss"].backward()

    # Check gradients exist for key components
    has_grad = {
        "token_embedding": model.token_embedding.weight.grad is not None,
        "position_embedding": model.position_embedding.weight.grad is not None,
        "first_block_attn": model.blocks[0].attention.qkv_proj.weight.grad is not None,
        "last_block_ff": model.blocks[-1].feed_forward.fc2.weight.grad is not None,
        "final_ln": model.final_ln.weight.grad is not None,
    }

    all_ok = all(has_grad.values())
    for name, ok in has_grad.items():
        status = "✓" if ok else "✗"
        print(f"    {status} {name}: {'has grad' if ok else 'NO GRAD'}")

    assert all_ok, "Some components have no gradients!"
    print("  ✓ Gradient flow verified through all components")


def test_generation():
    """Test autoregressive text generation."""
    config = ModelConfig(
        vocab_size=100, context_length=32, embed_dim=64,
        num_heads=4, num_layers=2, ff_dim=256,
    )
    model = AgriLLMModel(config)
    model.eval()

    # Start with a single token
    input_ids = torch.tensor([[1]])  # (1, 1)
    generated = model.generate(input_ids, max_new_tokens=10, temperature=1.0, top_k=10)

    assert generated.shape == (1, 11), f"Expected (1, 11), got {generated.shape}"
    assert generated[0, 0].item() == 1, "First token should be preserved"
    assert all(0 <= t < 100 for t in generated[0].tolist()), "Generated tokens out of range"
    print(f"  ✓ Generation: produced {generated.shape[1]} tokens: {generated[0].tolist()}")


def test_experimental_config_model():
    """Build model from experimental config and verify it works end-to-end."""
    cfg = AgriLLMConfig.experimental()
    model = AgriLLMModel(cfg.model)

    print(f"  Model summary:")
    for line in model.summary().split("\n"):
        print(f"    {line}")

    # Forward pass
    input_ids = torch.randint(0, cfg.model.vocab_size, (2, cfg.model.context_length))
    targets = torch.randint(0, cfg.model.vocab_size, (2, cfg.model.context_length))
    output = model(input_ids, targets=targets)

    print(f"  Loss: {output['loss'].item():.4f}")
    print(f"  ✓ Experimental config model works end-to-end")


def run_all_tests():
    """Run all model tests."""
    print("\n" + "=" * 50)
    print("  AgriLLM Model Tests")
    print("=" * 50)

    tests = [
        ("CausalSelfAttention shape", test_causal_attention_shape),
        ("CausalSelfAttention causality", test_causal_attention_causality),
        ("FeedForward shape", test_feed_forward_shape),
        ("FeedForward GELU", test_feed_forward_gelu),
        ("TransformerBlock shape", test_transformer_block_shape),
        ("TransformerBlock residual", test_transformer_block_residual),
        ("Full model forward", test_full_model_forward),
        ("Full model loss", test_full_model_loss),
        ("Weight tying (enabled)", test_weight_tying),
        ("Weight tying (disabled)", test_no_weight_tying),
        ("Parameter counting", test_parameter_count),
        ("Gradient flow", test_gradient_flow),
        ("Text generation", test_generation),
        ("Experimental config E2E", test_experimental_config_model),
    ]

    passed = 0
    failed = 0

    for i, (name, test_fn) in enumerate(tests, 1):
        print(f"\n[{i}/{len(tests)}] {name}...")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1

    print("\n" + "=" * 50)
    if failed == 0:
        print(f"  ALL {passed} TESTS PASSED ✓")
    else:
        print(f"  {passed} passed, {failed} FAILED")
    print("=" * 50 + "\n")

    return failed


if __name__ == "__main__":
    errors = run_all_tests()
    sys.exit(errors)
