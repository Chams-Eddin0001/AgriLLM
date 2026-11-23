"""
Tests for AgriLLM configuration system.

Tests cover:
- Default construction
- Factory methods (experimental, research)
- Validation rules
- JSON serialization/deserialization roundtrip
- Configuration consistency enforcement
- Parameter estimation
"""

import json
import sys
import tempfile
from pathlib import Path

# Add src to path so we can import agrillm
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.config import (
    ModelConfig,
    TokenizerConfig,
    DataConfig,
    TrainingConfig,
    AgriLLMConfig,
)


def test_model_config_defaults():
    """Test that default ModelConfig has valid values."""
    cfg = ModelConfig()
    assert cfg.vocab_size == 8000
    assert cfg.context_length == 256
    assert cfg.embed_dim == 256
    assert cfg.num_heads == 8
    assert cfg.num_layers == 6
    assert cfg.ff_dim == 1024
    assert cfg.head_dim == 32  # 256 / 8
    print("  ✓ ModelConfig defaults are correct")


def test_model_config_validation():
    """Test that invalid configs raise ValueError."""
    errors = 0

    # embed_dim not divisible by num_heads
    try:
        ModelConfig(embed_dim=100, num_heads=3)
        print("  ✗ Should reject embed_dim=100, num_heads=3")
        errors += 1
    except ValueError:
        print("  ✓ Rejects embed_dim not divisible by num_heads")

    # Negative vocab
    try:
        ModelConfig(vocab_size=0)
        print("  ✗ Should reject vocab_size=0")
        errors += 1
    except ValueError:
        print("  ✓ Rejects vocab_size=0")

    # Bad dropout
    try:
        ModelConfig(dropout=1.0)
        print("  ✗ Should reject dropout=1.0")
        errors += 1
    except ValueError:
        print("  ✓ Rejects dropout=1.0")

    assert errors == 0


def test_data_config_validation():
    """Test split ratio validation."""
    errors = 0

    try:
        DataConfig(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)
        print("  ✗ Should reject ratios summing to 1.5")
        errors += 1
    except ValueError:
        print("  ✓ Rejects split ratios not summing to 1.0")

    assert errors == 0


def test_training_config_validation():
    """Test training config validation."""
    errors = 0

    try:
        TrainingConfig(learning_rate=-0.001)
        print("  ✗ Should reject negative learning rate")
        errors += 1
    except ValueError:
        print("  ✓ Rejects negative learning rate")

    try:
        TrainingConfig(gradient_accumulation_steps=0)
        print("  ✗ Should reject gradient_accumulation_steps=0")
        errors += 1
    except ValueError:
        print("  ✓ Rejects gradient_accumulation_steps=0")

    assert errors == 0


def test_experimental_config():
    """Test experimental factory method."""
    cfg = AgriLLMConfig.experimental()
    assert cfg.model.vocab_size == 1000
    assert cfg.model.context_length == 64
    assert cfg.model.embed_dim == 128
    assert cfg.model.num_heads == 4
    assert cfg.model.num_layers == 2
    assert cfg.model.ff_dim == 512
    assert cfg.data.max_seq_length == 64
    assert cfg.tokenizer.vocab_size == 1000
    params = cfg.model.num_parameters_estimate
    assert params < 1_000_000, f"Experimental model too large: {params:,}"
    print(f"  ✓ Experimental config: {params:,} parameters")


def test_research_config():
    """Test research factory method."""
    cfg = AgriLLMConfig.research()
    assert cfg.model.vocab_size == 8000
    assert cfg.model.context_length == 256
    assert cfg.model.num_layers == 6
    assert cfg.data.max_seq_length == 256
    assert cfg.tokenizer.vocab_size == 8000
    params = cfg.model.num_parameters_estimate
    assert params < 20_000_000, f"Research model too large: {params:,}"
    print(f"  ✓ Research config: {params:,} parameters")


def test_consistency_enforcement():
    """Test that AgriLLMConfig enforces consistency between sub-configs."""
    cfg = AgriLLMConfig(
        model=ModelConfig(vocab_size=5000, context_length=128),
        tokenizer=TokenizerConfig(vocab_size=9999),
        data=DataConfig(max_seq_length=999),
    )
    # Should auto-correct
    assert cfg.tokenizer.vocab_size == 5000, \
        f"Tokenizer vocab should match model: {cfg.tokenizer.vocab_size}"
    assert cfg.data.max_seq_length == 128, \
        f"Data seq length should match model: {cfg.data.max_seq_length}"
    print("  ✓ Consistency enforcement works")


def test_json_roundtrip():
    """Test save/load JSON roundtrip preserves all values."""
    original = AgriLLMConfig.experimental()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test_config.json"
        original.save(path)

        # Verify file exists and is valid JSON
        assert path.exists()
        with open(path) as f:
            data = json.load(f)
        assert data["project_name"] == "AgriLLM-experimental"

        # Load and compare
        loaded = AgriLLMConfig.load(path)
        assert loaded.model.vocab_size == original.model.vocab_size
        assert loaded.model.embed_dim == original.model.embed_dim
        assert loaded.model.num_layers == original.model.num_layers
        assert loaded.training.learning_rate == original.training.learning_rate
        assert loaded.data.batch_size == original.data.batch_size

    print("  ✓ JSON roundtrip preserves all values")


def test_summary():
    """Test that summary() produces readable output."""
    cfg = AgriLLMConfig.experimental()
    summary = cfg.summary()
    assert "AgriLLM-experimental" in summary
    assert "1,000" in summary  # vocab size
    assert "128" in summary  # embed dim
    print("  ✓ Summary output is readable")


def run_all_tests():
    """Run all configuration tests."""
    print("\n" + "=" * 50)
    print("  AgriLLM Configuration Tests")
    print("=" * 50)

    total_errors = 0

    print("\n[1/8] ModelConfig defaults...")
    test_model_config_defaults()

    print("\n[2/8] ModelConfig validation...")
    total_errors += test_model_config_validation()

    print("\n[3/8] DataConfig validation...")
    total_errors += test_data_config_validation()

    print("\n[4/8] TrainingConfig validation...")
    total_errors += test_training_config_validation()

    print("\n[5/8] Experimental config factory...")
    test_experimental_config()

    print("\n[6/8] Research config factory...")
    test_research_config()

    print("\n[7/8] Consistency enforcement...")
    test_consistency_enforcement()

    print("\n[8/8] JSON roundtrip...")
    test_json_roundtrip()

    print("\n[BONUS] Summary display...")
    test_summary()

    # Print summary of experimental and research configs
    print("\n" + "=" * 50)
    print("  Configuration Summaries")
    print("=" * 50)
    print(AgriLLMConfig.experimental().summary())
    print()
    print(AgriLLMConfig.research().summary())

    print("\n" + "=" * 50)
    if total_errors == 0:
        print("  ALL TESTS PASSED ✓")
    else:
        print(f"  {total_errors} TEST(S) FAILED ✗")
    print("=" * 50 + "\n")

    return total_errors


if __name__ == "__main__":
    errors = run_all_tests()
    sys.exit(errors)
