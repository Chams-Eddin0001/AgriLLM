# AgriLLM

**Multilingual Agricultural Language Model**

A decoder-only Transformer language model trained from scratch for agricultural knowledge.

## Supported Languages

- Arabic (العربية)
- Tunisian Arabic (الدارجة التونسية)
- French (Français)
- English

## Domain Coverage

Plant biology, crop management, plant diseases, soil science, irrigation, fertilizers, pest control, and agricultural practices — with emphasis on Tunisian agriculture.

## Architecture

- Decoder-only Transformer (GPT-style)
- Trained from random initialization — no pretrained weights
- Custom BPE tokenizer trained on agricultural corpus
- Autoregressive next-token prediction

## Configurations

| Config | Vocab | Layers | Dim | Heads | Parameters |
|--------|-------|--------|-----|-------|------------|
| Experimental | 1,000 | 2 | 128 | 4 | ~533K |
| Research | 8,000 | 6 | 256 | 8 | ~6.9M |

## Setup

```bash
# Create virtual environment (Python 3.13 recommended)
python3.13 -m venv .venv
source .venv/bin/activate

# Install dependencies (CPU)
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu

# Run tests
python -m pytest tests/ -v
```

## Project Structure

```
AgriLLM/
├── configs/            # Saved configuration files
├── data/
│   ├── raw/            # Raw collected data
│   ├── processed/      # Cleaned and tokenized data
│   ├── tokenizer/      # Trained tokenizer files
│   └── evaluation/     # Evaluation datasets
├── checkpoints/        # Model checkpoints
├── logs/               # Training logs
├── src/agrillm/        # Source code
│   ├── config.py       # Configuration system
│   ├── tokenizer/      # BPE tokenizer
│   ├── model/          # Transformer architecture
│   ├── training/       # Training loop
│   ├── data/           # Data pipeline
│   ├── evaluation/     # Evaluation metrics
│   └── inference/      # Text generation
├── scripts/            # Utility scripts
├── tests/              # Unit tests
├── docs/               # Documentation
├── requirements.txt
└── README.md
```

## License

See [LICENSE](LICENSE).

## Status

🚧 Under active development — Phase 1 (Foundation)
