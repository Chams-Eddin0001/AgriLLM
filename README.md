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
│   ├── inference/      # Gemma 3 GGUF/LLM + RAG + vision diagnosis server
│   └── webapi/         # Standalone web app routers (chat, auth, uploads, memory, research, market)
├── web/                # Next.js 15 standalone chat UI
├── scripts/            # Utility scripts (serve.sh, serve_web.sh, stt_service.py, RAG/SFT/vision)
├── tests/              # Unit & integration tests
├── docs/               # Documentation (see docs/WEB_APP.md)
├── requirements.txt
└── README.md
```

## Train, evaluate, serve

```bash
# Smoke test the full pipeline (tiny model, seed data)
python scripts/train.py --config configs/experimental.json --run-name smoke

# Add real documents: put files in data/raw/ + data/raw/manifest.jsonl, then
python scripts/ingest_real_data.py
python scripts/train_tokenizer.py
python scripts/train.py --config configs/research.json --run-name v1

# Serve for AgriConnect (see docs/AGRICONNECT_INTEGRATION.md)
AGRILLM_CHECKPOINT=checkpoints/v1/best.pt uvicorn agrillm.inference.server:app --port 8001
```

The 20 seed documents are **synthetic pipeline-test data**, not real FAO/INRAE content.

## Fine-tuned LLM + RAG (recommended)

The from-scratch model above cannot learn facts from this amount of data (val loss plateaus ~4.3).
The recommended path is a pretrained multilingual instruct model (default `google/gemma-3-4b-it`,
strong Arabic/French/English), QLoRA-fine-tuned on the Q&A set, with retrieval over the knowledge base.

```bash
pip install -r requirements.txt -r requirements-llm.txt

python scripts/prepare_sft_data.py      # Q&A docs -> data/sft/{train,val}.jsonl
python scripts/build_rag_index.py       # all docs/PDF chunks -> data/rag/
python scripts/finetune_qlora.py        # needs a CUDA GPU (Colab T4 is enough)
#   smaller / easier to serve on CPU:  --model google/gemma-3-1b-it

# Serve (same /generate API as before, response also includes `sources`)
AGRILLM_BACKEND=llm AGRILLM_ADAPTER=checkpoints/llm/agri-gemma-v1 \
  uvicorn agrillm.inference.server:app --port 8001
```

On Colab: open `colab/agrillm_train_gemma.ipynb` in Google Colab (GPU runtime),
which downloads 230K+ agricultural Q&A pairs from HuggingFace and trains with Unsloth.
Then download `checkpoints/llm/agri-gemma-v1/` and `data/rag/`.

## License

See [LICENSE](LICENSE).

## Status

✅ **Gemma 3 4B (GGUF) + RAG (`multilingual-e5-small`) + Plant-Disease Vision (ONNX + mmproj) + Standalone Web App** operational. See [docs/WEB_APP.md](docs/WEB_APP.md) and [docs/ROADMAP.md](docs/ROADMAP.md).
