#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

export PYTHONPATH=src
export AGRILLM_BACKEND=llm
export AGRILLM_ADAPTER=checkpoints/llm/agri-gemma-v1
export AGRILLM_RAG_DIR=data/rag

echo "🌿 Starting AgriLLM server on http://127.0.0.1:8001..."
echo "Model: Gemma 3 4B IT + QLoRA (agri-gemma-v1)"
echo "RAG: data/rag (1,410 documents)"
echo "------------------------------------------------------"

exec .venv/bin/uvicorn --app-dir src agrillm.inference.server:app --host 127.0.0.1 --port 8001
