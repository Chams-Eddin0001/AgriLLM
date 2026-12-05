#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

# CUDA runtime libraries from pip nvidia packages
NVIDIA_BASE="$DIR/.venv/lib/python3.14/site-packages/nvidia"
if [ -d "$NVIDIA_BASE/cuda_runtime/lib" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_BASE/cuda_runtime/lib:$NVIDIA_BASE/cublas/lib:$NVIDIA_BASE/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
  echo "🔧 CUDA libraries loaded from pip nvidia packages"
fi

export PYTHONPATH=src
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export AGRILLM_BACKEND=llm
export AGRILLM_ADAPTER=checkpoints/llm/agri-gemma-v1
export AGRILLM_RAG_DIR=data/rag
# MX450 (2GB VRAM) can't fit model + mmproj + KV cache for vision.
# Set AGRILLM_GPU_LAYERS>0 only if you have ≥4GB VRAM and don't need vision.
export AGRILLM_GPU_LAYERS=${AGRILLM_GPU_LAYERS:-0}
export AGRILLM_CTX_SIZE=${AGRILLM_CTX_SIZE:-3584}
if [ "${AGRILLM_GPU_LAYERS}" = "0" ]; then
  export CUDA_VISIBLE_DEVICES=""
fi

echo "🌿 Starting AgriLLM server on http://127.0.0.1:8001..."
echo "Model: Gemma 3 4B IT + QLoRA (agri-gemma-v1)"
echo "RAG: data/rag (1,410 documents)"
echo "------------------------------------------------------"

exec .venv/bin/uvicorn --app-dir src agrillm.inference.server:app --host 127.0.0.1 --port 8001
