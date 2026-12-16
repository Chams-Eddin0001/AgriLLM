#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

NVIDIA_BASE="$DIR/.venv/lib/python3.14/site-packages/nvidia"
if [ -d "$NVIDIA_BASE/cuda_runtime/lib" ]; then
  export LD_LIBRARY_PATH="$NVIDIA_BASE/cuda_runtime/lib:$NVIDIA_BASE/cublas/lib:$NVIDIA_BASE/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
fi

export PYTHONPATH=src
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export AGRILLM_BACKEND=${AGRILLM_BACKEND:-llm}
export AGRILLM_ADAPTER=${AGRILLM_ADAPTER:-checkpoints/llm/agri-gemma-v1}
export AGRILLM_RAG_DIR=${AGRILLM_RAG_DIR:-data/rag}
export AGRILLM_GPU_LAYERS=${AGRILLM_GPU_LAYERS:-0}
export AGRILLM_CTX_SIZE=${AGRILLM_CTX_SIZE:-3584}
if [ "${AGRILLM_GPU_LAYERS}" = "0" ]; then
  export CUDA_VISIBLE_DEVICES=""
fi

API_HOST="${AGRILLM_API_HOST:-127.0.0.1}"
API_PORT="${AGRILLM_API_PORT:-8001}"
WEB_PORT="${AGRILLM_WEB_PORT:-3000}"

cleanup() {
  echo ""
  echo "Stopping AgriLLM services..."
  [ -n "${API_PID:-}" ] && kill "$API_PID" 2>/dev/null || true
  [ -n "${WEB_PID:-}" ] && kill "$WEB_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting AgriLLM FastAPI backend on http://${API_HOST}:${API_PORT} ..."
.venv/bin/uvicorn --app-dir src agrillm.inference.server:app --host "$API_HOST" --port "$API_PORT" &
API_PID=$!

echo "Starting AgriLLM Next.js frontend on http://127.0.0.1:${WEB_PORT} ..."
cd "$DIR/web"
if [ -d ".next/BUILD_ID" ] || [ -f ".next/BUILD_ID" ]; then
  PORT="$WEB_PORT" npm run start &
else
  PORT="$WEB_PORT" npm run dev &
fi
WEB_PID=$!

wait "$API_PID" "$WEB_PID"
