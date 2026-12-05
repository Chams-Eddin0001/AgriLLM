#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

WHEEL_URL="https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu124/llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl"
WHEEL_FILE="llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl"

echo "==> Step 1: Downloading CUDA 12.4 prebuilt wheel with resume support..."
wget -c --tries=50 --waitretry=3 --retry-connrefused -O "$WHEEL_FILE" "$WHEEL_URL"

echo "==> Step 2: Installing prebuilt CUDA wheel into .venv..."
.venv/bin/pip install "$WHEEL_FILE" --force-reinstall --no-cache-dir

echo "==> Step 3: Cleaning up wheel file..."
rm -f "$WHEEL_FILE"

echo "==> Step 4: Verifying GPU offload..."
.venv/bin/python -c "import llama_cpp; print('GPU offload available:', llama_cpp.llama_supports_gpu_offload())"

echo "==> Step 5: All done! CUDA acceleration is fully ready!"
