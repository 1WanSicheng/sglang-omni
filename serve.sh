#!/usr/bin/env bash
# Use one dedicated GPU and a preloaded local Qwen3-VL-8B-Instruct snapshot.
set -euo pipefail
: "${GPU:?Set GPU to a single NVIDIA device index}"
: "${MODEL_PATH:?Set MODEL_PATH to the local model snapshot}"
: "${SERVER_PYTHON:?Set SERVER_PYTHON to an SGLang-enabled Python binary}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "A single numeric GPU index is required" >&2; exit 2; }
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$used" =~ ^[0-9]+$ && "$used" -le 16 ]] || { echo "GPU busy" >&2; exit 2; }
[[ -d "$MODEL_PATH" && $(find -L "$MODEL_PATH" -name 'model-*.safetensors' | wc -l) -eq 4 ]] || {
    echo "Expected four model shards" >&2
    exit 3
}
export CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=6 MAX_JOBS=6 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$PWD/cache"
export TRITON_CACHE_DIR="$PWD/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/torchinductor"
if [[ -n "${SGLANG_PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$SGLANG_PYTHONPATH"
fi
exec "$SERVER_PYTHON" -m sglang.launch_server \
    --model-path "$(realpath "$MODEL_PATH")" --served-model-name Qwen/Qwen3-VL-8B-Instruct \
    --host 127.0.0.1 --port 29643 --tp-size 1 --dtype bfloat16 \
    --attention-backend triton --mm-attention-backend sdpa --enable-multimodal \
    --tool-call-parser qwen --enable-priority-scheduling --sampling-backend pytorch \
    --context-length 16384 --chunked-prefill-size 8192 --mem-fraction-static 0.70 \
    --max-running-requests 32 --cuda-graph-max-bs-decode 16
