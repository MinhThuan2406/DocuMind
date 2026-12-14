#!/usr/bin/env bash
set -euo pipefail

model=${1:?Usage: serve_paddle.sh MODEL_DIRECTORY}
[[ -d "$model" ]] || { echo "Missing model directory: $model" >&2; exit 2; }
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES-0}"
(( ${#devices[@]} )) || { echo "No GPU selected" >&2; exit 2; }
port=${BASE_PORT:-8118}
pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

for device in "${devices[@]}"; do
    echo "GPU $device -> http://127.0.0.1:$port/v1"
    CUDA_VISIBLE_DEVICES="$device" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
        "${VLLM_PYTHON:-python}" -m vllm.entrypoints.openai.api_server \
        --model "$model" --served-model-name PaddlePaddle/PaddleOCR-VL-1.8 \
        --trust-remote-code --trust-request-mm-kwargs \
        --max-num-batched-tokens 16384 --no-enable-prefix-caching \
        --mm-processor-cache-gb 0 --host 127.0.0.1 --port "$port" \
        --max-model-len 16384 --gpu-memory-utilization 0.55 &
    pids+=("$!")
    ((port+=1))
done
wait -n
