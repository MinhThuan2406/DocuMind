#!/usr/bin/env bash
set -euo pipefail
gpus=${1:-2}
out=${2:-result}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
uv venv --allow-existing pp --python 3.12
uv venv --allow-existing vl --python 3.12
uv pip install --python vl/bin/python vllm==0.34.0 huggingface-hub
uv pip install --python pp/bin/python paddlepaddle-gpu==3.2.1 --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/
uv pip install --python pp/bin/python paddleocr==3.8.0 opencv-python-headless pdfplumber pypdfium2 lxml httpx pyyaml pydantic requests openpyxl python-pptx pillow
vl/bin/hf download PaddlePaddle/PaddleOCR-VL-1.8 --revision 104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5 --local-dir model
pp/bin/python -c 'from paddleocr import LayoutDetection; LayoutDetection(model_name="PP-DocLayoutV4")'
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
for ((i=0;i<gpus;i++)); do
    CUDA_VISIBLE_DEVICES=$i vl/bin/python -m vllm.entrypoints.openai.api_server \
        --model "$PWD/model" --served-model-name PaddlePaddle/PaddleOCR-VL-1.8 \
        --trust-remote-code --trust-request-mm-kwargs --max-num-batched-tokens 16384 \
        --no-enable-prefix-caching --mm-processor-cache-gb 0 --host 127.0.0.1 \
        --port $((8118+i)) --max-model-len 16384 --gpu-memory-utilization "${VLLM_MEMORY:-0.55}" >"server$i.log" 2>&1 &
    pids+=("$!")
done
for ((i=0;i<gpus;i++)); do
    until curl -fs "http://127.0.0.1:$((8118+i))/health"; do
        kill -0 "${pids[i]}"
        sleep 3
    done
done
if [[ "$out" == result ]]; then mkdir -p result && touch result/retry.pending; fi
pp/bin/python -u -m scripts.bench.run input "$out" --gpus "$gpus" --profile "${BENCH_PROFILE:-base}"
if [[ "$out" == result ]]; then pp/bin/python -u -m scripts.bench.retry_timeouts .; fi
