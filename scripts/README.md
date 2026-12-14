# PDF processing on one or more GPUs

The P2 preset runs one Python process and one VLM endpoint per GPU. Each process owns a layout detector, a document thread pool, a shared crop pool and a PDF render process pool. A worker requests another PDF when a document slot opens. One PDF stays on one device, even if it has many pages. A single PDF therefore uses one GPU.

## Start PaddleOCR-VL-1.8

Use separate Python environments for vLLM and the parser. The benchmark used vLLM 0.34.0, PaddleOCR 3.8.0, PaddlePaddle GPU 3.2.1 and PP-DocLayoutV4. The parser environment needs the project core dependencies, HTTPX, PaddleOCR and a CUDA-compatible PaddlePaddle build. Use a trusted local model directory because the server enables remote model code.

Run the launcher in a separate Bash terminal on the GPU machine. Set the same device order for the launcher and parser. Ports start at 8118 and can be changed with `BASE_PORT`.

```bash
CUDA_VISIBLE_DEVICES=0,1 VLLM_PYTHON=/opt/vllm/bin/python \
  bash scripts/serve_paddle.sh /models/PaddleOCR-VL-1.8
```

Wait for HTTP 200 on each server's `/health` before starting the parser. Ctrl+C stops the launcher and its servers. With one GPU, set `CUDA_VISIBLE_DEVICES=0` for both commands.

## Run the parser

```bash
CUDA_VISIBLE_DEVICES=0 documind-pdf ./pdfs -o ./results \
  --p2 --endpoint http://127.0.0.1:8118/v1 --stats
```

Repeating `--endpoint` enables P2 automatically. Endpoints must serve the same model. The first endpoint maps to the first visible GPU. Without a visibility mask, mapping starts at GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0,1 documind-pdf ./pdfs -o ./results \
  --endpoint http://127.0.0.1:8118/v1 --endpoint http://127.0.0.1:8119/v1 \
  --stats --gpu-log ./results/gpu.csv
```

A single endpoint without `--p2` keeps the original in-process behavior. The CLI uses `VLM_BASE_URL` when no endpoint is supplied. With neither, the parser uses the native text layer.

| Per GPU | P2 | Original |
| --- | ---: | ---: |
| `--workers` | 8 | 1 |
| `--render-workers` | 2 | 0 |
| `--layout-batch` | 4 | 4 |
| `--crop-batch` | 32 | 16 |
| `--max-inflight-pages` | 16 | 16 |
| `--max-pending-crops` | 128 | 128 |
| `--batch-wait-ms` | 20 | 15 |
| Crop timeout (seconds) | 120 | 45 |
| Page timeout (seconds) | 300 | 120 |

The defaults target the Paddle detector profile. For single-pass profiles use `--workers 1`. Explicit CLI limits override the preset. The CLI keeps the existing asset, diagram and Markdown options. To measure parsing without asset export and diagram extraction, pass `--no-assets --no-diagrams`.

## Verify a run

`--stats` writes JSON timings to stderr. The last record includes totals and, in P2, per-device counts and timing distributions under `gpus`. Overall elapsed time includes worker startup, output writing and shutdown. Compare runs with the same input files and output options. Review IR warnings separately because a successful parse can contain fallback pages. Document errors are reported individually and cause a nonzero exit status.

`--gpu-log` requires local `nvidia-smi` and a new CSV path. It samples utilization, memory, power and temperature once a second, including worker initialization and shutdown. It does not query remote servers.
