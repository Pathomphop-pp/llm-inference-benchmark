# LLM Inference Benchmark: FP16 vs FP8 vs INT4 on a 16GB consumer GPU

How much speed, memory and cost does quantisation buy when serving an LLM with vLLM, and how much quality does it cost?

This repo serves one model in several precisions, load-tests each at increasing concurrency, scores quality on the same task, and reports the trade-off.

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX 5060 Ti 16GB (Blackwell, sm_120) |
| OS | Windows + WSL2 (Ubuntu) |
| Serving | vLLM 0.32.0, PyTorch 2.13 + CUDA 13.0 |
| Model | [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and its official AWQ / GPTQ-Int4 checkpoints |

The model is 3B, not 7–8B, because a 7B model in FP16 needs ~15GB for weights alone and would leave no room for KV cache on 16GB, so there would be no FP16 baseline to compare against.

## Configs

| name | what | checkpoint |
|---|---|---|
| `bf16` | baseline | `Qwen/Qwen2.5-3B-Instruct` |
| `fp8` | FP8 weights, quantised by vLLM on load | `Qwen/Qwen2.5-3B-Instruct` + `--quantization fp8` |
| `awq-int4` | 4-bit AWQ | `Qwen/Qwen2.5-3B-Instruct-AWQ` |
| `gptq-int4` | 4-bit GPTQ | `Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4` |

## What is measured

- **Throughput**: output tokens/s
- **Latency**: TTFT (time to first token) p50/p95, TPOT (time per output token)
- **Memory**: weight size and KV cache capacity (tokens), parsed from the vLLM server log. `nvidia-smi` is not used for this because vLLM reserves `--gpu-memory-utilization` of VRAM up front, so it reads the same for every config
- **Cost per 1M output tokens**: from measured average power draw × electricity price (default 4.5 THB/kWh); optionally also from the hourly price of a comparable cloud GPU (`--usd-per-hour`)
- **Quality**: GSM8K exact match via `lm-evaluation-harness`, run against the same vLLM server

Workload defaults: random prompts, 512 input / 256 output tokens, concurrency 1, 8, 32, 64, at least 50 prompts per level (4× concurrency when higher).

## Run

```bash
conda create -n llmbench python=3.12 -y && conda activate llmbench
pip install -r requirements.txt
vllm download-kernels           # prebuilt FlashInfer kernels; without it vLLM needs nvcc to JIT them

python bench.py --eval          # all configs, all concurrency levels, plus GSM8K
python report.py                # writes results/summary.md, throughput.png, ttft_p95.png
```

Useful flags: `--configs bf16 awq-int4`, `--concurrency 1 16`, `--input-len 2048 --output-len 128` (prefill-heavy), `--eval-limit 500`.
`report.py --usd-per-hour 0.4` adds a cloud-price cost column.

## Results

_Not run yet._ <!-- paste results/summary.md and the two charts here -->

## Findings

_To be written after the runs: which config to pick for which workload, and why._

## Caveats

- Consumer GPU on WSL2; absolute numbers will not match datacenter GPUs. The goal is the relative trade-off and the method.
- Random-token prompts measure the serving engine, not realistic prompt distributions.
- Electricity cost ignores the rest of the machine and the hardware's purchase price.

## Tests

```bash
python -m pytest tests
```
