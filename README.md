# LLM Inference Benchmark: FP16 vs FP8 vs INT4 on a 16GB consumer GPU

How much speed, memory and cost does quantisation buy when serving an LLM with vLLM, and how much quality does it cost?

This repo serves one model in several precisions, load-tests each at increasing concurrency, scores quality on the same task, and reports the trade-off.

## TL;DR

On an RTX 5060 Ti 16GB, serving Qwen2.5-3B-Instruct with vLLM:

- **One user at a time: INT4 wins.** 2.4× the tokens/s of BF16, because decoding one request is limited by how fast weights are read from memory, and INT4 weights are 3× smaller.
- **Many users at once: FP8 wins.** At 64 concurrent requests FP8 does 3,193 tok/s (1.5× BF16) while INT4 drops to 1.2×. FP8 runs on the GPU's FP8 tensor cores; INT4 is unpacked back to FP16 before the matmul, which stops paying off once the GPU is compute-bound.
- **Quality: FP8 is almost free, INT4 is not.** GSM8K 67.6% (BF16) → 64.4% (FP8, within noise) → 60.8% (AWQ) / 58.0% (GPTQ).
- **Cost: FP8 halves electricity per token** at high load (0.04 vs 0.08 THB per 1M output tokens).

![throughput](results/throughput.png)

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

Run on 2026-10-27, 512 input / 256 output tokens, all configs on the same machine back to back.

### At a glance

| config | weights | KV cache | tok/s, 1 user | tok/s, 32 users | tok/s, 64 users | TTFT p95, 32 users | GSM8K | THB / 1M tok, 64 users |
|---|---|---|---|---|---|---|---|---|
| bf16 | 5.79 GiB | 201k tok | 61 | 1,343 | 2,090 | 1,340 ms | 67.6% | 0.08 |
| fp8 | 3.23 GiB | 279k tok | 100 (1.6×) | **2,147 (1.6×)** | **3,193 (1.5×)** | **749 ms** | 64.4% | **0.04** |
| awq-int4 | 1.95 GiB | 315k tok | **147 (2.4×)** | 1,982 (1.5×) | 2,375 (1.1×) | 1,449 ms | 60.8% | 0.06 |
| gptq-int4 | 1.94 GiB | 316k tok | **148 (2.4×)** | 2,039 (1.5×) | 2,453 (1.2×) | 1,382 ms | 58.0% | 0.06 |

Speed-ups are against bf16. GSM8K is 5-shot, flexible-extract, 250 questions (±3 points standard error), so FP8 vs BF16 is within noise; INT4 vs BF16 is not.

![TTFT p95](results/ttft_p95.png)

### Full results

Every concurrency level, from [`results/summary.md`](results/summary.md). Raw `vllm bench serve` output is in [`results/raw/`](results/raw/).

| config | conc | out tok/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | weights GiB | KV cache tok | W | THB / 1M tok |
|---|---|---|---|---|---|---|---|---|---|
| bf16 | 1 | 61 | 72 | 74 | 16.1 | 5.79 | 200,640 | 137 | 2.79 |
| bf16 | 8 | 423 | 57 | 177 | 16.8 | 5.79 | 200,640 | 102 | 0.30 |
| bf16 | 32 | 1343 | 599 | 1340 | 21.4 | 5.79 | 200,640 | 119 | 0.11 |
| bf16 | 64 | 2090 | 354 | 3046 | 23.7 | 5.79 | 200,640 | 135 | 0.08 |
| fp8 | 1 | 100 | 45 | 47 | 9.8 | 3.23 | 279,424 | 112 | 1.40 |
| fp8 | 8 | 682 | 34 | 135 | 10.3 | 3.23 | 279,424 | 86 | 0.16 |
| fp8 | 32 | 2147 | 335 | 749 | 13.8 | 3.23 | 279,424 | 94 | 0.05 |
| fp8 | 64 | 3193 | 255 | 1867 | 15.9 | 3.23 | 279,424 | 115 | 0.04 |
| awq-int4 | 1 | 147 | 78 | 80 | 6.5 | 1.95 | 315,264 | 119 | 1.02 |
| awq-int4 | 8 | 992 | 35 | 147 | 7.1 | 1.95 | 315,264 | 86 | 0.11 |
| awq-int4 | 32 | 1982 | 590 | 1449 | 13.7 | 1.95 | 315,264 | 102 | 0.06 |
| awq-int4 | 64 | 2375 | 367 | 3540 | 19.4 | 1.95 | 315,264 | 113 | 0.06 |
| gptq-int4 | 1 | 148 | 75 | 76 | 6.5 | 1.94 | 315,664 | 116 | 0.98 |
| gptq-int4 | 8 | 996 | 34 | 125 | 7.1 | 1.94 | 315,664 | 79 | 0.10 |
| gptq-int4 | 32 | 2039 | 606 | 1382 | 13.4 | 1.94 | 315,664 | 100 | 0.06 |
| gptq-int4 | 64 | 2453 | 353 | 3371 | 18.6 | 1.94 | 315,664 | 114 | 0.06 |

| config | GSM8K flexible-extract | GSM8K strict-match |
|---|---|---|
| bf16 | 0.676 | 0.120 |
| fp8 | 0.644 | 0.120 |
| awq-int4 | 0.608 | 0.116 |
| gptq-int4 | 0.580 | 0.112 |

Strict-match is low for every config because the instruct model does not end its answer in the exact `#### <number>` format; flexible-extract takes the last number and is the one to compare.

## Findings

> **Draft** — to be rewritten in my own words.

1. **Low concurrency is memory-bound, so smaller weights win.** At 1 request, TPOT tracks weight size almost linearly: 16.1 ms (5.8 GiB) → 9.8 ms (3.2 GiB) → 6.5 ms (1.9 GiB). Each decode step reads every weight once, so fewer bytes means faster steps.
2. **High concurrency becomes compute-bound, and then the kernel matters more than the bit-width.** vLLM serves FP8 with `CutlassFP8ScaledMMLinearKernel` (FP8 weights and activations on FP8 tensor cores) and INT4 with `MarlinLinearKernel` (INT4 weights unpacked to FP16, FP16 matmul). Once a batch is large enough, the matmul itself dominates: FP8 gets cheaper math, INT4 only got cheaper memory reads, plus unpacking work. INT4 TPOT climbs from 6.5 ms to ~19 ms between 1 and 64 requests; FP8 only from 9.8 to 15.9 ms.
3. **Smaller weights leave more room for KV cache** (201k → 279k → 315k tokens), but on this workload no config ran out of KV cache, so this did not change throughput yet. It would matter with longer contexts or more concurrent users.
4. **AWQ and GPTQ perform the same** because vLLM runs both through the same Marlin kernel; the only difference is the quantised weights, which shows up in quality (AWQ 2.8 points better on GSM8K, within noise).
5. **Recommendation for this GPU and model:** FP8 for a shared API with many users (best throughput, best tail latency, near-BF16 quality); INT4 for single-user or latency-sensitive local use, accepting a ~7–10 point drop on reasoning tasks.

## Caveats

- Consumer GPU on WSL2; absolute numbers will not match datacenter GPUs. The goal is the relative trade-off and the method.
- Random-token prompts measure the serving engine, not realistic prompt distributions.
- Electricity cost ignores the rest of the machine and the hardware's purchase price. Power at 1 request is high relative to its throughput because the GPU still boosts clocks for a single stream.
- All prompts of a run are sent at once and capped by `--max-concurrency`, so TTFT includes queueing. Compare TTFT across configs at the same concurrency, not across concurrency levels (p50 at 64 is lower than at 32 for every config because of how the burst drains).
- `--quantization fp8` is deprecated in vLLM 0.32 in favour of `fp8_per_tensor`; it maps to the same method, and the runs here used the old name.

## Tests

```bash
python -m pytest tests
```
