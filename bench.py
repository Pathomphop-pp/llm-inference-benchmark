"""Serve each config with vLLM, load-test it at several concurrency levels, optionally score quality.

Results land in results/raw/ as one JSON per (config, concurrency), plus quality_<config>.json.
"""
import argparse
import json
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

BASE = "Qwen/Qwen2.5-3B-Instruct"
CONFIGS = {
    "bf16": [BASE, "--dtype", "bfloat16"],
    "fp8": [BASE, "--quantization", "fp8"],  # weights quantised on load
    "awq-int4": [BASE + "-AWQ"],
    "gptq-int4": [BASE + "-GPTQ-Int4"],
}
PORT = 8000
RAW = Path("results/raw")


def gpu_power():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True)
    return float(out.strip().splitlines()[0])


def memory_from_log(name):
    # nvidia-smi only shows vLLM's up-front reservation, so read the real split from the server log
    log = (RAW / f"server_{name}.log").read_text()
    weights = re.search(r"Model loading took ([\d.]+) GiB", log)
    kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    return {"weights_gib": float(weights.group(1)), "kv_cache_tokens": int(kv.group(1).replace(",", ""))}


class GpuMonitor:
    """Samples power draw once per second while active."""

    def __init__(self):
        self.power = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.power.append(gpu_power())
            time.sleep(1)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def wait_healthy(proc, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}, see results/raw/*.log")
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=2)
            return
        except OSError:
            time.sleep(3)
    raise TimeoutError("vllm serve did not become healthy")


def serve(name, args, a):
    log = open(RAW / f"server_{name}.log", "w")
    cmd = ["vllm", "serve", *args, "--port", str(PORT), "--served-model-name", name,
           "--max-model-len", str(a.max_model_len), "--gpu-memory-utilization", str(a.gpu_mem_util)]
    print("$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def run_load(name, model_id, conc, mem, a):
    fname = f"{name}_c{conc}.json"
    cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", f"http://localhost:{PORT}",
           "--model", name, "--tokenizer", model_id,
           "--dataset-name", "random", "--random-input-len", str(a.input_len),
           "--random-output-len", str(a.output_len), "--ignore-eos",
           "--num-prompts", str(max(a.min_prompts, conc * 4)), "--max-concurrency", str(conc),
           "--percentile-metrics", "ttft,tpot,itl", "--metric-percentiles", "50,95,99",
           "--seed", "0", "--save-result", "--result-dir", str(RAW), "--result-filename", fname]
    with GpuMonitor() as mon:
        subprocess.run(cmd, check=True)
    path = RAW / fname
    r = json.loads(path.read_text())
    r["meta"] = {"config": name, **mem, "avg_power_w": statistics.mean(mon.power),
                 "input_len": a.input_len, "output_len": a.output_len}
    path.write_text(json.dumps(r, indent=2))


def run_quality(name, model_id, a):
    out_dir = RAW / f"lm_eval_{name}"
    subprocess.run([
        "lm_eval", "--model", "local-completions", "--tasks", a.eval_task, "--limit", str(a.eval_limit),
        "--model_args", f"model={name},base_url=http://localhost:{PORT}/v1/completions,"
                        f"tokenizer={model_id},num_concurrent=16,tokenized_requests=False",
        "--output_path", str(out_dir)], check=True)
    result = max(out_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    scores = json.loads(result.read_text())["results"][a.eval_task]
    # keys look like "exact_match,strict-match"; keep every filter, they differ a lot for chat models
    picked = {f"{a.eval_task} {k.split(',')[1]}": v for k, v in scores.items() if k.startswith("exact_match,")}
    (RAW / f"quality_{name}.json").write_text(json.dumps({"config": name, "scores": picked}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 32, 64])
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--min-prompts", type=int, default=50)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--eval", action="store_true", help="also score quality with lm-eval")
    ap.add_argument("--eval-task", default="gsm8k")
    ap.add_argument("--eval-limit", type=int, default=250)
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    for name in a.configs:
        args = CONFIGS[name]
        proc = serve(name, args, a)
        try:
            wait_healthy(proc)
            mem = memory_from_log(name)
            for conc in a.concurrency:
                run_load(name, args[0], conc, mem, a)
            if a.eval:
                run_quality(name, args[0], a)
        finally:
            proc.terminate()
            proc.wait(timeout=60)
