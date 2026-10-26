"""Aggregate results/raw/*.json into results/summary.md and charts."""
import argparse
import json
from pathlib import Path


def cost_per_1m_tokens(cost_per_hour, tokens_per_s):
    return cost_per_hour / (tokens_per_s * 3600) * 1_000_000


def load_runs(raw_dir):
    runs = []
    for f in sorted(Path(raw_dir).glob("*.json")):
        r = json.loads(f.read_text())
        if "output_throughput" in r:  # skip non-bench files
            runs.append(r)
    return runs


def summarise(runs, thb_per_kwh, usd_per_hour):
    rows = []
    for r in runs:
        meta = r["meta"]
        tok_s = r["output_throughput"]
        watts = meta["avg_power_w"]
        rows.append({
            "config": meta["config"],
            "concurrency": r["max_concurrency"],
            "tok_s": tok_s,
            "ttft_p50": r["median_ttft_ms"],
            "ttft_p95": r["p95_ttft_ms"],
            "tpot_p50": r["median_tpot_ms"],
            "weights_gib": meta["weights_gib"],
            "kv_tokens": meta["kv_cache_tokens"],
            "watts": watts,
            "thb_1m": cost_per_1m_tokens(watts / 1000 * thb_per_kwh, tok_s),
            "usd_1m": cost_per_1m_tokens(usd_per_hour, tok_s) if usd_per_hour else None,
        })
    return sorted(rows, key=lambda x: (x["config"], x["concurrency"]))


def to_markdown(rows, quality):
    usd = any(r["usd_1m"] is not None for r in rows)
    head = ["config", "conc", "out tok/s", "TTFT p50 ms", "TTFT p95 ms", "TPOT p50 ms",
            "weights GiB", "KV cache tok", "W", "THB / 1M tok"] + (["USD / 1M tok"] if usd else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["config"], r["concurrency"], f'{r["tok_s"]:.0f}', f'{r["ttft_p50"]:.0f}',
                 f'{r["ttft_p95"]:.0f}', f'{r["tpot_p50"]:.1f}', f'{r["weights_gib"]:.2f}', f'{r["kv_tokens"]:,}',
                 f'{r["watts"]:.0f}', f'{r["thb_1m"]:.2f}'] + ([f'{r["usd_1m"]:.3f}'] if usd else [])
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    if quality:
        lines += ["", "| config | task | score |", "|---|---|---|"]
        lines += [f"| {c} | {t} | {s:.3f} |" for c, ts in sorted(quality.items()) for t, s in ts.items()]
    return "\n".join(lines) + "\n"


def plot(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, label, fname in [("tok_s", "output tokens/s", "throughput.png"),
                              ("ttft_p95", "TTFT p95 (ms)", "ttft_p95.png")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for cfg in sorted({r["config"] for r in rows}):
            pts = [r for r in rows if r["config"] == cfg]
            ax.plot([p["concurrency"] for p in pts], [p[key] for p in pts], marker="o", label=cfg)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("concurrent requests")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / fname, dpi=150)
        plt.close(fig)


def load_quality(raw_dir):
    out = {}
    for f in Path(raw_dir).glob("quality_*.json"):
        q = json.loads(f.read_text())
        out[q["config"]] = q["scores"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="results/raw")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--thb-per-kwh", type=float, default=4.5)
    ap.add_argument("--usd-per-hour", type=float, default=None,
                    help="optional: rental price of a comparable cloud GPU")
    a = ap.parse_args()
    rows = summarise(load_runs(a.raw_dir), a.thb_per_kwh, a.usd_per_hour)
    if not rows:
        raise SystemExit(f"no bench results in {a.raw_dir}")
    Path(a.out_dir, "summary.md").write_text(to_markdown(rows, load_quality(a.raw_dir)))
    plot(rows, a.out_dir)
    print(Path(a.out_dir, "summary.md").read_text())
