import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import cost_per_1m_tokens, load_runs, summarise, to_markdown


def test_cost_per_1m_tokens():
    # 1000 tok/s = 3.6M tok/h, so 36 THB/h -> 10 THB per 1M tokens
    assert abs(cost_per_1m_tokens(36, 1000) - 10) < 1e-9


def test_summarise_and_markdown(tmp_path):
    run = {"output_throughput": 500.0, "max_concurrency": 8, "median_ttft_ms": 40.0,
           "p95_ttft_ms": 90.0, "median_tpot_ms": 12.0,
           "meta": {"config": "awq", "weights_gib": 2.1, "kv_cache_tokens": 300000, "avg_power_w": 200.0}}
    (tmp_path / "awq_c8.json").write_text(json.dumps(run))
    (tmp_path / "quality_awq.json").write_text(json.dumps({"config": "awq", "scores": {"gsm8k": 0.6}}))

    rows = summarise(load_runs(tmp_path), thb_per_kwh=4.5, usd_per_hour=None)
    assert len(rows) == 1  # quality file is not a bench run
    r = rows[0]
    assert r["kv_tokens"] == 300000
    # 0.2 kW * 4.5 THB = 0.9 THB/h at 500 tok/s = 1.8M tok/h -> 0.5 THB / 1M
    assert abs(r["thb_1m"] - 0.5) < 1e-9

    md = to_markdown(rows, {"awq": {"gsm8k": 0.6}})
    assert "| awq | 8 | 500 | 40 | 90 | 12.0 | 2.10 | 300,000 | 200 | 0.50 |" in md
    assert "USD" not in md
    assert "| awq | gsm8k | 0.600 |" in md
