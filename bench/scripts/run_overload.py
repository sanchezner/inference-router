#!/usr/bin/env python3
"""Ramp offered load past capacity on mock workers, with shedding off and on."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import make_charts  # noqa: E402
from make_trace import load_spec  # noqa: E402
from run_experiment import (  # noqa: E402
    ROOT,
    build,
    checkpoint,
    go_version,
    measure_capacity,
    replay_once,
    summarize_cell,
)

N = 4
POLICY = "leastload"
LOADS = (0.50, 0.80, 1.00, 1.25, 1.50, 2.00)
MODES = {
    "shedding-off": {},
    "shedding-on": {"queue_budget": "200ms", "max_inflight_per_worker": 64},
}


def write_charts(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    make_charts.COLORS.update({"shedding-off": "#b85c38", "shedding-on": "#1f4e79"})
    charts = (
        ("ttft-p50", "TTFT p50 of completed requests (ms)", lambda m: m["ttft_ms"]["p50"]),
        ("ttft-p99", "TTFT p99 of completed requests (ms)", lambda m: m["ttft_ms"]["p99"]),
        ("goodput", "goodput (req/s meeting SLO)", lambda m: m["goodput"]),
        ("shed-rate", "shed rate (fraction of offered)", lambda m: m["shed_rate"]),
    )
    for name, label, pick in charts:
        series: dict[str, list[tuple[float, float]]] = {}
        for cell in result["summary"]:
            series.setdefault(cell["mode"], []).append((cell["load"], pick(cell["metrics"])["median"]))
        make_charts.chart(
            f"W6 N={N} {name} ({result['testbed']})", label, series, out_dir / f"{name}.svg"
        )


def run(args: argparse.Namespace) -> dict:
    spec = load_spec(ROOT / "bench" / "workloads" / "w6.json")
    loads = LOADS if not args.quick else (0.5, 2.0)
    seeds = spec["reporting_seeds"] if not args.quick else [11]
    warmup, window = (3.0, 10.0) if not args.quick else (1.0, 3.0)
    result = {
        "measurement": "overload",
        "testbed": "mock-uncalibrated",
        "go_version": go_version(),
        "python_version": sys.version.split()[0],
        "time_scale": 1.0,
        "tuning_seed": spec["tuning_seed"],
        "reporting_seeds": seeds,
        "methodology": {
            "arrival": "open-loop Poisson traces from make_trace.py, replayed by bench/replay",
            "capacity": "round-robin probe on the tuning seed; peak completions per second inside the window",
            "workers": N,
            "policy": POLICY,
            "loads": list(loads),
            "modes": MODES,
            "ramp": "each load level is a fresh fleet, so levels do not inherit each other's queues",
            "warmup_s": warmup,
            "window_s": window,
            "slo": spec["slo"],
            "tuned": "nothing; budget, cap and SLOs were fixed before the first run",
            "percentiles": "completed requests only; refused requests count in shed_rate",
            "mock": "DefaultConfig (queue cap 256 per worker, so 'off' still has that bound)",
        },
        "summary": [],
        "runs": [],
    }
    with tempfile.TemporaryDirectory(prefix="overload-") as tmp:
        work = Path(tmp)
        bins = build(work)
        cap = measure_capacity(bins, spec, N, spec["tuning_seed"], 1.0, work)
        result["capacity"] = cap
        print(f"capacity {cap['capacity_rps']:.2f} req/s", flush=True)
        for load in loads:
            rate = cap["capacity_rps"] * load
            for mode, extra in MODES.items():
                runs = []
                for seed in seeds:
                    print(f"load={load:.2f} {mode} seed={seed}", flush=True)
                    got = replay_once(
                        bins,
                        spec,
                        n=N,
                        policy=POLICY,
                        rate=rate,
                        seed=seed,
                        warmup=warmup,
                        window=window,
                        time_scale=1.0,
                        work=work,
                        router_extra=extra,
                    )
                    got["load"], got["mode"] = load, mode
                    runs.append(got)
                    result["runs"].append(got)
                result["summary"].append(
                    {"load": load, "mode": mode, "target_rate": rate, "metrics": summarize_cell(runs)}
                )
                checkpoint(args.out, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="tiny ramp for smoke-testing the harness")
    args = parser.parse_args()
    result = run(args)
    checkpoint(args.out, result)
    write_charts(result, args.out.with_suffix(""))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
