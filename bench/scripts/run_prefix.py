#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from make_trace import load_spec, make_trace, write_trace  # noqa: E402
from run_experiment import build, go_version, median_spread, start_listener  # noqa: E402

WORKLOADS = ("w3-k1", "w3-k4", "w3-k16", "w4", "w5")
POLICIES = ("roundrobin", "leastload", "consistenthash", "prefixaware")
LOADS = (0.40, 0.70, 0.95, 1.10)
SLACKS = (0.0, 1.0, 4.0, 16.0)
CHUNKS = (32, 64, 128, 256)
TUNE_LOAD = 0.70
TUNE_NAME = "W3-K4"
BASE_CHUNK = 64
WORKERS = 4

RULE = (
    "On W3-K4, tuning seed 1, load 0.70, N=4: sweep affinity_slack at "
    "chunk_chars 64 and pick the lowest TTFT p50, then higher cache-hit rate, "
    "then lower imbalance. Sweep chunk_chars at that slack and drop any chunk "
    "whose W4 prediction recall is below 1 when another candidate is 1, then "
    "drop any chunk with prediction precision under 0.5 when another candidate "
    "is at least 0.5, then apply the same score. Report other seeds at the "
    "chosen pair. The two sweeps are sequential, not a full factorial."
)


def checkpoint(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


def run_key(run: dict) -> tuple:
    return (
        run["phase"],
        run["workload"],
        run["workers"],
        run["policy"],
        run["load"],
        run["seed"],
        run["affinity_slack"],
        run["chunk_chars"],
        run["cache_blocks"],
    )


class Fleet:
    def __init__(
        self,
        bins: dict[str, Path],
        n: int,
        policy: str,
        time_scale: float,
        seed: int,
        work: Path,
        cache_blocks: int,
        chunk_chars: int,
        affinity_slack: float,
    ):
        self.bins = bins
        self.n = n
        self.policy = policy
        self.time_scale = time_scale
        self.seed = seed
        self.work = work
        self.cache_blocks = cache_blocks
        self.chunk_chars = chunk_chars
        self.affinity_slack = affinity_slack
        self.procs: list[subprocess.Popen] = []
        self.logs: list = []
        self._cfg_path = ""

    def start(self) -> str:
        worker_urls = []
        for i in range(self.n):
            log_path = self.work / f"mock-{self.seed}-{i}-{time.time_ns()}.log"
            proc, url, log = start_listener(
                [
                    str(self.bins["mockworker"]),
                    "-addr",
                    "127.0.0.1:0",
                    "-time-scale",
                    str(self.time_scale),
                    "-seed",
                    str(self.seed + i),
                    "-cache-blocks",
                    str(self.cache_blocks),
                ],
                log_path,
            )
            self.procs.append(proc)
            self.logs.append(log)
            worker_urls.append(url)
        cfg = {
            "workers": [{"id": f"w{i}", "url": url} for i, url in enumerate(worker_urls)],
            "timeouts": {"connect": "1s", "time_to_first_byte": "60s", "idle": "60s"},
            "health": {
                "interval": "1h",
                "failures_to_eject": 3,
                "successes_to_reinstate": 2,
                "backoff": "5s",
            },
            "stats": {"interval": "50ms"},
            "policy": self.policy,
            "max_retries": 1,
            "prefix": {
                "chunk_chars": self.chunk_chars,
                "min_match": 1,
                "affinity_slack": self.affinity_slack,
                "max_nodes": 8192,
                "ttl": "10m",
                "hash_chars": 256,
            },
        }
        fd, self._cfg_path = tempfile.mkstemp(prefix="router-", suffix=".json")
        os.close(fd)
        Path(self._cfg_path).write_text(json.dumps(cfg))
        log_path = self.work / f"router-{self.seed}-{time.time_ns()}.log"
        proc, url, log = start_listener(
            [str(self.bins["router"]), "-config", self._cfg_path, "-addr", "127.0.0.1:0"],
            log_path,
        )
        self.procs.append(proc)
        self.logs.append(log)
        return url

    def stop(self) -> None:
        for proc in reversed(self.procs):
            proc.terminate()
        deadline = time.time() + 5
        for proc in self.procs:
            remaining = max(0.1, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        self.procs.clear()
        for log in self.logs:
            log.close()
        self.logs.clear()
        if self._cfg_path:
            Path(self._cfg_path).unlink(missing_ok=True)
            self._cfg_path = ""


def replay_once(
    bins: dict[str, Path],
    spec: dict,
    *,
    n: int,
    policy: str,
    rate: float,
    seed: int,
    warmup: float,
    window: float,
    time_scale: float,
    work: Path,
    chunk_chars: int,
    affinity_slack: float,
) -> dict:
    duration = warmup + window
    trace_path = work / f"{spec['name']}-{seed}-{rate:.4f}.jsonl"
    write_trace(trace_path, make_trace(spec, seed, rate, duration))
    out_path = work / "replay.json"
    fleet = Fleet(
        bins,
        n,
        policy,
        time_scale,
        seed,
        work,
        int(spec["cache_blocks"]),
        chunk_chars,
        affinity_slack,
    )
    try:
        url = fleet.start()
        subprocess.check_call(
            [
                str(bins["replay"]),
                "-trace",
                str(trace_path),
                "-url",
                url + "/v1/completions",
                "-out",
                str(out_path),
                "-warmup",
                f"{warmup}s",
                "-window",
                f"{window}s",
                "-ttft-slo-ms",
                str(spec["slo"]["ttft_ms"]),
                "-e2e-slo-ms",
                str(spec["slo"]["e2e_ms"]),
                "-drain",
                "60s",
                "-workers",
                str(n),
            ],
            cwd=ROOT,
        )
    finally:
        fleet.stop()
    result = json.loads(out_path.read_text())
    if result["requests"] == 0:
        raise RuntimeError(f"empty measurement window for {spec['name']} {policy}")
    if policy == "prefixaware" and result["completed"] > 0 and not result["prediction"]["scored"]:
        raise RuntimeError(f"{spec['name']} prefixaware completed requests without X-Prefix-Chunks")
    result["target_rate"] = rate
    result["seed"] = seed
    result["policy"] = policy
    result["workers"] = n
    result["workload"] = spec["name"]
    result["chunk_chars"] = chunk_chars
    result["affinity_slack"] = affinity_slack
    result["cache_blocks"] = int(spec["cache_blocks"])
    return result


def measure_capacity(bins, spec, n, seed, time_scale, work, warmup, window) -> dict:
    rate = 2.0 * n
    peak_finish = 0.0
    probes = []
    for _ in range(16):
        got = replay_once(
            bins,
            spec,
            n=n,
            policy="roundrobin",
            rate=rate,
            seed=seed,
            warmup=warmup,
            window=window,
            time_scale=time_scale,
            work=work,
            chunk_chars=BASE_CHUNK,
            affinity_slack=0,
        )
        probes.append(
            {
                "rate": rate,
                "success_rate": got["success_rate"],
                "completed_per_s": got["completed_per_s"],
                "finish_per_s": got["finish_per_s"],
                "offered_per_s": got["offered_per_s"],
                "ttft_p99_ms": got["ttft_ms"]["p99"],
                "cache_hit_rate": got["cache_hit_rate"],
            }
        )
        finish = got["finish_per_s"]
        plateau = peak_finish > 0 and finish < peak_finish * 1.08
        peak_finish = max(peak_finish, finish)
        print(f"  probe rate={rate:.2f} finish={finish:.2f}", flush=True)
        if plateau:
            break
        rate *= 1.4
    else:
        raise RuntimeError(f"capacity still climbing for {spec['name']}: {probes}")
    if peak_finish <= 0:
        raise RuntimeError(f"capacity probe failed for {spec['name']}: {probes}")
    return {"capacity_rps": peak_finish, "probes": probes, "policy": "roundrobin", "seed": seed}


def summarize_cell(runs: list[dict]) -> dict:
    keys = (
        "success_rate",
        "error_rate",
        "shed_rate",
        "goodput",
        "completed_per_s",
        "finish_per_s",
        "imbalance_cv",
        "cache_hit_rate",
        "max_lag_ms",
    )
    out = {key: median_spread([float(run[key]) for run in runs]) for key in keys}
    for metric in ("ttft_ms", "itl_ms", "e2e_ms"):
        out[metric] = {
            pct: median_spread([float(run[metric][pct]) for run in runs]) for pct in ("p50", "p95", "p99")
        }
    scored = [run for run in runs if run.get("prediction", {}).get("scored")]
    if scored:
        out["prediction_precision"] = median_spread([float(run["prediction"]["precision"]) for run in scored])
        out["prediction_recall"] = median_spread([float(run["prediction"]["recall"]) for run in scored])
        out["prediction_tp"] = median_spread([float(run["prediction"]["tp"]) for run in scored])
        out["prediction_fp"] = median_spread([float(run["prediction"]["fp"]) for run in scored])
        out["prediction_fn"] = median_spread([float(run["prediction"]["fn"]) for run in scored])
    return out


def better(run: dict) -> tuple:
    ttft = float(run["ttft_ms"]["p50"])
    if run["completed"] <= 0:
        ttft = float("inf")
    return (ttft, -float(run["cache_hit_rate"]), float(run["imbalance_cv"]))


def choose_slack(runs: list[dict]) -> float:
    return float(min(runs, key=better)["affinity_slack"])


def choose_chunk(runs: list[dict], w4_runs: list[dict]) -> int:
    recall = {
        int(run["chunk_chars"]): float(run.get("prediction", {}).get("recall", 0))
        for run in w4_runs
    }
    pool = runs
    if any(value >= 1 for value in recall.values()):
        kept = [run for run in pool if recall.get(int(run["chunk_chars"]), 0) >= 1]
        pool = kept or pool
    precise = [run for run in pool if float(run.get("prediction", {}).get("precision", 0)) >= 0.5]
    pool = precise or pool
    return int(min(pool, key=better)["chunk_chars"])


def rebuild_summary(result: dict) -> None:
    groups: dict[tuple, list[dict]] = {}
    for run in result["runs"]:
        groups.setdefault(
            (
                run["phase"],
                run["workload"],
                run["workers"],
                run["policy"],
                run["load"],
                run["affinity_slack"],
                run["chunk_chars"],
                run["cache_blocks"],
            ),
            [],
        ).append(run)
    summary = []
    for key, runs in groups.items():
        phase, workload, n, policy, load, slack, chunk, cache = key
        summary.append(
            {
                "phase": phase,
                "workload": workload,
                "workers": n,
                "policy": policy,
                "load": load,
                "affinity_slack": slack,
                "chunk_chars": chunk,
                "cache_blocks": cache,
                "target_rate": runs[0]["target_rate"],
                "metrics": summarize_cell(runs),
            }
        )
    result["summary"] = summary


def metric(cell: dict, *path: str) -> float:
    node = cell["metrics"]
    for part in path:
        node = node[part]
    return float(node)


def add_comparisons(result: dict) -> None:
    grouped: dict[tuple, list[dict]] = {}
    for cell in result["summary"]:
        if cell["phase"] != "comparison":
            continue
        grouped.setdefault((cell["workload"], cell["load"]), []).append(cell)
    rows = []
    for (workload, load), cells in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        by_policy = {cell["policy"]: cell for cell in cells}
        if "prefixaware" not in by_policy or len(by_policy) < 2:
            continue
        pre = by_policy["prefixaware"]
        others = [cell for name, cell in by_policy.items() if name != "prefixaware"]
        best_ttft = min(others, key=lambda cell: metric(cell, "ttft_ms", "p50", "median"))
        best_hit = max(others, key=lambda cell: metric(cell, "cache_hit_rate", "median"))
        row = {
            "workload": workload,
            "load": load,
            "prefixaware_ttft_p50_ms": metric(pre, "ttft_ms", "p50", "median"),
            "prefixaware_ttft_p99_ms": metric(pre, "ttft_ms", "p99", "median"),
            "prefixaware_cache_hit_rate": metric(pre, "cache_hit_rate", "median"),
            "prefixaware_imbalance_cv": metric(pre, "imbalance_cv", "median"),
            "best_other_policy_ttft_p50": best_ttft["policy"],
            "best_other_ttft_p50_ms": metric(best_ttft, "ttft_ms", "p50", "median"),
            "best_other_policy_cache_hit": best_hit["policy"],
            "best_other_cache_hit_rate": metric(best_hit, "cache_hit_rate", "median"),
        }
        if "consistenthash" in by_policy:
            hashed = by_policy["consistenthash"]
            row["consistenthash_ttft_p50_ms"] = metric(hashed, "ttft_ms", "p50", "median")
            row["consistenthash_cache_hit_rate"] = metric(hashed, "cache_hit_rate", "median")
            row["consistenthash_imbalance_cv"] = metric(hashed, "imbalance_cv", "median")
        if "leastload" in by_policy:
            least = by_policy["leastload"]
            row["leastload_ttft_p50_ms"] = metric(least, "ttft_ms", "p50", "median")
            row["leastload_ttft_p50_min"] = metric(least, "ttft_ms", "p50", "min")
            row["leastload_ttft_p50_max"] = metric(least, "ttft_ms", "p50", "max")
            row["prefixaware_ttft_p50_min"] = metric(pre, "ttft_ms", "p50", "min")
            row["prefixaware_ttft_p50_max"] = metric(pre, "ttft_ms", "p50", "max")
            overlap = row["prefixaware_ttft_p50_min"] <= row["leastload_ttft_p50_max"] and row[
                "leastload_ttft_p50_min"
            ] <= row["prefixaware_ttft_p50_max"]
            row["ttft_p50_overlaps_leastload"] = overlap
        if "prediction_precision" in pre["metrics"]:
            row["prediction_precision"] = metric(pre, "prediction_precision", "median")
            row["prediction_recall"] = metric(pre, "prediction_recall", "median")
        rows.append(row)
    result["comparisons"] = rows


def run_logged(done, args, result, spec, cap, **kwargs) -> dict:
    key = (
        kwargs["phase"],
        spec["name"],
        WORKERS,
        kwargs["policy"],
        kwargs["load"],
        kwargs["seed"],
        kwargs["affinity_slack"],
        kwargs["chunk_chars"],
        int(spec["cache_blocks"]),
    )
    if key in done:
        print(f"{kwargs['phase']} {spec['name']} {kwargs['policy']} (resume)", flush=True)
        return done[key]
    rate = cap["capacity_rps"] * kwargs["load"]
    print(
        f"{kwargs['phase']} {spec['name']} policy={kwargs['policy']} load={kwargs['load']:.2f} "
        f"seed={kwargs['seed']} slack={kwargs['affinity_slack']} chunk={kwargs['chunk_chars']} "
        f"rate={rate:.2f}",
        flush=True,
    )
    started = time.time()
    got = replay_once(
        kwargs["bins"],
        spec,
        n=WORKERS,
        policy=kwargs["policy"],
        rate=rate,
        seed=kwargs["seed"],
        warmup=kwargs["warmup"],
        window=kwargs["window"],
        time_scale=args.time_scale,
        work=kwargs["work"],
        chunk_chars=kwargs["chunk_chars"],
        affinity_slack=kwargs["affinity_slack"],
    )
    got["phase"] = kwargs["phase"]
    got["load"] = kwargs["load"]
    got["capacity_rps"] = cap["capacity_rps"]
    result["runs"].append(got)
    done[key] = got
    checkpoint(args.out, result)
    print(
        f"  {time.time() - started:.1f}s hit={got['cache_hit_rate']:.3f} "
        f"ttft_p50={got['ttft_ms']['p50']:.1f} cv={got['imbalance_cv']:.3f} "
        f"precision={got['prediction']['precision']:.3f}",
        flush=True,
    )
    return got


def run_sweep(args: argparse.Namespace) -> dict:
    names = ("w3-k4", "w5") if args.quick else WORKLOADS
    policies = ("roundrobin", "prefixaware") if args.quick else POLICIES
    loads = (TUNE_LOAD,) if args.quick else LOADS
    slacks = (0.0, 4.0) if args.quick else SLACKS
    chunks = (64, 32) if args.quick else CHUNKS
    sweep_names = ("w3-k4",) if args.quick else ("w3-k1", "w3-k4", "w3-k16", "w4")
    warmup = 1.0 if args.quick else 2.0
    window = 2.0 if args.quick else 5.0
    specs = {name: load_spec(ROOT / "bench" / "workloads" / f"{name}.json") for name in WORKLOADS}
    reporting = [11] if args.quick else specs["w3-k4"]["reporting_seeds"]
    result = {
        "measurement": "prefix",
        "testbed": "mock-uncalibrated",
        "go_version": go_version(),
        "python_version": sys.version.split()[0],
        "time_scale": args.time_scale,
        "tuning_seed": 1,
        "reporting_seeds": reporting,
        "methodology": {
            "arrival": "open-loop Poisson traces from make_trace.py, replayed by bench/replay",
            "client": "temporary bench/replay; switch to the engine loadgen when it exists",
            "capacity": "round-robin probe; peak finish_per_s, stopping at the first throughput plateau",
            "loads": list(loads),
            "policies": list(policies),
            "workers": [WORKERS],
            "warmup_s": warmup,
            "window_s": window,
            "slacks": list(slacks),
            "chunks": list(chunks),
            "slack_sweep_chunk_chars": BASE_CHUNK,
            "selection_rule": RULE,
            "repetitions": "tuning seed 1 picks slack and chunk; one run per reporting seed; summary is median and min/max",
            "slo_source": "defined in bench/workloads/w3-*.json, w4.json, and w5.json before the sweep",
            "latency_origin": "intended arrival time, so client lag counts as latency",
            "cache": "cache_blocks comes from the workload spec. W3 uses 16 blocks so sixteen 4-block prefixes do not all fit; W4 uses 96 so a worker can keep the sessions pinned to it; W5 uses 16 and should not hit",
            "prediction": "precision and recall are request-level, scored only on completed requests inside the measurement window, from X-Prefix-Chunks and cached_tokens. A positive prediction is a true positive when cached_tokens > 0",
            "mock": "DefaultConfig except cache_blocks; stats.interval 50ms; health.interval 1h; time scale 1 so router overhead is not compressed",
            "note": "mock-uncalibrated; these numbers describe the simulator, not real engine latency. N=4 is the fleet. Real workers stay gated on the engine.",
        },
        "capacity": [],
        "runs": [],
        "summary": [],
        "comparisons": [],
    }
    if args.resume and args.out.exists():
        loaded = json.loads(args.out.read_text())
        if loaded.get("methodology") == result["methodology"]:
            result = loaded
            result["summary"] = []
            result["comparisons"] = []
    done_caps = {c["workload"]: c for c in result["capacity"]}
    done = {run_key(run): run for run in result["runs"]}
    with tempfile.TemporaryDirectory(prefix="prefix-") as tmp:
        tmp_path = Path(tmp)
        bins = build(tmp_path)
        caps = {}
        for name in names:
            spec = specs[name]
            if spec["name"] in done_caps:
                cap = done_caps[spec["name"]]
                print(f"capacity {name} (resume {cap['capacity_rps']:.2f} req/s)", flush=True)
            else:
                print(f"capacity {name}", flush=True)
                cap = measure_capacity(
                    bins, spec, WORKERS, reporting[0], args.time_scale, tmp_path, warmup, window
                )
                cap["workload"] = spec["name"]
                cap["workers"] = WORKERS
                cap["cache_blocks"] = int(spec["cache_blocks"])
                result["capacity"].append(cap)
                checkpoint(args.out, result)
                print(f"  capacity {cap['capacity_rps']:.2f} req/s", flush=True)
            caps[spec["name"]] = cap

        common = {
            "bins": bins,
            "work": tmp_path,
            "warmup": warmup,
            "window": window,
        }
        for name in sweep_names:
            spec = specs[name]
            for slack in slacks:
                run_logged(
                    done,
                    args,
                    result,
                    spec,
                    caps[spec["name"]],
                    phase="slack",
                    policy="prefixaware",
                    load=TUNE_LOAD,
                    seed=1,
                    affinity_slack=slack,
                    chunk_chars=BASE_CHUNK,
                    **common,
                )
        slack_runs = [
            run
            for run in result["runs"]
            if run["phase"] == "slack" and run["workload"] == TUNE_NAME and run["chunk_chars"] == BASE_CHUNK
        ]
        if len({run["affinity_slack"] for run in slack_runs}) < len(slacks):
            raise RuntimeError("slack sweep did not cover every candidate")
        slack = choose_slack(slack_runs)
        result["chosen_slack"] = slack
        print(f"chosen affinity_slack={slack}", flush=True)
        checkpoint(args.out, result)

        for name in sweep_names:
            spec = specs[name]
            for chunk in chunks:
                run_logged(
                    done,
                    args,
                    result,
                    spec,
                    caps[spec["name"]],
                    phase="chunk",
                    policy="prefixaware",
                    load=TUNE_LOAD,
                    seed=1,
                    affinity_slack=slack,
                    chunk_chars=chunk,
                    **common,
                )
        chunk_runs = [
            run
            for run in result["runs"]
            if run["phase"] == "chunk" and run["workload"] == TUNE_NAME and run["affinity_slack"] == slack
        ]
        if len({run["chunk_chars"] for run in chunk_runs}) < len(chunks):
            raise RuntimeError("chunk sweep did not cover every candidate")
        w4_chunk_runs = [
            run
            for run in result["runs"]
            if run["phase"] == "chunk" and run["workload"] == "W4" and run["affinity_slack"] == slack
        ]
        if not args.quick and len({run["chunk_chars"] for run in w4_chunk_runs}) < len(chunks):
            raise RuntimeError("W4 chunk sweep did not cover every candidate")
        chunk = choose_chunk(chunk_runs, w4_chunk_runs)
        result["chosen_chunk_chars"] = chunk
        result["chosen_affinity_slack"] = slack
        print(f"chosen chunk_chars={chunk} affinity_slack={slack}", flush=True)
        checkpoint(args.out, result)

        for name in names:
            spec = specs[name]
            cap = caps[spec["name"]]
            for load in loads:
                for policy in policies:
                    for seed in reporting:
                        run_logged(
                            done,
                            args,
                            result,
                            spec,
                            cap,
                            phase="comparison",
                            policy=policy,
                            load=load,
                            seed=seed,
                            affinity_slack=slack,
                            chunk_chars=chunk,
                            **common,
                        )
    rebuild_summary(result)
    add_comparisons(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results" / "2026-12-22-prefix.json")
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--quick", action="store_true", help="tiny sweep for smoke-testing the harness")
    parser.add_argument("--resume", action="store_true", help="continue a checkpointed result file")
    args = parser.parse_args()
    if args.time_scale != 1.0:
        parser.error("this measurement stays at time scale 1")
    result = run_sweep(args)
    checkpoint(args.out, result)
    charts = subprocess.run(
        [sys.executable, str(SCRIPTS / "make_prefix_charts.py"), "--in", str(args.out)],
        cwd=ROOT,
    )
    if charts.returncode != 0:
        return charts.returncode
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
