#!/usr/bin/env python3
"""Repeat the policy sweep on real engine workers and on the calibrated mock."""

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
from run_experiment import (  # noqa: E402
    LOADS,
    POLICIES,
    WORKLOADS,
    checkpoint,
    go_version,
    run_key,
    start_listener,
    summarize_cell,
    wait_ok,
)

REAL_MODEL = "HuggingFaceTB/SmolLM2-135M"
PAGES = 384
LAUNCH = SCRIPTS / "launch_workers.sh"


def wait_workers(urls: list[str]) -> None:
    for url in urls:
        wait_ok(url + "/health", timeout=90)


def launch_real(n: int, device: str) -> list[str]:
    env = os.environ.copy()
    env.setdefault("INFERENCE_ENGINE", str(ROOT.parent / "inference-engine"))
    env["PAGES"] = str(PAGES)
    env["MAX_BATCH"] = "8"
    env["DEVICE"] = device
    subprocess.check_call(["bash", str(LAUNCH), "stop"], cwd=ROOT, env=env)
    subprocess.check_call(["bash", str(LAUNCH), "start", str(n)], cwd=ROOT, env=env)
    urls = subprocess.check_output(["bash", str(LAUNCH), "urls"], cwd=ROOT, env=env, text=True).split()
    wait_workers(urls)
    return urls


def stop_real() -> None:
    env = os.environ.copy()
    subprocess.call(["bash", str(LAUNCH), "stop"], cwd=ROOT, env=env)


def build_bins(bin_dir: Path) -> dict[str, Path]:
    out = {
        "mockworker": bin_dir / "mockworker",
        "router": bin_dir / "router",
        "replay": bin_dir / "replay",
    }
    subprocess.check_call(["go", "build", "-o", str(out["mockworker"]), "./cmd/mockworker"], cwd=ROOT)
    subprocess.check_call(["go", "build", "-o", str(out["router"]), "./cmd/router"], cwd=ROOT)
    subprocess.check_call(["go", "build", "-o", str(out["replay"]), "./bench/replay"], cwd=ROOT)
    return out


class SweepFleet:
    def __init__(self, bins: dict[str, Path], urls: list[str], work: Path):
        self.bins = bins
        self.urls = urls
        self.work = work
        self.router_proc = None
        self.router_log = None
        self.router_url = ""
        self.cfg_path = ""
        self.mock_procs: list[subprocess.Popen] = []
        self.mock_logs: list = []

    def start_mocks(self, n: int, calibration: Path) -> None:
        self.urls = []
        for i in range(n):
            log_path = self.work / f"mock-{i}-{time.time_ns()}.log"
            proc, url, log = start_listener(
                [
                    str(self.bins["mockworker"]),
                    "-addr",
                    "127.0.0.1:0",
                    "-model",
                    REAL_MODEL,
                    "-blocks-total",
                    str(PAGES),
                    "-max-batch",
                    "8",
                    "-queue-cap",
                    "256",
                    "-calibration",
                    str(calibration),
                    "-seed",
                    str(1 + i),
                ],
                log_path,
            )
            self.mock_procs.append(proc)
            self.mock_logs.append(log)
            self.urls.append(url)

    def start_router(self, policy: str) -> None:
        self.stop_router()
        cfg = {
            "workers": [{"id": f"w{i}", "url": url} for i, url in enumerate(self.urls)],
            "timeouts": {"connect": "1s", "time_to_first_byte": "60s", "idle": "60s"},
            "health": {
                "interval": "1h",
                "failures_to_eject": 3,
                "successes_to_reinstate": 2,
                "backoff": "5s",
            },
            "stats": {"interval": "50ms"},
            "policy": policy,
            "max_retries": 1,
        }
        fd, self.cfg_path = tempfile.mkstemp(prefix="router-", suffix=".json")
        os.close(fd)
        Path(self.cfg_path).write_text(json.dumps(cfg))
        log_path = self.work / f"router-{policy}-{time.time_ns()}.log"
        proc, url, log = start_listener(
            [str(self.bins["router"]), "-config", self.cfg_path, "-addr", "127.0.0.1:0"],
            log_path,
        )
        self.router_proc = proc
        self.router_log = log
        self.router_url = url

    def stop_router(self) -> None:
        if self.router_proc is not None:
            self.router_proc.terminate()
            try:
                self.router_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.router_proc.kill()
                self.router_proc.wait(timeout=2)
            self.router_proc = None
        if self.router_log is not None:
            self.router_log.close()
            self.router_log = None
        if self.cfg_path:
            Path(self.cfg_path).unlink(missing_ok=True)
            self.cfg_path = ""

    def stop(self) -> None:
        self.stop_router()
        for proc in self.mock_procs:
            proc.terminate()
        for proc in self.mock_procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        self.mock_procs.clear()
        for log in self.mock_logs:
            log.close()
        self.mock_logs.clear()


def replay_once(
    bins: dict[str, Path],
    fleet: SweepFleet,
    spec: dict,
    *,
    n: int,
    policy: str,
    rate: float,
    seed: int,
    warmup: float,
    window: float,
    work: Path,
    drain: str = "90s",
) -> dict:
    duration = warmup + window
    spec = dict(spec)
    spec["model"] = REAL_MODEL
    trace_path = work / f"{spec['name']}-{seed}-{rate:.4f}.jsonl"
    write_trace(trace_path, make_trace(spec, seed, rate, duration))
    out_path = work / "replay.json"
    fleet.start_router(policy)
    subprocess.check_call(
        [
            str(bins["replay"]),
            "-trace",
            str(trace_path),
            "-url",
            fleet.router_url + "/v1/completions",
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
            drain,
            "-workers",
            str(n),
        ],
        cwd=ROOT,
    )
    result = json.loads(out_path.read_text())
    if result["requests"] == 0:
        raise RuntimeError(f"measurement window kept no requests for {spec['name']} seed={seed} rate={rate}")
    result["target_rate"] = rate
    result["seed"] = seed
    result["policy"] = policy
    result["workers"] = n
    result["workload"] = spec["name"]
    return result


def measure_capacity(
    bins, fleet, spec, n, seed, work, warmup, window, start_rate: float, drain: str, cpu: bool = False
) -> dict:
    rate = start_rate
    peak_finish = 0.0
    probes = []
    for _ in range(16):
        got = replay_once(
            bins,
            fleet,
            spec,
            n=n,
            policy="roundrobin",
            rate=rate,
            seed=seed,
            warmup=warmup,
            window=window,
            work=work,
            drain=drain,
        )
        probes.append(
            {
                "rate": rate,
                "success_rate": got["success_rate"],
                "completed_per_s": got["completed_per_s"],
                "finish_per_s": got["finish_per_s"],
                "offered_per_s": got["offered_per_s"],
                "ttft_p99_ms": got["ttft_ms"]["p99"],
            }
        )
        finish = got["finish_per_s"]
        if cpu:
            peak_finish = max(peak_finish, finish)
            if got["success_rate"] < 1 or got["ttft_ms"]["p99"] > spec["slo"]["ttft_ms"]:
                break
        else:
            plateau = peak_finish > 0 and finish < peak_finish * 1.08
            peak_finish = max(peak_finish, finish)
            if plateau:
                break
        rate *= 1.4
    if peak_finish <= 0:
        raise RuntimeError(f"capacity probe failed for {spec['name']} N={n}: {probes}")
    return {"capacity_rps": peak_finish, "probes": probes, "policy": "roundrobin", "seed": seed}


def engine_commit() -> str:
    engine = Path(os.environ.get("INFERENCE_ENGINE", ROOT.parent / "inference-engine"))
    return subprocess.check_output(["git", "-C", str(engine), "rev-parse", "--short", "HEAD"], text=True).strip()


def run_sweep(args: argparse.Namespace) -> dict:
    specs = {name: load_spec(ROOT / "bench" / "workloads" / f"{name}.json") for name in WORKLOADS}
    policies = POLICIES if not args.quick else ("roundrobin", "leastload")
    workers = tuple(args.workers) if args.workers else ((2, 4) if not args.quick else (2,))
    loads = LOADS if not args.quick else (0.6,)
    warmup = 3.0 if not args.quick else 1.0
    window = 8.0 if not args.quick else 3.0
    if args.testbed == "real" and args.device == "cpu" and not args.quick:
        window = 18.0
    drain = "180s" if args.testbed == "real" and args.device == "cpu" else "90s"
    if args.testbed == "real":
        testbed = "real-cpu" if args.device == "cpu" else "real-1gpu-shared"
    else:
        testbed = "mock-calibrated"
    result = {
        "measurement": "policies",
        "testbed": testbed,
        "go_version": go_version(),
        "python_version": sys.version.split()[0],
        "engine_commit": engine_commit(),
        "time_scale": 1.0,
        "tuning_seed": 1,
        "reporting_seeds": specs["w1"]["reporting_seeds"] if not args.quick else [11],
        "methodology": {
            "arrival": "open-loop Poisson traces from make_trace.py, replayed by bench/replay",
            "client": "temporary bench/replay; the engine HTTP loadgen is not in the engine repo",
            "capacity": (
                "round-robin probe starting at 0.5 req/s on CPU and 4*N otherwise; "
                "peak finish_per_s, the completions whose finish time falls inside the measurement window. "
                "GPU and mock stop at the first throughput plateau. CPU keeps climbing while success_rate stays 1 "
                "and TTFT p99 stays under the workload SLO, because a 1s CPU completion is a large fraction of the 8s window."
            ),
            "loads": list(loads),
            "policies": list(policies),
            "workers": list(workers),
            "pages": PAGES,
            "max_batch": 8,
            "warmup_s": warmup,
            "window_s": window,
            "empty_window": "a run that keeps no request in the measurement window is an error, not a zero",
            "repetitions": "one run per reporting seed; summary is median and min/max across seeds",
            "slo_source": "defined in bench/workloads/*.json before the sweep",
            "latency_origin": "intended arrival time, so client lag counts as latency",
            "model": REAL_MODEL,
            "device": args.device if args.testbed == "real" else "mock",
            "note": (
                "N workers share one RTX 3070. Capacity does not scale with N. "
                "The comparison is about queueing and imbalance across independent worker processes."
                if testbed == "real-1gpu-shared"
                else (
                    "CPU workers with one compute thread each; used because N GPU workers share one device."
                    if testbed == "real-cpu"
                    else "mock latency parameters loaded from the calibration file; pool size matches the real workers"
                )
            ),
        },
        "capacity": [],
        "runs": [],
        "summary": [],
    }
    if args.calibration:
        result["calibration"] = str(args.calibration)
    if args.resume and args.out.exists():
        loaded = json.loads(args.out.read_text())
        if loaded.get("methodology", {}).get("capacity") == result["methodology"]["capacity"]:
            result = loaded
            result["summary"] = []
    done_caps = {(c["workload"], c["workers"]): c for c in result["capacity"]}
    done_runs = {run_key(run): run for run in result["runs"]}
    with tempfile.TemporaryDirectory(prefix="policies-") as tmp:
        tmp_path = Path(tmp)
        bins = build_bins(tmp_path)
        try:
            for n in workers:
                fleet = SweepFleet(bins, [], tmp_path)
                try:
                    if args.testbed == "real":
                        fleet.urls = launch_real(n, args.device)
                    else:
                        fleet.start_mocks(n, args.calibration)
                    for name in WORKLOADS if not args.quick else ("w1",):
                        spec = specs[name]
                        cap_seed = spec["reporting_seeds"][0]
                        if (spec["name"], n) in done_caps:
                            cap = done_caps[(spec["name"], n)]
                            print(f"capacity {name} N={n} (resume {cap['capacity_rps']:.2f} req/s)", flush=True)
                        else:
                            print(f"capacity {name} N={n}", flush=True)
                            start_rate = 0.5 if args.device == "cpu" and args.testbed == "real" else 4.0 * n
                            cap = measure_capacity(
                                bins,
                                fleet,
                                spec,
                                n,
                                cap_seed,
                                tmp_path,
                                warmup,
                                window,
                                start_rate,
                                drain,
                                cpu=args.testbed == "real" and args.device == "cpu",
                            )
                            cap["workload"] = spec["name"]
                            cap["workers"] = n
                            result["capacity"].append(cap)
                            checkpoint(args.out, result)
                            print(f"  capacity {cap['capacity_rps']:.2f} req/s", flush=True)
                        seeds = result["reporting_seeds"]
                        for load in loads:
                            rate = cap["capacity_rps"] * load
                            for policy in policies:
                                cell_runs = []
                                for seed in seeds:
                                    key = (spec["name"], n, policy, load, seed)
                                    if key in done_runs:
                                        print(
                                            f"run {name} N={n} policy={policy} load={load:.2f} seed={seed} (resume)",
                                            flush=True,
                                        )
                                        cell_runs.append(done_runs[key])
                                        continue
                                    print(
                                        f"run {name} N={n} policy={policy} load={load:.2f} seed={seed} rate={rate:.2f}",
                                        flush=True,
                                    )
                                    got = replay_once(
                                        bins,
                                        fleet,
                                        spec,
                                        n=n,
                                        policy=policy,
                                        rate=rate,
                                        seed=seed,
                                        warmup=warmup,
                                        window=window,
                                        work=tmp_path,
                                        drain=drain,
                                    )
                                    got["load"] = load
                                    got["capacity_rps"] = cap["capacity_rps"]
                                    result["runs"].append(got)
                                    done_runs[key] = got
                                    cell_runs.append(got)
                                    checkpoint(args.out, result)
                                result["summary"].append(
                                    {
                                        "workload": spec["name"],
                                        "workers": n,
                                        "policy": policy,
                                        "load": load,
                                        "target_rate": rate,
                                        "metrics": summarize_cell(cell_runs),
                                    }
                                )
                                checkpoint(args.out, result)
                finally:
                    fleet.stop()
                    if args.testbed == "real":
                        stop_real()
        finally:
            if args.testbed == "real":
                stop_real()
    return result


def side_by_side(real_path: Path, cal_path: Path, out_path: Path) -> dict:
    real = json.loads(real_path.read_text())
    cal = json.loads(cal_path.read_text())
    real_sum = {
        (c["workload"], c["workers"], c["policy"], c["load"]): c for c in real["summary"]
    }
    rows = []
    for cell in cal["summary"]:
        key = (cell["workload"], cell["workers"], cell["policy"], cell["load"])
        other = real_sum.get(key)
        if other is None:
            continue
        rows.append(
            {
                "workload": cell["workload"],
                "workers": cell["workers"],
                "policy": cell["policy"],
                "load": cell["load"],
                "real_ttft_p99_ms": other["metrics"]["ttft_ms"]["p99"]["median"],
                "calibrated_ttft_p99_ms": cell["metrics"]["ttft_ms"]["p99"]["median"],
                "real_goodput": other["metrics"]["goodput"]["median"],
                "calibrated_goodput": cell["metrics"]["goodput"]["median"],
                "real_imbalance_cv": other["metrics"]["imbalance_cv"]["median"],
                "calibrated_imbalance_cv": cell["metrics"]["imbalance_cv"]["median"],
            }
        )
    table = {
        "measurement": "policies-side-by-side",
        "real_testbed": real["testbed"],
        "calibrated_testbed": cal["testbed"],
        "engine_commit": real.get("engine_commit"),
        "note": "N workers on one GPU do not add throughput. Disagreement is expected where the mock prefills as one blocking step, tokenizes at 4 chars per token, never stops on EOS, and does not share a GPU across processes.",
        "rows": rows,
    }
    out_path.write_text(json.dumps(table, indent=2) + "\n")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testbed", choices=("real", "calibrated"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, nargs="+")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--side-by-side", nargs=3, metavar=("REAL", "CALIBRATED", "OUT"))
    args = parser.parse_args()
    if args.side_by_side:
        side_by_side(Path(args.side_by_side[0]), Path(args.side_by_side[1]), Path(args.side_by_side[2]))
        return 0
    if args.testbed is None or args.out is None:
        parser.error("--testbed and --out are required")
    if args.testbed == "calibrated" and args.calibration is None:
        parser.error("--calibration is required for the calibrated mock")
    result = run_sweep(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    charts = subprocess.run(
        [sys.executable, str(SCRIPTS / "make_charts.py"), "--in", str(args.out)],
        cwd=ROOT,
    )
    if charts.returncode != 0:
        return charts.returncode
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
