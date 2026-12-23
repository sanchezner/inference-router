#!/usr/bin/env python3
"""Run the S2 policy sweep on mock workers and write one result file."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from make_trace import load_spec, make_trace, write_trace  # noqa: E402

POLICIES = ("roundrobin", "leastinflight", "leastload", "p2c")
LOADS = (0.40, 0.60, 0.80, 0.95, 1.10)
WORKERS = (4, 8)
WORKLOADS = ("w1", "w2")


LISTEN_RE = re.compile(r"listening on (127\.0\.0\.1:\d+)")


def wait_ok(url: str, timeout: float = 8.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except Exception as err:  # noqa: BLE001 - probe until the process is up
            last = err
        time.sleep(0.05)
    raise RuntimeError(f"{url} did not become ready: {last}")


def start_listener(cmd: list[str], log_path: Path) -> tuple[subprocess.Popen, str, object]:
    log = log_path.open("w")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=log)
    deadline = time.time() + 8
    last = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError(f"{cmd[0]} exited {proc.returncode}: {log_path.read_text()}")
        last = log_path.read_text()
        match = LISTEN_RE.search(last)
        if match:
            url = "http://" + match.group(1)
            wait_ok(url + "/health")
            return proc, url, log
        time.sleep(0.02)
    proc.kill()
    proc.wait(timeout=2)
    log.close()
    raise RuntimeError(f"{cmd[0]} did not listen: {last}")


def build(bin_dir: Path) -> dict[str, Path]:
    out = {
        "mockworker": bin_dir / "mockworker",
        "router": bin_dir / "router",
        "replay": bin_dir / "replay",
    }
    subprocess.check_call(["go", "build", "-o", str(out["mockworker"]), "./cmd/mockworker"], cwd=ROOT)
    subprocess.check_call(["go", "build", "-o", str(out["router"]), "./cmd/router"], cwd=ROOT)
    subprocess.check_call(["go", "build", "-o", str(out["replay"]), "./bench/replay"], cwd=ROOT)
    return out


class Fleet:
    def __init__(
        self,
        bins: dict[str, Path],
        n: int,
        policy: str,
        time_scale: float,
        seed: int,
        work: Path,
        router_extra: dict | None = None,
    ):
        self.router_extra = router_extra or {}
        self.bins = bins
        self.n = n
        self.policy = policy
        self.time_scale = time_scale
        self.seed = seed
        self.work = work
        self.procs: list[subprocess.Popen] = []
        self.logs: list = []
        self.worker_urls: list[str] = []
        self.router_url = ""
        self._cfg_path = ""

    def start(self) -> None:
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
                ],
                log_path,
            )
            self.procs.append(proc)
            self.logs.append(log)
            self.worker_urls.append(url)
        cfg = {
            "workers": [{"id": f"w{i}", "url": url} for i, url in enumerate(self.worker_urls)],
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
            **self.router_extra,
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
        self.router_url = url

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
    router_extra: dict | None = None,
) -> dict:
    duration = warmup + window
    trace_path = work / f"{spec['name']}-{seed}-{rate:.4f}.jsonl"
    write_trace(trace_path, make_trace(spec, seed, rate, duration))
    out_path = work / "replay.json"
    fleet = Fleet(bins, n, policy, time_scale, seed, work, router_extra)
    try:
        fleet.start()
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
                "90s",
                "-workers",
                str(n),
            ],
            cwd=ROOT,
        )
    finally:
        fleet.stop()
    result = json.loads(out_path.read_text())
    result["target_rate"] = rate
    result["seed"] = seed
    result["policy"] = policy
    result["workers"] = n
    result["workload"] = spec["name"]
    return result


def measure_capacity(
    bins: dict[str, Path],
    spec: dict,
    n: int,
    seed: int,
    time_scale: float,
    work: Path,
) -> dict:
    warmup, window = 3.0, 8.0
    rate = 4.0 * n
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
        plateau = peak_finish > 0 and finish < peak_finish * 1.08
        peak_finish = max(peak_finish, finish)
        if plateau:
            break
        rate *= 1.4
    if peak_finish <= 0:
        raise RuntimeError(f"capacity probe failed for {spec['name']} N={n}: {probes}")
    return {"capacity_rps": peak_finish, "probes": probes, "policy": "roundrobin", "seed": seed}


def median_spread(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "n": len(ordered),
    }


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
    return out


def go_version() -> str:
    return subprocess.check_output(["go", "env", "GOVERSION"], cwd=ROOT, text=True).strip()


def run_key(run: dict) -> tuple:
    return (run["workload"], run["workers"], run["policy"], run["load"], run["seed"])


def checkpoint(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


def run_sweep(args: argparse.Namespace) -> dict:
    specs = {name: load_spec(ROOT / "bench" / "workloads" / f"{name}.json") for name in WORKLOADS}
    policies = POLICIES if not args.quick else ("roundrobin", "leastload")
    workers = WORKERS if not args.quick else (4,)
    loads = LOADS if not args.quick else (0.6, 1.1)
    warmup = 3.0 if not args.quick else 1.0
    window = 8.0 if not args.quick else 3.0
    result = {
        "measurement": "policies",
        "testbed": "mock-uncalibrated",
        "go_version": go_version(),
        "python_version": sys.version.split()[0],
        "time_scale": args.time_scale,
        "tuning_seed": 1,
        "reporting_seeds": specs["w1"]["reporting_seeds"] if not args.quick else [11],
        "methodology": {
            "arrival": "open-loop Poisson traces from make_trace.py, replayed by bench/replay",
            "client": "temporary bench/replay; switch to the engine loadgen when it exists",
            "capacity": "round-robin probe; peak finish_per_s, the completions whose finish time falls inside the measurement window, stopping at the first throughput plateau",
            "loads": list(loads),
            "policies": list(policies),
            "workers": list(workers),
            "warmup_s": warmup,
            "window_s": window,
            "repetitions": "one run per reporting seed; summary is median and min/max across seeds",
            "slo_source": "defined in bench/workloads/*.json before the sweep",
            "latency_origin": "intended arrival time, so client lag counts as latency",
            "mock": "DefaultConfig; stats.interval 50ms; health.interval 1h; timeouts.time_to_first_byte 60s so queueing is not clipped; load weights are the untuned defaults",
            "note": "mock-uncalibrated; these numbers describe the simulator, not real engine latency",
        },
        "capacity": [],
        "runs": [],
        "summary": [],
    }
    if args.resume and args.out.exists():
        loaded = json.loads(args.out.read_text())
        if loaded.get("methodology", {}).get("capacity") == result["methodology"]["capacity"]:
            result = loaded
            result["summary"] = []
    done_caps = {(c["workload"], c["workers"]): c for c in result["capacity"]}
    done_runs = {run_key(run): run for run in result["runs"]}
    with tempfile.TemporaryDirectory(prefix="policies-") as tmp:
        tmp_path = Path(tmp)
        bins = build(tmp_path)
        for n in workers:
            for name in WORKLOADS if not args.quick else ("w1",):
                spec = specs[name]
                cap_seed = spec["reporting_seeds"][0]
                if (spec["name"], n) in done_caps:
                    cap = done_caps[(spec["name"], n)]
                    print(f"capacity {name} N={n} (resume {cap['capacity_rps']:.2f} req/s)", flush=True)
                else:
                    print(f"capacity {name} N={n}", flush=True)
                    cap = measure_capacity(bins, spec, n, cap_seed, args.time_scale, tmp_path)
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
                                spec,
                                n=n,
                                policy=policy,
                                rate=rate,
                                seed=seed,
                                warmup=warmup,
                                window=window,
                                time_scale=args.time_scale,
                                work=tmp_path,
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
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results" / "2026-12-20-policies.json")
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--quick", action="store_true", help="tiny sweep for smoke-testing the harness")
    parser.add_argument("--resume", action="store_true", help="continue a checkpointed result file")
    args = parser.parse_args()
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
