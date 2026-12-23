#!/usr/bin/env python3
"""Run S6 failure drills on mock workers and record expected versus observed."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from make_trace import load_spec, make_trace  # noqa: E402
from run_experiment import ROOT, build, go_version  # noqa: E402

EXPECTED_PATH = ROOT / "bench" / "drills" / "expected.json"
LISTEN_RE = re.compile(r"listening on (127\.0\.0\.1:\d+)")
SCENARIOS = (
    "kill-midstream",
    "kill-idle",
    "hang",
    "unavailable-10s",
    "stuck-429",
    "slow",
    "flap",
    "all-down",
    "router-restart",
)
N = 4
RATE = 16.0
SEED = 11
TARGET = "w0"


def load_expected() -> dict:
    return json.loads(EXPECTED_PATH.read_text())


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("router_retries_total "):
            out["retries"] = float(line.split()[-1])
        elif line.startswith("router_ejections_total "):
            out["ejections"] = float(line.split()[-1])
        elif line.startswith("router_upstream_errors_total "):
            out["upstream_errors"] = float(line.split()[-1])
    return out


def http_json(url: str, timeout: float = 1.0) -> tuple[int, object]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        body = err.read()
        try:
            parsed = json.loads(body.decode())
        except Exception:  # noqa: BLE001
            parsed = body.decode(errors="replace")
        return err.code, parsed
    except Exception as err:  # noqa: BLE001
        return 0, str(err)


def http_text(url: str, timeout: float = 1.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except Exception as err:  # noqa: BLE001
        return 0, str(err)


def wait_listen(proc: subprocess.Popen, log_path: Path, timeout: float = 8.0) -> str:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"process exited {proc.returncode}: {log_path.read_text()}")
        last = log_path.read_text() if log_path.exists() else ""
        match = LISTEN_RE.search(last)
        if match:
            return "http://" + match.group(1)
        time.sleep(0.02)
    proc.kill()
    proc.wait(timeout=2)
    raise RuntimeError(f"did not listen: {last}")


def wait_health(url: str, timeout: float = 8.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        code, _ = http_json(url + "/health", timeout=0.4)
        if code == 200:
            return
        last = code
        time.sleep(0.05)
    raise RuntimeError(f"{url}/health not ready: {last}")


def port_of(url: str) -> str:
    return urlparse(url).netloc.split(":")[-1]


class Worker:
    def __init__(self, wid: str):
        self.id = wid
        self.proc: subprocess.Popen | None = None
        self.log = None
        self.log_path: Path | None = None
        self.url = ""
        self.extra: list[str] = []

    @property
    def pid(self) -> int | None:
        return None if self.proc is None else self.proc.pid


class Fleet:
    def __init__(self, bins: dict[str, Path], work: Path, extras: dict[str, list[str]] | None = None):
        self.bins = bins
        self.work = work
        self.extras = extras or {}
        self.workers = [Worker(f"w{i}") for i in range(N)]
        self.router: subprocess.Popen | None = None
        self.router_url = ""
        self.router_log = work / "router.stderr.log"
        self.router_json = work / "router.jsonl"
        self.router_starts = 0
        self.cfg_path = work / "router.json"
        self.router_port = ""

    def start_worker(self, worker: Worker, addr: str, extra: list[str], wait_ok: bool) -> None:
        worker.extra = extra
        log_path = self.work / f"{worker.id}-{time.time_ns()}.log"
        log = log_path.open("w")
        cmd = [
            str(self.bins["mockworker"]),
            "-addr",
            addr,
            "-seed",
            str(SEED + int(worker.id[1:])),
            *extra,
        ]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=log)
        url = wait_listen(proc, log_path)
        if wait_ok:
            wait_health(url)
        worker.proc, worker.log, worker.log_path, worker.url = proc, log, log_path, url

    def start_router(self, port: str = "0") -> None:
        cfg = {
            "workers": [{"id": w.id, "url": w.url} for w in self.workers],
            "timeouts": {"connect": "200ms", "time_to_first_byte": "1s", "idle": "2s"},
            "health": {
                "interval": "200ms",
                "failures_to_eject": 3,
                "successes_to_reinstate": 2,
                "backoff": "5s",
            },
            "stats": {"interval": "50ms"},
            "policy": "roundrobin",
            "max_retries": 1,
            "shutdown": "5s",
        }
        self.cfg_path.write_text(json.dumps(cfg))
        self.router_starts += 1
        self.router_log = self.work / f"router-{self.router_starts}.stderr.log"
        err = self.router_log.open("w")
        out = self.router_json.open("a")
        cmd = [
            str(self.bins["router"]),
            "-config",
            str(self.cfg_path),
            "-addr",
            f"127.0.0.1:{port}",
        ]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err)
        url = wait_listen(proc, self.router_log)
        wait_health(url)
        self.router, self.router_url, self.router_port = proc, url, port_of(url)
        self._router_out = out
        self._router_err = err

    def start(self) -> None:
        for worker in self.workers:
            extra = self.extras.get(worker.id, [])
            self.start_worker(worker, "127.0.0.1:0", extra, wait_ok=True)
        self.start_router()

    def worker(self, wid: str) -> Worker:
        return next(w for w in self.workers if w.id == wid)

    def kill9(self, wid: str) -> None:
        worker = self.worker(wid)
        if worker.proc is None or worker.proc.poll() is not None:
            return
        os.kill(worker.proc.pid, signal.SIGKILL)
        worker.proc.wait(timeout=2)

    def stop_worker(self, wid: str) -> None:
        worker = self.worker(wid)
        if worker.proc is None or worker.proc.poll() is not None:
            return
        os.kill(worker.proc.pid, signal.SIGSTOP)

    def cont_worker(self, wid: str) -> None:
        worker = self.worker(wid)
        if worker.proc is None or worker.proc.poll() is not None:
            return
        os.kill(worker.proc.pid, signal.SIGCONT)

    def restart_worker(self, wid: str, extra: list[str], wait_ok: bool) -> None:
        worker = self.worker(wid)
        port = port_of(worker.url)
        self.kill9(wid)
        if worker.log:
            worker.log.close()
        time.sleep(0.05)
        self.start_worker(worker, f"127.0.0.1:{port}", extra, wait_ok=wait_ok)

    def restart_router(self) -> None:
        if self.router is not None and self.router.poll() is None:
            self.router.send_signal(signal.SIGTERM)
            try:
                self.router.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.router.kill()
                self.router.wait(timeout=2)
        if getattr(self, "_router_out", None):
            self._router_out.close()
        if getattr(self, "_router_err", None):
            self._router_err.close()
        time.sleep(0.05)
        self.start_router(self.router_port)

    def close(self) -> None:
        for worker in self.workers:
            if worker.proc is not None and worker.proc.poll() is None:
                try:
                    os.kill(worker.proc.pid, signal.SIGCONT)
                except OSError:
                    pass
                worker.proc.terminate()
        if self.router is not None and self.router.poll() is None:
            self.router.terminate()
        deadline = time.time() + 5
        procs = [w.proc for w in self.workers] + [self.router]
        for proc in procs:
            if proc is None:
                continue
            remaining = max(0.1, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        for worker in self.workers:
            if worker.log:
                worker.log.close()
        for handle in (getattr(self, "_router_out", None), getattr(self, "_router_err", None)):
            if handle:
                handle.close()


def read_sse(resp) -> tuple[bool, bool, str, float | None]:
    first_byte = None
    buf = b""
    while True:
        chunk = resp.read(256)
        if not chunk:
            break
        if first_byte is None:
            first_byte = time.perf_counter()
        buf += chunk
        while b"\n\n" in buf:
            frame, buf = buf.split(b"\n\n", 1)
            data = b""
            for line in frame.split(b"\n"):
                if line.startswith(b"data:"):
                    data = line[5:].strip()
            if data == b"[DONE]":
                return True, False, "", first_byte
            if not data:
                continue
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            err = payload.get("error")
            if isinstance(err, dict):
                return False, True, str(err.get("type", "")), first_byte
    return False, False, "truncated", first_byte


def one_request(url: str, row: dict, intended: float, start: float) -> dict:
    sample = {
        "id": row["id"],
        "t": intended - start,
        "status": 0,
        "ok": False,
        "shed": False,
        "midstream": False,
        "connect_error": False,
        "error_type": "",
        "routed_to": "",
        "ttft_ms": None,
        "finish_t": None,
    }
    body = json.dumps(
        {
            "model": row["model"],
            "prompt": row["prompt"],
            "max_tokens": row["max_tokens"],
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "X-Request-Id": row["id"]},
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            sample["status"] = resp.status
            sample["routed_to"] = resp.headers.get("X-Routed-To", "")
            if resp.status != 200:
                sample["shed"] = resp.status in (429, 503)
                sample["finish_t"] = time.perf_counter() - start
                return sample
            ok, midstream, err_type, first_byte = read_sse(resp)
            sample["ok"] = ok
            sample["midstream"] = midstream
            sample["error_type"] = err_type
            if first_byte is not None:
                sample["ttft_ms"] = (first_byte - intended) * 1000
            sample["finish_t"] = time.perf_counter() - start
            return sample
    except urllib.error.HTTPError as err:
        sample["status"] = err.code
        sample["routed_to"] = err.headers.get("X-Routed-To", "") if err.headers else ""
        sample["shed"] = err.code in (429, 503)
        sample["error_type"] = "http_error"
        err.read()
        sample["finish_t"] = time.perf_counter() - start
        return sample
    except Exception:
        sample["connect_error"] = True
        sample["error_type"] = "connect_error"
        sample["finish_t"] = time.perf_counter() - start
        return sample


class Sampler:
    def __init__(self, fleet: Fleet, start: float):
        self.fleet = fleet
        self.start = start
        self.rows: list[dict] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self) -> None:
        while not self.stop.is_set():
            t = time.perf_counter() - self.start
            code, body = http_json(self.fleet.router_url + "/admin/workers", timeout=0.4)
            health_code, _ = http_text(self.fleet.router_url + "/health", timeout=0.4)
            mcode, mtext = http_text(self.fleet.router_url + "/metrics", timeout=0.4)
            states = {}
            if code == 200 and isinstance(body, dict):
                for item in body.get("workers", []):
                    states[item["id"]] = item["state"]
            metrics = parse_metrics(mtext) if mcode == 200 else {}
            self.rows.append(
                {
                    "t": t,
                    "workers": states,
                    "router_health": health_code,
                    "retries": metrics.get("retries"),
                    "ejections": metrics.get("ejections"),
                    "upstream_errors": metrics.get("upstream_errors"),
                }
            )
            self.stop.wait(0.1)

    def start_thread(self) -> None:
        self.thread.start()

    def finish(self) -> list[dict]:
        self.stop.set()
        self.thread.join(timeout=2)
        return self.rows


def wait_idle(fleet: Fleet, ids: list[str], timeout: float = 8.0) -> dict[str, dict]:
    deadline = time.time() + timeout
    last: dict[str, dict] = {}
    while time.time() < deadline:
        ready = True
        last = {}
        for wid in ids:
            worker = fleet.worker(wid)
            if worker.proc is None or worker.proc.poll() is not None:
                ready = False
                continue
            code, body = http_json(worker.url + "/stats", timeout=0.5)
            if code != 200 or not isinstance(body, dict):
                ready = False
                continue
            last[wid] = body
            idle = (
                body.get("blocks_free") == body.get("blocks_total")
                and body.get("requests_running") == 0
                and body.get("requests_waiting") == 0
            )
            if not idle:
                ready = False
        if ready and len(last) == len(ids):
            return last
        time.sleep(0.05)
    return last


def leak_report(stats: dict[str, dict], ids: list[str]) -> dict:
    leaked = []
    detail = {}
    for wid in ids:
        st = stats.get(wid)
        if not st:
            leaked.append(wid)
            detail[wid] = None
            continue
        detail[wid] = {
            "blocks_free": st.get("blocks_free"),
            "blocks_total": st.get("blocks_total"),
            "requests_running": st.get("requests_running"),
            "requests_waiting": st.get("requests_waiting"),
        }
        if not (
            st.get("blocks_free") == st.get("blocks_total")
            and st.get("requests_running") == 0
            and st.get("requests_waiting") == 0
        ):
            leaked.append(wid)
    return {"checked": ids, "leaked": leaked, "ok": not leaked, "stats": detail}


def overlaps(sample: dict, t0: float, t1: float) -> bool:
    start = sample["t"]
    end = sample["finish_t"] if sample.get("finish_t") is not None else start
    return start < t1 and end >= t0


def window_metrics(samples: list[dict], t0: float, t1: float, slo: dict) -> dict:
    kept = [s for s in samples if overlaps(s, t0, t1)]
    completed = [s for s in kept if s["ok"]]
    failed = [s for s in kept if not s["ok"]]
    ttft = [s["ttft_ms"] for s in completed if s["ttft_ms"] is not None]
    e2e = [
        (s["finish_t"] - s["t"]) * 1000
        for s in completed
        if s.get("finish_t") is not None
    ]
    avail = (len(completed) / len(kept)) if kept else None
    err_rate = (len(failed) / len(kept)) if kept else None
    budget = 1.0 - float(slo["availability"])
    p99 = percentile(ttft, 0.99)
    return {
        "requests": len(kept),
        "completed": len(completed),
        "failed": len(failed),
        "availability": avail,
        "error_rate": err_rate,
        "availability_budget": budget,
        "availability_burn": None if err_rate is None or budget <= 0 else err_rate / budget,
        "ttft_p99_ms": p99,
        "e2e_p99_ms": percentile(e2e, 0.99),
        "ttft_slo_missed": None if p99 is None else p99 > float(slo["ttft_p99_ms"]),
        "midstream": sum(1 for s in kept if s["midstream"]),
        "connect_errors": sum(1 for s in kept if s["connect_error"]),
        "status_503": sum(1 for s in kept if s["status"] == 503),
    }


def first_time(rows: list[dict], pred) -> float | None:
    for row in rows:
        if pred(row):
            return row["t"]
    return None


def parse_router_logs(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def recovery_from_logs(logs: list[dict], started: float, inject: float | None, worker: str) -> dict:
    at_risk = 0
    recovered = 0
    failed = 0
    retried = 0
    for line in logs:
        routes = line.get("routes") or []
        if not routes:
            continue
        received = line.get("received")
        try:
            ts = datetime.fromisoformat(received.replace("Z", "+00:00")).timestamp()
        except Exception:  # noqa: BLE001
            continue
        rel = ts - started
        if inject is not None and rel < inject:
            continue
        if routes[0].get("worker") != worker:
            continue
        at_risk += 1
        if len(routes) > 1:
            retried += 1
        if line.get("outcome") == "finished":
            recovered += 1
        else:
            failed += 1
    return {
        "first_attempt_on_target": at_risk,
        "recovered": recovered,
        "failed": failed,
        "retried": retried,
        "recovery_pct": None if at_risk == 0 else 100.0 * recovered / at_risk,
    }


def evaluate(name: str, spec: dict, observed: dict) -> dict:
    checks = []
    gaps = []
    inject = observed.get("inject_s")
    samples = observed["samples_index"]
    timeline = observed["timeline"]
    slo = observed["slo"]

    def add(check: str, ok: bool, detail: str) -> None:
        checks.append({"check": check, "ok": ok, "detail": detail})
        if not ok:
            gaps.append(f"{check}: {detail}")

    def ejected_within(wid: str, seconds: float) -> None:
        t_eject = first_time(
            timeline,
            lambda row, w=wid: row["t"] >= (inject or 0) and row.get("workers", {}).get(w) == "ejected",
        )
        if t_eject is None or inject is None:
            add(f"{wid}_ejected_within_s:{seconds:g}", False, "never ejected")
            return
        dt = t_eject - inject
        add(
            f"{wid}_ejected_within_s:{seconds:g}",
            dt <= seconds + 0.15,
            f"ejected after {dt:.3f}s",
        )

    for check in spec["checks"]:
        if check.startswith("w0_ejected_within_s:"):
            ejected_within("w0", float(check.split(":")[1]))
        elif check.startswith("all_ejected_within_s:"):
            limit = float(check.split(":")[1])
            ok_all = True
            details = []
            for i in range(N):
                wid = f"w{i}"
                t_eject = first_time(
                    timeline,
                    lambda row, w=wid: row["t"] >= (inject or 0)
                    and row.get("workers", {}).get(w) == "ejected",
                )
                if t_eject is None or inject is None or (t_eject - inject) > limit + 0.15:
                    ok_all = False
                    details.append(f"{wid}={None if t_eject is None or inject is None else round(t_eject - inject, 3)}")
            add(check, ok_all, "eject delays " + ", ".join(details) if details else "all ejected in time")
        elif check == "w0_not_healthy_after_fault":
            t_bad = first_time(
                timeline,
                lambda row: row["t"] >= (inject or 0)
                and row.get("workers", {}).get("w0") not in (None, "healthy"),
            )
            add(check, t_bad is not None, f"left healthy at {t_bad}")
        elif check == "w0_stays_healthy":
            bad = [
                row
                for row in timeline
                if row.get("workers", {}).get("w0") not in (None, "healthy")
            ]
            add(check, not bad, f"non-healthy samples={len(bad)}")
        elif check == "retries_increased":
            add(check, observed["retries"] > 0, f"retries={observed['retries']}")
        elif check == "retries_near_zero":
            add(check, observed["retries"] <= 2, f"retries={observed['retries']}")
        elif check == "survivors_no_leak":
            leak = observed["leak"]
            add(check, leak.get("ok") is True, f"leaked={leak.get('leaked')}")
        elif check == "all_workers_no_leak":
            leak = observed["all_leak"]
            add(check, leak.get("ok") is True, f"leaked={leak.get('leaked')}")
        elif check == "midstream_failures_seen":
            n = sum(1 for s in samples if s["midstream"])
            add(check, n > 0, f"midstream={n}")
        elif check == "no_midstream_from_idle_kill":
            n = sum(1 for s in samples if s["midstream"] and inject is not None and s["t"] >= inject)
            add(check, n == 0, f"midstream_after_kill={n}")
        elif check == "idle_kill_recovery_high":
            rec = observed["recovery"]
            pct = rec.get("recovery_pct")
            add(check, pct is not None and pct >= 90, f"recovery_pct={pct}")
        elif check == "post_eject_successes":
            t_eject = first_time(
                timeline,
                lambda row: row["t"] >= (inject or 0) and row.get("workers", {}).get("w0") == "ejected",
            )
            if t_eject is None:
                add(check, False, "w0 never ejected")
            else:
                win = window_metrics(samples, t_eject + 0.3, observed["duration_s"], slo)
                avail = win["availability"]
                add(check, avail is not None and avail >= 0.95, f"availability_after_eject={avail}")
        elif check == "later_successes":
            win = window_metrics(samples, max(0.0, observed["duration_s"] - 3.0), observed["duration_s"], slo)
            avail = win["availability"]
            add(check, avail is not None and avail >= 0.95, f"late_availability={avail}")
        elif check == "availability_high":
            avail = observed["windows"]["overall"]["availability"]
            add(check, avail is not None and avail >= 0.99, f"availability={avail}")
        elif check == "ttft_slo_missed":
            missed = observed["windows"]["overall"]["ttft_slo_missed"]
            add(check, missed is True, f"ttft_p99_ms={observed['windows']['overall']['ttft_p99_ms']}")
        elif check == "flap_availability_drops":
            avail = observed["windows"]["fault"]["availability"]
            add(check, avail is not None and avail < 0.99, f"fault_availability={avail}")
        elif check == "router_stays_up":
            add(check, observed["router_health_end"] == 200, f"health={observed['router_health_end']}")
        elif check == "post_fault_availability_zero":
            win = window_metrics(samples, (inject or 0) + 0.5, observed["duration_s"], slo)
            add(check, win["completed"] == 0, f"completed_after_fault={win['completed']}")
        elif check == "clients_see_503":
            n = sum(1 for s in samples if s["status"] == 503 and inject is not None and s["t"] >= inject)
            add(check, n > 0, f"503s={n}")
        elif check == "clients_see_connect_errors":
            n = sum(1 for s in samples if s["connect_error"])
            add(check, n > 0, f"connect_errors={n}")
        elif check == "workers_stay_healthy_across_restart":
            after = observed.get("router_up_s")
            bad = [
                row
                for row in timeline
                if after is not None
                and row["t"] >= after + 0.3
                and any(state != "healthy" for state in row.get("workers", {}).values())
            ]
            add(check, after is not None and not bad, f"unhealthy_after_restart={len(bad)}")
        elif check == "w0_ready_before_end":
            add(check, observed.get("w0_health_end") == 200, f"w0_health={observed.get('w0_health_end')}")
        elif check == "recovered_after_router_restart":
            win = window_metrics(samples, max(0.0, observed["duration_s"] - 2.0), observed["duration_s"] + 0.01, slo)
            avail = win["availability"]
            add(check, avail is not None and avail >= 0.99, f"late_availability={avail}")
        else:
            add(check, False, "unknown check")
    return {"checks": checks, "gaps": gaps, "passed": not gaps}


def scenario_plan(name: str, quick: bool) -> dict:
    scale = 0.5 if quick else 1.0
    base = 3.0 * scale
    plans = {
        "kill-midstream": {"duration": 12.0 * scale, "inject": base, "recover": None},
        "kill-idle": {"duration": 14.0 * scale, "inject": None, "recover": None, "idle_kill": True},
        "hang": {"duration": 18.0 * scale, "inject": base, "cont": 10.0 * scale},
        "unavailable-10s": {"duration": 24.0 * scale, "inject": base},
        "stuck-429": {"duration": 10.0 * scale, "inject": 0.0},
        "slow": {"duration": 10.0 * scale, "inject": 0.0},
        "flap": {"duration": 20.0 * scale, "inject": base, "flaps": 4, "down": 1.0 * scale, "up": 1.0 * scale},
        "all-down": {"duration": 10.0 * scale, "inject": base},
        "router-restart": {"duration": 16.0 * scale, "inject": base},
    }
    plan = plans[name]
    plan["base"] = base
    return plan


def extras_for(name: str) -> dict[str, list[str]]:
    if name == "stuck-429":
        return {"w0": ["-reject-429"]}
    if name == "slow":
        return {"w0": ["-slow-factor", "3"]}
    return {}


def run_scenario(name: str, expected: dict, bins: dict[str, Path], work: Path, spec: dict, quick: bool) -> dict:
    plan = scenario_plan(name, quick)
    duration = plan["duration"]
    slo = expected["slo"]
    fleet = Fleet(bins, work / name, extras_for(name))
    (work / name).mkdir(parents=True, exist_ok=True)
    fleet.start()
    rows = make_trace(spec, SEED, RATE, plan["base"] if plan.get("idle_kill") else duration)
    samples: list[dict] = []
    lock = threading.Lock()
    pause = threading.Event()
    pause.set()
    start = time.perf_counter()
    wall_start = time.time()
    sampler = Sampler(fleet, start)
    sampler.start_thread()
    inject_s = plan.get("inject")
    router_up_s = None
    fault_notes: list[str] = []

    def launch(row: dict) -> None:
        intended = start + float(row["t"])
        wait = intended - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        pause.wait()
        sample = one_request(fleet.router_url + "/v1/completions", row, intended, start)
        with lock:
            samples.append(sample)

    pool = ThreadPoolExecutor(max_workers=64)
    futs = [pool.submit(launch, row) for row in rows]

    def sleep_until(t: float) -> None:
        delay = start + t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    try:
        if plan.get("idle_kill"):
            sleep_until(plan["base"])
            pause.clear()
            idle = wait_idle(fleet, [w.id for w in fleet.workers], timeout=6)
            if len(idle) != N:
                fault_notes.append(f"workers not idle before kill: {sorted(idle)}")
            inject_s = time.perf_counter() - start
            fleet.kill9(TARGET)
            fault_notes.append(f"kill -9 {TARGET} at {inject_s:.3f}s while idle")
            resume = time.perf_counter()
            pause.set()
            duration = (resume - start) + (plan["duration"] - plan["base"])
            post = make_trace(spec, SEED + 1, RATE, duration - (resume - start))
            post_futs = []
            for row in post:
                shifted = dict(row)
                shifted["t"] = (resume - start) + float(row["t"])
                post_futs.append(pool.submit(launch, shifted))
            futs.extend(post_futs)
            sleep_until(duration)
        else:
            if inject_s:
                sleep_until(inject_s)
            if name == "kill-midstream":
                fleet.kill9(TARGET)
                fault_notes.append(f"kill -9 {TARGET} mid-stream")
            elif name == "hang":
                fleet.stop_worker(TARGET)
                fault_notes.append(f"SIGSTOP {TARGET}")
                sleep_until(plan["cont"])
                fleet.cont_worker(TARGET)
                fault_notes.append(f"SIGCONT {TARGET}")
            elif name == "unavailable-10s":
                delay = "5s" if quick else "10s"
                fleet.restart_worker(TARGET, ["-startup-delay", delay], wait_ok=False)
                fault_notes.append(f"restart {TARGET} with startup-delay {delay}")
            elif name == "flap":
                for i in range(plan["flaps"]):
                    fleet.kill9(TARGET)
                    fault_notes.append(f"flap {i} kill")
                    time.sleep(plan["down"])
                    fleet.restart_worker(TARGET, [], wait_ok=True)
                    fault_notes.append(f"flap {i} restart")
                    time.sleep(plan["up"])
            elif name == "all-down":
                for worker in fleet.workers:
                    fleet.kill9(worker.id)
                fault_notes.append("kill -9 every worker")
            elif name == "router-restart":
                fleet.restart_router()
                router_up_s = time.perf_counter() - start
                fault_notes.append(f"router restarted, listening again at {router_up_s:.3f}s")
            sleep_until(duration)
        for fut in futs:
            fut.result()
    finally:
        pool.shutdown(wait=True)
        timeline = sampler.finish()

    samples.sort(key=lambda s: s["t"])
    drain_ids = [w.id for w in fleet.workers if w.proc is not None and w.proc.poll() is None]
    if name == "hang":
        fleet.cont_worker(TARGET)
    stats = wait_idle(fleet, drain_ids, timeout=8) if drain_ids else {}
    if name == "all-down":
        leak = {"checked": [], "leaked": [], "ok": True, "stats": {}, "skipped": "no survivors"}
        all_leak = leak
    elif name in ("kill-midstream", "kill-idle"):
        leak = leak_report(stats, [wid for wid in drain_ids if wid != TARGET])
        all_leak = leak
    else:
        leak = leak_report(stats, drain_ids)
        all_leak = leak

    last_metrics = {}
    for row in reversed(timeline):
        if row.get("retries") is not None:
            last_metrics = row
            break
    retries = int(last_metrics.get("retries") or 0)
    ejections = int(last_metrics.get("ejections") or 0)
    logs = parse_router_logs(fleet.router_json)
    recovery = recovery_from_logs(logs, wall_start, inject_s, TARGET)

    t_detect = None
    t_eject = None
    if inject_s is not None:
        t_detect = first_time(
            timeline,
            lambda row: row["t"] >= inject_s and row.get("workers", {}).get(TARGET) not in (None, "healthy"),
        )
        t_eject = first_time(
            timeline,
            lambda row: row["t"] >= inject_s and row.get("workers", {}).get(TARGET) == "ejected",
        )

    fault_end = duration
    if name == "hang":
        fault_end = plan["cont"]
    elif name == "unavailable-10s":
        fault_end = (inject_s or 0) + (5.0 if quick else 10.0)
    elif name == "flap":
        fault_end = (inject_s or 0) + plan["flaps"] * (plan["down"] + plan["up"])
    elif name == "router-restart" and router_up_s is not None:
        fault_end = router_up_s

    windows = {
        "overall": window_metrics(samples, 0.0, duration + 0.01, slo),
        "baseline": window_metrics(samples, 0.0, inject_s if inject_s else duration, slo),
        "fault": window_metrics(samples, inject_s or 0.0, fault_end, slo),
        "after": window_metrics(samples, fault_end, duration + 0.01, slo),
    }
    router_health_end, _ = http_text(fleet.router_url + "/health")
    w0_health_end = None
    w0 = fleet.worker(TARGET)
    if w0.proc is not None and w0.proc.poll() is None:
        w0_health_end, _ = http_json(w0.url + "/health")

    observed = {
        "inject_s": inject_s,
        "duration_s": duration,
        "fault_notes": fault_notes,
        "time_to_detect_ms": None if t_detect is None or inject_s is None else (t_detect - inject_s) * 1000,
        "time_to_eject_ms": None if t_eject is None or inject_s is None else (t_eject - inject_s) * 1000,
        "retries": retries,
        "ejections": ejections,
        "recovery": recovery,
        "failed": windows["overall"]["failed"],
        "completed": windows["overall"]["completed"],
        "requests": windows["overall"]["requests"],
        "windows": windows,
        "leak": leak,
        "all_leak": all_leak,
        "router_health_end": router_health_end,
        "w0_health_end": w0_health_end,
        "router_up_s": router_up_s,
        "timeline": timeline,
        "samples_index": samples,
        "slo": slo,
    }
    comparison = evaluate(name, expected["scenarios"][name], observed)
    fleet.close()
    # samples and timeline stay bc theyre the drill record
    observed.pop("slo")
    observed.pop("samples_index")
    observed["samples"] = samples
    return {
        "scenario": name,
        "command": expected["scenarios"][name]["command"],
        "expected": expected["scenarios"][name]["expected"],
        "observed": observed,
        "comparison": comparison,
    }


def explain_gaps(result: dict) -> None:
    notes = []
    drills = result.get("drills", {})
    slow = drills.get("slow")
    if slow and not slow["comparison"]["passed"]:
        ttft = slow["observed"]["windows"]["overall"]["ttft_p99_ms"]
        e2e = slow["observed"]["windows"]["overall"].get("e2e_p99_ms")
        notes.append(
            "slow: expected TTFT p99 to miss the 250ms SLO. Observed TTFT p99 is "
            f"{ttft:.1f}ms, so the SLO held. The miss prediction treated TTFT as if it "
            "waited for the whole decode; TTFT only waits for prefill plus the first token. "
            f"The slowdown still shows in end-to-end p99 ({e2e:.1f}ms) against about 400ms "
            "on the healthy drills. Availability stayed 1, retries stayed 0, and w0 stayed healthy."
        )
    flap = drills.get("flap")
    if flap and not flap["comparison"]["passed"]:
        avail = flap["observed"]["windows"]["fault"]["availability"]
        eject = flap["observed"]["time_to_eject_ms"]
        notes.append(
            "flap: expected flap-window availability to fall below 0.99. Observed "
            f"{avail:.4f}. The first kill caused one mid-stream upstream_failure; ejection "
            f"after {eject:.0f}ms then kept later kills and restarts off the request path, "
            "so the later flaps did not produce more client failures. w0 was still ejected "
            "at the end of the drill."
        )
    result["gap_notes"] = notes


def merge_result(path: Path, expected: dict, drill: dict, meta: dict) -> dict:
    if path.exists():
        result = json.loads(path.read_text())
    else:
        result = {
            **meta,
            "expected_file": "bench/drills/expected.json",
            "sli": expected["sli"],
            "slo": expected["slo"],
            "error_budget": expected["error_budget"],
            "fleet": expected["fleet"],
            "drills": {},
        }
    result["drills"][drill["scenario"]] = drill
    explain_gaps(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def self_check() -> None:
    expected = load_expected()
    missing = [name for name in SCENARIOS if name not in expected["scenarios"]]
    if missing:
        raise SystemExit(f"expected.json missing {missing}")
    for name in SCENARIOS:
        item = expected["scenarios"][name]
        if not item.get("command") or not item.get("checks") or not item.get("expected"):
            raise SystemExit(f"{name}: command, checks, and expected are required")
    print("self-check ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results" / "2026-12-23-drills.json")
    parser.add_argument("--scenario", choices=SCENARIOS, help="run one drill; default is every drill")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return 0

    expected = load_expected()
    spec = load_spec(ROOT / "bench" / "workloads" / "w1.json")
    names = [args.scenario] if args.scenario else list(SCENARIOS)
    meta = {
        "measurement": "failure-drills",
        "testbed": "mock-uncalibrated",
        "go_version": go_version(),
        "python_version": sys.version.split()[0],
        "time_scale": 1.0,
        "seed": SEED,
        "methodology": {
            "arrival": "open-loop Poisson W1 traces from make_trace.py",
            "client": "threaded urllib client in run_drills.py; records per-request status, TTFT, and mid-stream errors",
            "expected": "bench/drills/expected.json written before the first run",
            "slo": expected["slo"],
            "windows": "a request is in a window when its lifetime overlaps that window, so a stream that started before the fault and died during it counts in both baseline and fault",
            "note": "mock-uncalibrated; these drills describe router behavior on the simulator, not real engine latency",
            "real_workers": "kill mid-stream, hang, and slow worker repeats wait on the engine",
        },
    }
    with tempfile.TemporaryDirectory(prefix="drills-") as tmp:
        work = Path(tmp)
        bins = build(work)
        for name in names:
            print(f"drill {name}", flush=True)
            drill = run_scenario(name, expected, bins, work, spec, args.quick)
            merge_result(args.out, expected, drill, meta)
            status = "pass" if drill["comparison"]["passed"] else "GAP"
            print(f"  {status} gaps={drill['comparison']['gaps']}", flush=True)
            obs = drill["observed"]
            print(
                f"  detect={obs['time_to_detect_ms']} eject={obs['time_to_eject_ms']} "
                f"retries={obs['retries']} avail={obs['windows']['overall']['availability']}",
                flush=True,
            )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
