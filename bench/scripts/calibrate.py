#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
ENGINE = Path(os.environ.get("INFERENCE_ENGINE", ROOT.parent / "inference-engine")).resolve()

PROMPT_TOKENS = (32, 64, 128, 256, 512)
CONCURRENCY = (1, 2, 4, 8)
MAX_TOKENS = 16
REPS = 6
MODEL = "HuggingFaceTB/SmolLM2-135M"


def linreg(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        raise ValueError("empty regression")
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return my, 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = cov / var
    intercept = my - slope * mx
    return intercept, slope


def pct_err(pred: float, real: float) -> float:
    if real == 0:
        return 0.0 if pred == 0 else 100.0
    return abs(pred - real) / real * 100.0


def stream_once(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps(
        {"model": model, "prompt": prompt, "max_tokens": max_tokens, "stream": True}
    ).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    stamps: list[float] = []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=60) as resp:
        buf = b""
        while True:
            chunk = resp.read(256)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                block, buf = buf.split(b"\n\n", 1)
                line = block.decode()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    continue
                stamps.append(time.perf_counter())
                obj = json.loads(data)
                choice = obj["choices"][0]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                    usage = obj.get("usage")
    if not stamps:
        raise RuntimeError(f"{url} produced no tokens")
    itls = [(stamps[i] - stamps[i - 1]) * 1000.0 for i in range(1, len(stamps))]
    prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
    cached = int(((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "ttft_ms": (stamps[0] - t0) * 1000.0,
        "itl_ms": statistics.median(itls) if itls else 0.0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "completion_tokens": len(stamps),
        "finish_reason": finish,
    }


def prompt_with_tokens(tokenizer, n_tokens: int, salt: str) -> str:
    text = f"{salt} "
    for _ in range(n_tokens * 8):
        ids = tokenizer.encode(text, add_special_tokens=True)
        if len(ids) == n_tokens:
            return text
        if len(ids) > n_tokens:
            text = text[:-1]
            continue
        text += " x"
    raise RuntimeError(f"could not build a {n_tokens}-token prompt from {salt!r}")


def wait_ok(url: str, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except Exception as err:  # noqa: BLE001
            last = err
        time.sleep(0.1)
    raise RuntimeError(f"{url} did not become ready: {last}")


def measure_grid(url: str, model: str, tokenizer, label: str) -> list[dict]:
    cells = []
    salt_i = 0
    for tokens in PROMPT_TOKENS:
        for conc in CONCURRENCY:
            samples = []
            waves = REPS if conc == 1 else max(3, REPS // 2)
            for wave in range(waves):
                prompts = []
                for k in range(conc):
                    salt_i += 1
                    prompts.append(prompt_with_tokens(tokenizer, tokens, f"{label}-{salt_i}-{wave}-{k}"))
                if conc == 1:
                    samples.append(stream_once(url, model, prompts[0], MAX_TOKENS))
                else:
                    with ThreadPoolExecutor(conc) as pool:
                        futs = [pool.submit(stream_once, url, model, p, MAX_TOKENS) for p in prompts]
                        samples.extend(f.result() for f in futs)
            cached = [s["cached_tokens"] for s in samples]
            cell = {
                "prompt_tokens": tokens,
                "concurrency": conc,
                "n": len(samples),
                "ttft_ms": statistics.median(s["ttft_ms"] for s in samples),
                "itl_ms": statistics.median(s["itl_ms"] for s in samples),
                "cached_tokens_median": statistics.median(cached),
                "prompt_tokens_median": statistics.median(s["prompt_tokens"] for s in samples),
            }
            print(
                f"{label} tokens={tokens} C={conc} ttft={cell['ttft_ms']:.1f}ms "
                f"itl={cell['itl_ms']:.2f}ms cached={cell['cached_tokens_median']}",
                flush=True,
            )
            cells.append(cell)
    return cells


def fit(real_cells: list[dict]) -> dict:
    c1 = [c for c in real_cells if c["concurrency"] == 1]
    intercept, slope = linreg(
        [float(c["prompt_tokens_median"]) for c in c1],
        [float(c["ttft_ms"]) for c in c1],
    )
    prefill = max(0.0, slope)
    by_c: dict[int, list[float]] = {}
    for cell in real_cells:
        by_c.setdefault(int(cell["concurrency"]), []).append(float(cell["itl_ms"]))
    conc = sorted(by_c)
    decode_intercept, decode_slope = linreg(
        [float(c) for c in conc],
        [statistics.median(by_c[c]) for c in conc],
    )
    decode_base = max(0.0, decode_intercept)
    decode_per = max(0.0, decode_slope)
    return {
        "prefill_ms_per_uncached_token": prefill,
        "decode_ms_base": decode_base,
        "decode_ms_per_running_seq": decode_per,
        "ttft_intercept_ms": intercept,
        "fit": {
            "prefill": "least squares of C=1 TTFT against measured prompt tokens; slope is the mock prefill cost, intercept is leftover HTTP and tokenizer time the mock does not model",
            "decode": "least squares of median ITL against concurrency; intercept is decode_ms_base, slope is decode_ms_per_running_seq",
        },
    }


def predict(cell: dict, params: dict) -> dict:
    tokens = float(cell["prompt_tokens_median"])
    conc = float(cell["concurrency"])
    # The mock emits the first token at the end of the prefill step, then pays
    # one decode step per later token. Concurrency above 1 also queues behind
    # sibling prefills; that wait is left in the residual.
    ttft = tokens * params["prefill_ms_per_uncached_token"]
    itl = params["decode_ms_base"] + conc * params["decode_ms_per_running_seq"]
    return {"ttft_ms": ttft, "itl_ms": itl}


def score(real_cells: list[dict], other_cells: list[dict], params: dict) -> dict:
    by_key = {(c["prompt_tokens"], c["concurrency"]): c for c in other_cells}
    rows = []
    ttft_errs = []
    itl_errs = []
    for real in real_cells:
        key = (real["prompt_tokens"], real["concurrency"])
        formula = predict(real, params)
        mock = by_key[key]
        row = {
            "prompt_tokens": real["prompt_tokens"],
            "concurrency": real["concurrency"],
            "real_ttft_ms": real["ttft_ms"],
            "real_itl_ms": real["itl_ms"],
            "formula_ttft_ms": formula["ttft_ms"],
            "formula_itl_ms": formula["itl_ms"],
            "mock_ttft_ms": mock["ttft_ms"],
            "mock_itl_ms": mock["itl_ms"],
            "mock_ttft_err_pct": pct_err(mock["ttft_ms"], real["ttft_ms"]),
            "mock_itl_err_pct": pct_err(mock["itl_ms"], real["itl_ms"]),
        }
        rows.append(row)
        ttft_errs.append(row["mock_ttft_err_pct"])
        itl_errs.append(row["mock_itl_err_pct"])
    return {
        "cells": rows,
        "mock_ttft_err_pct_median": statistics.median(ttft_errs),
        "mock_itl_err_pct_median": statistics.median(itl_errs),
        "mock_ttft_err_pct_max": max(ttft_errs),
        "mock_itl_err_pct_max": max(itl_errs),
    }


def svg_fit(path: Path, scored: dict, testbed: str) -> None:
    width, height = 720, 420
    left, right, top, bottom = 70, 20, 40, 50
    xs = [row["real_ttft_ms"] for row in scored["cells"]] + [row["mock_ttft_ms"] for row in scored["cells"]]
    ys = xs
    xmax = max(xs) * 1.1 if xs else 1.0
    ymax = xmax

    def sx(x: float) -> float:
        return left + x / xmax * (width - left - right)

    def sy(y: float) -> float:
        return height - bottom - y / ymax * (height - top - bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{width/2:.1f}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">TTFT mock vs real ({testbed})</text>',
        f'<text x="16" y="{height/2:.1f}" transform="rotate(-90 16 {height/2:.1f})" text-anchor="middle" font-size="12" font-family="sans-serif">mock TTFT (ms)</text>',
        f'<text x="{width/2:.1f}" y="{height-12}" text-anchor="middle" font-size="12" font-family="sans-serif">real TTFT (ms)</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(xmax):.1f}" y2="{sy(xmax):.1f}" stroke="#bbb" stroke-dasharray="4 4"/>',
    ]
    for row in scored["cells"]:
        parts.append(
            f'<circle cx="{sx(row["real_ttft_ms"]):.1f}" cy="{sy(row["mock_ttft_ms"]):.1f}" r="4" fill="#1f4e79"/>'
        )
    parts.append("</svg>\n")
    path.write_text("\n".join(parts))

    itl_path = path.with_name(path.stem + "-itl.svg")
    xs = [row["real_itl_ms"] for row in scored["cells"]] + [row["mock_itl_ms"] for row in scored["cells"]]
    xmax = max(xs) * 1.1 if xs else 1.0
    ymax = xmax
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{width/2:.1f}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">ITL mock vs real ({testbed})</text>',
        f'<text x="16" y="{height/2:.1f}" transform="rotate(-90 16 {height/2:.1f})" text-anchor="middle" font-size="12" font-family="sans-serif">mock ITL (ms)</text>',
        f'<text x="{width/2:.1f}" y="{height-12}" text-anchor="middle" font-size="12" font-family="sans-serif">real ITL (ms)</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(xmax):.1f}" y2="{sy(xmax):.1f}" stroke="#bbb" stroke-dasharray="4 4"/>',
    ]
    for row in scored["cells"]:
        parts.append(
            f'<circle cx="{sx(row["real_itl_ms"]):.1f}" cy="{sy(row["mock_itl_ms"]):.1f}" r="4" fill="#2f6f4e"/>'
        )
    parts.append("</svg>\n")
    itl_path.write_text("\n".join(parts))


def start_real(pages: int, addr: str) -> subprocess.Popen:
    python = ENGINE / ".venv" / "bin" / "python"
    env = os.environ.copy()
    env["INFERENCE_ENGINE"] = str(ENGINE)
    log = open("/tmp/calibrate-real-worker.log", "w")
    proc = subprocess.Popen(
        [
            str(python),
            "-m",
            "worker",
            "--addr",
            addr,
            "--model",
            MODEL,
            "--pages",
            str(pages),
            "--max-batch",
            "8",
            "--max-waiting",
            "64",
        ],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    proc.log = log  # type: ignore[attr-defined]
    wait_ok("http://" + addr, timeout=90)
    return proc


def start_mock(bins_dir: Path, calibration: Path, pages: int, addr: str) -> subprocess.Popen:
    mock = bins_dir / "mockworker"
    subprocess.check_call(["go", "build", "-o", str(mock), "./cmd/mockworker"], cwd=ROOT)
    log = open("/tmp/calibrate-mock-worker.log", "w")
    proc = subprocess.Popen(
        [
            str(mock),
            "-addr",
            addr,
            "-model",
            MODEL,
            "-blocks-total",
            str(pages),
            "-max-batch",
            "8",
            "-queue-cap",
            "64",
            "-calibration",
            str(calibration),
        ],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    proc.log = log  # type: ignore[attr-defined]
    wait_ok("http://" + addr, timeout=10)
    return proc


def stop_proc(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    log = getattr(proc, "log", None)
    if log is not None:
        log.close()


def engine_commit() -> str:
    return subprocess.check_output(["git", "-C", str(ENGINE), "rev-parse", "--short", "HEAD"], text=True).strip()


def hardware_id() -> str:
    try:
        name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:  # noqa: BLE001
        name = "unknown"
    slug = name.lower().replace("nvidia", "").replace("geforce", "").replace(" ", "")
    return f"{slug}-wsl2"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=384)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(ENGINE))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    commit = engine_commit()
    hardware = hardware_id()
    out = args.out or (ROOT / "bench" / "calibration" / f"{commit}-{hardware}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    real_addr = "127.0.0.1:18081"
    mock_addr = "127.0.0.1:18082"
    real = start_real(args.pages, real_addr)
    try:
        for i in range(4):
            stream_once("http://" + real_addr, MODEL, f"warmup-real-{i}", 4)
        real_cells = measure_grid("http://" + real_addr, MODEL, tokenizer, "real")
    finally:
        stop_proc(real)

    params = fit(real_cells)
    draft = {
        "engine_commit": commit,
        "hardware": hardware,
        "model": MODEL,
        "dtype": "bfloat16",
        "device": "cuda",
        "pages": args.pages,
        "block_size": 16,
        "max_batch": 8,
        "prefill_ms_per_uncached_token": params["prefill_ms_per_uncached_token"],
        "decode_ms_base": params["decode_ms_base"],
        "decode_ms_per_running_seq": params["decode_ms_per_running_seq"],
        "ttft_intercept_ms": params["ttft_intercept_ms"],
        "regime": {
            "prompt_tokens": list(PROMPT_TOKENS),
            "concurrency": list(CONCURRENCY),
            "max_tokens": MAX_TOKENS,
            "client": "closed-loop HTTP against one worker; engine HTTP loadgen is not in the engine repo",
            "note": "The mock is claimed valid only inside this prompt-length and concurrency range, and only for latency shape. Prefix-cache hits, EOS early stop, and N workers sharing one GPU are outside the fit.",
        },
        "fit": params["fit"],
        "real_cells": real_cells,
    }
    out.write_text(json.dumps(draft, indent=2) + "\n")

    mock_dir = Path("/tmp/calibrate-mock-bin")
    mock_dir.mkdir(parents=True, exist_ok=True)
    mock = start_mock(mock_dir, out, args.pages, mock_addr)
    try:
        mock_cells = measure_grid("http://" + mock_addr, MODEL, tokenizer, "mock")
    finally:
        stop_proc(mock)

    scored = score(real_cells, mock_cells, params)
    draft["mock_cells"] = mock_cells
    draft["quality"] = scored
    draft["go_version"] = subprocess.check_output(["go", "env", "GOVERSION"], cwd=ROOT, text=True).strip()
    out.write_text(json.dumps(draft, indent=2) + "\n")
    plot = out.with_suffix(".svg")
    svg_fit(plot, scored, f"{commit} {hardware}")
    print(
        f"wrote {out} ttft_err_median={scored['mock_ttft_err_pct_median']:.1f}% "
        f"itl_err_median={scored['mock_itl_err_pct_median']:.1f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
