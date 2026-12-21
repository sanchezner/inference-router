#!/usr/bin/env python3
"""Turn a seeded workload spec into an open-loop JSONL trace."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def load_spec(path: Path) -> dict:
    spec = json.loads(path.read_text())
    if spec.get("arrival") != "poisson":
        raise ValueError(f"{path}: arrival must be poisson")
    classes = spec.get("classes") or []
    if not classes:
        raise ValueError(f"{path}: classes must be non-empty")
    weight = sum(float(c["weight"]) for c in classes)
    if abs(weight - 1.0) > 1e-9:
        raise ValueError(f"{path}: class weights must sum to 1, got {weight}")
    slo = spec.get("slo") or {}
    if float(slo.get("ttft_ms", 0)) <= 0 or float(slo.get("e2e_ms", 0)) <= 0:
        raise ValueError(f"{path}: slo.ttft_ms and slo.e2e_ms must be > 0")
    if int(spec.get("chars_per_token", 0)) < 1:
        raise ValueError(f"{path}: chars_per_token must be >= 1")
    return spec


def pick_class(rng: random.Random, classes: list[dict]) -> dict:
    x = rng.random()
    acc = 0.0
    for item in classes:
        acc += float(item["weight"])
        if x <= acc:
            return item
    return classes[-1]


def prompt_for(seed: int, index: int, prompt_tokens: int, chars_per_token: int) -> str:
    n = prompt_tokens * chars_per_token
    prefix = f"{seed:04d}-{index:08d}-"
    if len(prefix) >= n:
        return prefix[:n]
    return prefix + ("x" * (n - len(prefix)))


def make_trace(spec: dict, seed: int, rate: float, duration: float) -> list[dict]:
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if duration <= 0:
        raise ValueError(f"duration must be > 0, got {duration}")
    rng = random.Random(seed)
    chars = int(spec["chars_per_token"])
    model = spec["model"]
    rows = []
    t = 0.0
    index = 0
    while True:
        if index:
            t += rng.expovariate(rate)
        if t >= duration:
            break
        chosen = pick_class(rng, spec["classes"])
        prompt_tokens = int(chosen["prompt_tokens"])
        rows.append(
            {
                "t": t,
                "id": f"{spec['name'].lower()}-{seed}-{index:06d}",
                "model": model,
                "prompt": prompt_for(seed, index, prompt_tokens, chars),
                "max_tokens": int(chosen["max_tokens"]),
                "stream": True,
                "class": chosen["name"],
            }
        )
        index += 1
    if not rows:
        raise ValueError("trace is empty; raise rate or duration")
    return rows


def write_trace(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


def self_check() -> None:
    root = Path(__file__).resolve().parents[1] / "workloads"
    w1 = load_spec(root / "w1.json")
    a = make_trace(w1, seed=11, rate=20, duration=1.0)
    b = make_trace(w1, seed=11, rate=20, duration=1.0)
    c = make_trace(w1, seed=12, rate=20, duration=1.0)
    if a != b:
        raise SystemExit("same seed must reproduce the same trace")
    if a == c:
        raise SystemExit("different seeds must not produce the same trace")
    if any(len(row["prompt"]) != 32 * 4 for row in a):
        raise SystemExit("W1 prompts must be 32 tokens at 4 chars each")
    if any(row["t"] < 0 or row["t"] >= 1.0 for row in a):
        raise SystemExit("arrival times must fall inside the duration")
    times = [row["t"] for row in a]
    if times != sorted(times):
        raise SystemExit("arrival times must be non-decreasing")
    w2 = load_spec(root / "w2.json")
    mixed = make_trace(w2, seed=11, rate=40, duration=2.0)
    names = {row["class"] for row in mixed}
    if names != {"short", "long_prompt", "long_output"}:
        raise SystemExit(f"W2 should emit every class, got {names}")
    print("make_trace self-check ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, help="workload spec JSON")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rate", type=float, help="offered load, requests per second")
    parser.add_argument("--duration", type=float, help="trace length in seconds")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return 0
    if None in (args.spec, args.seed, args.rate, args.duration, args.out):
        parser.error("--spec, --seed, --rate, --duration, and --out are required")
    spec = load_spec(args.spec)
    write_trace(args.out, make_trace(spec, args.seed, args.rate, args.duration))
    return 0


if __name__ == "__main__":
    sys.exit(main())
