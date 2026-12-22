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
    sharing = spec.get("sharing", "unique")
    if sharing not in ("unique", "prefix", "session"):
        raise ValueError(f"{path}: sharing must be unique, prefix, or session")
    if sharing == "prefix":
        if int(spec.get("prefixes", 0)) < 1:
            raise ValueError(f"{path}: prefixes must be >= 1")
        if float(spec.get("zipf", 0)) <= 0:
            raise ValueError(f"{path}: zipf must be > 0")
        if int(spec.get("prefix_tokens", 0)) < 1:
            raise ValueError(f"{path}: prefix_tokens must be >= 1")
        if int(spec.get("cache_blocks", -1)) < 1:
            raise ValueError(f"{path}: cache_blocks must be >= 1")
        for item in classes:
            if int(item["prompt_tokens"]) <= int(spec["prefix_tokens"]):
                raise ValueError(f"{path}: prompt_tokens must be longer than prefix_tokens")
    if sharing == "session":
        if int(spec.get("sessions", 0)) < 1:
            raise ValueError(f"{path}: sessions must be >= 1")
        if int(spec.get("max_turns", 0)) < 2:
            raise ValueError(f"{path}: max_turns must be >= 2")
        if int(spec.get("cache_blocks", -1)) < 1:
            raise ValueError(f"{path}: cache_blocks must be >= 1")
        if len(classes) != 1:
            raise ValueError(f"{path}: a session workload has one class, the text added each turn")
    if sharing == "unique" and "cache_blocks" in spec and int(spec["cache_blocks"]) < 1:
        raise ValueError(f"{path}: cache_blocks must be >= 1")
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


def fit_text(tag: str, n: int, fill: str) -> str:
    if len(tag) >= n:
        raise ValueError(f"tag {tag!r} does not fit in {n} chars")
    return tag + (fill * (n - len(tag)))


def zipf_weights(k: int, s: float) -> list[float]:
    raw = [1.0 / ((i + 1) ** s) for i in range(k)]
    total = sum(raw)
    return [x / total for x in raw]


def pick_weighted(rng: random.Random, weights: list[float]) -> int:
    x = rng.random()
    acc = 0.0
    for i, weight in enumerate(weights):
        acc += weight
        if x <= acc:
            return i
    return len(weights) - 1


def prefix_text(prefix_id: int, n: int) -> str:
    return fit_text(f"sys-{prefix_id:04d}-", n, "p")


def suffix_text(seed: int, index: int, n: int) -> str:
    return fit_text(f"u-{seed:04d}-{index:08d}-", n, "x")


def turn_piece(seed: int, session_id: int, turn: int, n: int) -> str:
    return fit_text(f"s{session_id:06d}-t{turn:02d}-", n, "u")


class SessionRing:
    def __init__(self, spec: dict, seed: int):
        chars = int(spec["chars_per_token"])
        self.piece_chars = int(spec["classes"][0]["prompt_tokens"]) * chars
        self.max_turns = int(spec["max_turns"])
        self.seed = seed
        self.next_id = int(spec["sessions"])
        self.ring = [
            {"id": i, "turn": 0, "history": ""} for i in range(int(spec["sessions"]))
        ]

    def next_prompt(self) -> tuple[str, str, dict]:
        sess = self.ring.pop(0)
        turn = int(sess["turn"])
        sid = int(sess["id"])
        prompt = str(sess["history"]) + turn_piece(self.seed, sid, turn, self.piece_chars)
        sess["history"] = prompt
        sess["turn"] = turn + 1
        if int(sess["turn"]) >= self.max_turns:
            self.ring.append({"id": self.next_id, "turn": 0, "history": ""})
            self.next_id += 1
        else:
            self.ring.append(sess)
        return prompt, f"turn-{turn}", {"session": sid, "turn": turn}


def make_trace(spec: dict, seed: int, rate: float, duration: float) -> list[dict]:
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if duration <= 0:
        raise ValueError(f"duration must be > 0, got {duration}")
    rng = random.Random(seed)
    chars = int(spec["chars_per_token"])
    model = spec["model"]
    sharing = spec.get("sharing", "unique")
    weights = zipf_weights(int(spec["prefixes"]), float(spec["zipf"])) if sharing == "prefix" else []
    prefix_chars = int(spec.get("prefix_tokens", 0)) * chars
    sessions = SessionRing(spec, seed) if sharing == "session" else None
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
        extra: dict = {}
        if sharing == "prefix":
            pid = pick_weighted(rng, weights)
            tail = prompt_tokens * chars - prefix_chars
            prompt = prefix_text(pid, prefix_chars) + suffix_text(seed, index, tail)
            cls = f"prefix-{pid:02d}"
            extra = {"prefix": pid}
        elif sharing == "session":
            assert sessions is not None
            prompt, cls, extra = sessions.next_prompt()
        else:
            prompt = prompt_for(seed, index, prompt_tokens, chars)
            cls = chosen["name"]
        row = {
            "t": t,
            "id": f"{spec['name'].lower()}-{seed}-{index:06d}",
            "model": model,
            "prompt": prompt,
            "max_tokens": int(chosen["max_tokens"]),
            "stream": True,
            "class": cls,
        }
        row.update(extra)
        rows.append(row)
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

    w3 = load_spec(root / "w3-k1.json")
    shared = make_trace(w3, seed=11, rate=50, duration=2.0)
    again = make_trace(w3, seed=11, rate=50, duration=2.0)
    if shared != again:
        raise SystemExit("W3 must reproduce from the same seed")
    n = int(w3["prefix_tokens"]) * int(w3["chars_per_token"])
    head = shared[0]["prompt"][:n]
    if any(row["prompt"][:n] != head for row in shared):
        raise SystemExit("W3-K1 prompts must share one prefix")
    if len({row["prompt"] for row in shared}) < 2:
        raise SystemExit("W3 tails must differ")

    w3k = load_spec(root / "w3-k4.json")
    mixed_prefix = make_trace(w3k, seed=11, rate=200, duration=2.0)
    counts: dict[int, int] = {}
    for row in mixed_prefix:
        counts[int(row["prefix"])] = counts.get(int(row["prefix"]), 0) + 1
    if counts.get(0, 0) <= counts.get(3, 0):
        raise SystemExit(f"Zipf should prefer prefix 0 over prefix 3, got {counts}")

    w4 = load_spec(root / "w4.json")
    turns = make_trace(w4, seed=11, rate=40, duration=3.0)
    by_session: dict[int, list[dict]] = {}
    for row in turns:
        by_session.setdefault(int(row["session"]), []).append(row)
    grew = False
    for group in by_session.values():
        ordered = sorted(group, key=lambda row: int(row["turn"]))
        for earlier, later in zip(ordered, ordered[1:]):
            grew = True
            if not str(later["prompt"]).startswith(str(earlier["prompt"])):
                raise SystemExit("a later turn must start with the earlier turn's prompt")
            if later["prompt"] == earlier["prompt"]:
                raise SystemExit("a later turn must add text")
    if not grew:
        raise SystemExit("W4 should emit more than one turn of some session")

    w5 = load_spec(root / "w5.json")
    unique = make_trace(w5, seed=11, rate=30, duration=1.0)
    if len({row["prompt"] for row in unique}) != len(unique):
        raise SystemExit("W5 prompts must all be unique")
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
