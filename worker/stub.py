import time
from collections import deque
from dataclasses import dataclass


class QueueFull(Exception):
    def __init__(self, waiting, max_waiting):
        self.waiting = waiting
        self.max_waiting = max_waiting
        super().__init__(f"waiting queue is full ({waiting}/{max_waiting})")


@dataclass
class _Counters:
    requests_finished: int = 0
    requests_aborted: int = 0
    requests_rejected: int = 0
    tokens_generated: int = 0
    prefix_cache_hit_tokens: int = 0
    prefix_cache_query_tokens: int = 0


@dataclass
class _Stats:
    requests_waiting: int
    requests_running: int
    blocks_total: int
    blocks_free: int
    block_size: int
    pending_prefill_tokens: int
    counters: _Counters


@dataclass
class _Output:
    request_id: str
    token_id: int | None
    finish_reason: str | None
    cached_tokens: int = 0


@dataclass
class _Live:
    request: object
    generated: int = 0
    blocks: int = 0
    cached_tokens: int = 0


class StubEngine:
    def __init__(self, blocks_total=64, block_size=16, max_batch=2, max_waiting=2, token_id=65, step_delay=0.0):
        self.blocks_total = blocks_total
        self.block_size = block_size
        self.max_batch = max_batch
        self.max_waiting = max_waiting
        self.token_id = token_id
        self.step_delay = step_delay
        self._waiting = deque()
        self._running = []
        self._held = set()
        self._pending = []
        self._seen = {}
        self._counters = _Counters()

    def add_request(self, req):
        if req.request_id in self._held:
            raise ValueError(f"request {req.request_id!r} is already in the engine")
        need = self._pages(len(req.prompt_token_ids) + req.max_new_tokens - 1)
        if need > self.blocks_total:
            self._held.add(req.request_id)
            self._pending.append(_Output(req.request_id, None, "rejected"))
            self._counters.requests_rejected += 1
            return
        if len(self._waiting) >= self.max_waiting:
            raise QueueFull(len(self._waiting), self.max_waiting)
        self._held.add(req.request_id)
        self._waiting.append(req)

    def abort(self, request_id):
        for i, req in enumerate(self._waiting):
            if req.request_id == request_id:
                del self._waiting[i]
                self._pending.append(_Output(request_id, None, "abort"))
                self._counters.requests_aborted += 1
                return
        for i, live in enumerate(self._running):
            if live.request.request_id == request_id:
                del self._running[i]
                self._pending.append(_Output(request_id, None, "abort"))
                self._counters.requests_aborted += 1
                return

    def step(self):
        outputs = self._pending
        self._pending = []
        for out in outputs:
            self._held.discard(out.request_id)
        self._admit()
        still = []
        for live in self._running:
            live.generated += 1
            self._counters.tokens_generated += 1
            reason = "length" if live.generated >= live.request.max_new_tokens else None
            shown = live.cached_tokens if live.generated == 1 else 0
            outputs.append(_Output(live.request.request_id, self.token_id, reason, shown))
            if reason is None:
                still.append(live)
            else:
                self._counters.requests_finished += 1
                self._held.discard(live.request.request_id)
                key = tuple(live.request.prompt_token_ids)
                self._seen[key] = min(len(key), self.block_size)
        self._running = still
        self._admit()
        if self.step_delay:
            time.sleep(self.step_delay)
        return outputs

    def stats(self):
        used = sum(live.blocks for live in self._running)
        pending = sum(len(req.prompt_token_ids) for req in self._waiting)
        return _Stats(
            requests_waiting=len(self._waiting),
            requests_running=len(self._running),
            blocks_total=self.blocks_total,
            blocks_free=self.blocks_total - used,
            block_size=self.block_size,
            pending_prefill_tokens=pending,
            counters=_Counters(**self._counters.__dict__),
        )

    def _admit(self):
        while self._waiting and len(self._running) < self.max_batch:
            req = self._waiting[0]
            need = self._pages(len(req.prompt_token_ids) + req.max_new_tokens - 1)
            used = sum(live.blocks for live in self._running)
            if used + need > self.blocks_total:
                return
            self._waiting.popleft()
            cached = self._seen.get(tuple(req.prompt_token_ids), 0)
            self._counters.prefix_cache_query_tokens += len(req.prompt_token_ids)
            self._counters.prefix_cache_hit_tokens += cached
            self._running.append(_Live(req, blocks=need, cached_tokens=cached))

    def _pages(self, tokens):
        if tokens <= 0:
            return 1
        return (tokens + self.block_size - 1) // self.block_size


class CharTokenizer:
    # should be enough for the HTTP tests
    def encode(self, prompt, add_special_tokens=True):
        return [ord(ch) for ch in prompt]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(token) for token in ids)
