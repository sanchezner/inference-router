import queue
import threading
import time


class Ticket:
    def __init__(self, request_id, prompt_tokens):
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self.admitted = threading.Event()
        self.reject = None  # (status, type, message, retry_after or None)
        self.events = queue.Queue()
        self.cached_tokens = 0
        self.token_ids = []
        self.done = threading.Event()


class EngineLoop:
    def __init__(self, engine, on_fatal=None):
        self.engine = engine
        self.on_fatal = on_fatal
        self._commands = queue.Queue()
        self._tickets = {}
        self._lock = threading.Lock()
        self._stats = None
        self._queue_rejects = 0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._run, name="engine-loop", daemon=True)
        self._started = False

    def start(self):
        self._publish_stats()
        self._thread.start()
        self._started = True

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._started:
            self._thread.join(timeout=5)

    def submit(self, request) -> Ticket:
        ticket = Ticket(request.request_id, len(request.prompt_token_ids))
        self._commands.put(("submit", request, ticket))
        self._wake.set()
        if not ticket.admitted.wait(timeout=30):
            self.abort(ticket.request_id)
            ticket.reject = (503, "unavailable", "engine did not admit the request", 1)
            ticket.admitted.set()
        return ticket

    def abort(self, request_id):
        self._commands.put(("abort", request_id))
        self._wake.set()

    def stats(self):
        with self._lock:
            return dict(self._stats)

    def idle(self) -> bool:
        stats = self.stats()
        return (
            stats["blocks_free"] == stats["blocks_total"]
            and stats["requests_running"] == 0
            and stats["requests_waiting"] == 0
            and stats["pending_prefill_tokens"] == 0
        )

    def _run(self):
        try:
            while not self._stop.is_set():
                self._drain()
                busy = self._busy()
                if busy:
                    self._step()
                else:
                    self._wake.wait(timeout=0.05)
                    self._wake.clear()
                self._publish_stats()
        except Exception as exc:
            if self.on_fatal is not None:
                self.on_fatal(exc)
            self._fail_all(exc)

    def _drain(self):
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            kind = command[0]
            if kind == "submit":
                self._submit(command[1], command[2])
            elif kind == "abort":
                self.engine.abort(command[1])
                self._publish_stats()

    def _submit(self, request, ticket):
        self._tickets[ticket.request_id] = ticket
        try:
            self.engine.add_request(request)
        except Exception as exc:
            self._tickets.pop(ticket.request_id, None)
            if exc.__class__.__name__ == "QueueFull":
                self._queue_rejects += 1
                ticket.reject = (429, "queue_full", "waiting queue is full", 1)
            else:
                ticket.reject = (400, "invalid_request", str(exc), None)
            self._publish_stats()
            ticket.admitted.set()
            ticket.done.set()
            return
        self._step()
        self._publish_stats()
        if not ticket.admitted.is_set():
            ticket.admitted.set()

    def _step(self):
        for output in self.engine.step():
            self._deliver(output)

    def _deliver(self, output):
        ticket = self._tickets.get(output.request_id)
        if ticket is None:
            return
        if output.finish_reason == "rejected":
            ticket.reject = (413, "request_too_large", "request cannot fit in an empty pool", None)
            ticket.admitted.set()
            ticket.done.set()
            self._tickets.pop(output.request_id, None)
            return
        if output.finish_reason == "abort":
            ticket.events.put(("abort", None))
            ticket.admitted.set()
            ticket.done.set()
            self._tickets.pop(output.request_id, None)
            return
        if output.token_id is None:
            return
        if not ticket.token_ids:
            ticket.cached_tokens = output.cached_tokens
        ticket.token_ids.append(output.token_id)
        final = output.finish_reason in ("stop", "length")
        ticket.events.put(("token", output))
        ticket.admitted.set()
        if final:
            ticket.done.set()
            self._tickets.pop(output.request_id, None)

    def _busy(self) -> bool:
        stats = self.engine.stats()
        return stats.requests_waiting > 0 or stats.requests_running > 0 or bool(self._tickets)

    def _publish_stats(self):
        raw = self.engine.stats()
        snapshot = {
            "blocks_total": raw.blocks_total,
            "blocks_free": raw.blocks_free,
            "block_size": raw.block_size,
            "requests_waiting": raw.requests_waiting,
            "requests_running": raw.requests_running,
            "pending_prefill_tokens": raw.pending_prefill_tokens,
            "requests_finished": raw.counters.requests_finished,
            "requests_aborted": raw.counters.requests_aborted,
            "requests_rejected": raw.counters.requests_rejected + self._queue_rejects,
            "tokens_generated": raw.counters.tokens_generated,
            "prefix_cache_hit_tokens": raw.counters.prefix_cache_hit_tokens,
            "prefix_cache_query_tokens": raw.counters.prefix_cache_query_tokens,
        }
        with self._lock:
            self._stats = snapshot

    def _fail_all(self, exc):
        for ticket in list(self._tickets.values()):
            ticket.reject = (503, "unavailable", f"engine stopped: {exc}", 1)
            ticket.admitted.set()
            ticket.events.put(("error", str(exc)))
            ticket.done.set()
        self._tickets.clear()
