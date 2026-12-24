import json
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from worker import wire

MAX_BODY = 8 << 20


class Worker:
    def __init__(self, loop, tokenizer, model_id, dtype, device, stop_ids):
        self.loop = loop
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.dtype = dtype
        self.device = device
        self.stop_ids = tuple(stop_ids)
        self.instance_id = uuid.uuid4().hex
        self._health = "starting"
        self._health_lock = threading.Lock()
        self.fatal = None

    def set_health(self, status):
        with self._health_lock:
            self._health = status

    def health(self):
        with self._health_lock:
            return self._health

    def mark_fatal(self, exc):
        self.fatal = exc
        self.set_health("draining")

    def stats_body(self):
        raw = self.loop.stats()
        return {
            "contract_version": wire.CONTRACT_VERSION,
            "instance_id": self.instance_id,
            "model_id": self.model_id,
            "dtype": self.dtype,
            "device": self.device,
            "block_size": raw["block_size"],
            "blocks_total": raw["blocks_total"],
            "blocks_free": raw["blocks_free"],
            "requests_waiting": raw["requests_waiting"],
            "requests_running": raw["requests_running"],
            "pending_prefill_tokens": raw["pending_prefill_tokens"],
            "counters": {
                "requests_finished": raw["requests_finished"],
                "requests_aborted": raw["requests_aborted"],
                "requests_rejected": raw["requests_rejected"],
                "tokens_generated": raw["tokens_generated"],
                "prefix_cache_hit_tokens": raw["prefix_cache_hit_tokens"],
                "prefix_cache_query_tokens": raw["prefix_cache_query_tokens"],
            },
        }


def serve(worker: Worker, host: str, port: int) -> ThreadingHTTPServer:
    handler = _handler(worker)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    thread.start()
    server.thread = thread
    return server


def _handler(worker: Worker):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self._health()
                return
            if self.path == "/stats":
                self._stats()
                return
            self._error(404, wire.TYPE_INVALID, "not found")

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/v1/completions":
                self._error(404, wire.TYPE_INVALID, "not found")
                return
            self._completions()

        def _health(self):
            status = worker.health()
            code = 200 if status == "ok" else 503
            self._json(code, {"status": status})

        def _stats(self):
            if worker.health() == "starting":
                self._error(503, wire.TYPE_UNAVAILABLE, "worker is starting", retry_after=1)
                return
            self._json(200, worker.stats_body())

        def _completions(self):
            request_id = self.headers.get("X-Request-Id", "").strip() or uuid.uuid4().hex
            health = worker.health()
            if health != "ok":
                self._error(503, wire.TYPE_UNAVAILABLE, f"worker is {health}", retry_after=1, request_id=request_id)
                return
            length = self.headers.get("Content-Length")
            if length is None:
                self._error(400, wire.TYPE_INVALID, "Content-Length is required", request_id=request_id)
                return
            try:
                n = int(length)
            except ValueError:
                self._error(400, wire.TYPE_INVALID, "Content-Length is required", request_id=request_id)
                return
            if n < 0 or n > MAX_BODY:
                self._error(400, wire.TYPE_INVALID, "body is too large", request_id=request_id)
                return
            raw = self.rfile.read(n)
            try:
                parsed = wire.parse_completion(raw)
            except wire.BadRequest as exc:
                self._error(400, wire.TYPE_INVALID, exc.message, request_id=request_id)
                return
            if parsed["model"] != worker.model_id:
                self._error(
                    400,
                    wire.TYPE_INVALID,
                    f"model {parsed['model']!r} is not loaded",
                    request_id=request_id,
                )
                return
            token_ids = _encode(worker.tokenizer, parsed["prompt"])
            if not token_ids:
                self._error(400, wire.TYPE_INVALID, "prompt produced no tokens", request_id=request_id)
                return

            request = _engine_request(request_id, token_ids, parsed["max_tokens"], worker.stop_ids)
            ticket = worker.loop.submit(request)
            if ticket.reject is not None:
                status, kind, message, retry = ticket.reject
                self._error(status, kind, message, retry_after=retry, request_id=request_id)
                return
            try:
                if parsed["stream"]:
                    self._stream(ticket, parsed, request_id)
                else:
                    self._collect(ticket, parsed, request_id)
            finally:
                if not ticket.done.is_set():
                    worker.loop.abort(ticket.request_id)

        def _stream(self, ticket, parsed, request_id):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Request-Id", request_id)
            self.end_headers()
            created = int(time.time())
            decoder = _Decoder(worker.tokenizer)
            emitted = 0
            while True:
                if _client_closed(self):
                    return
                try:
                    kind, payload = ticket.events.get(timeout=0.05)
                except Exception:
                    if ticket.done.is_set() and ticket.events.empty():
                        return
                    continue
                if kind == "abort":
                    return
                if kind == "error":
                    self.wfile.write(wire.sse_data({"error": {"type": wire.TYPE_INTERNAL, "message": payload}}))
                    self.wfile.flush()
                    return
                output = payload
                emitted += 1
                text = decoder.push(output.token_id)
                final = output.finish_reason in ("stop", "length")
                usage = None
                reason = None
                if final:
                    reason = output.finish_reason
                    usage = wire.usage(ticket.prompt_tokens, emitted, ticket.cached_tokens)
                body = wire.chunk_payload(request_id, created, parsed["model"], text, reason, usage)
                try:
                    self.wfile.write(wire.sse_data(body))
                    if final:
                        self.wfile.write(wire.sse_data("[DONE]"))
                    self.wfile.flush()
                except OSError:
                    return
                if final:
                    return

        def _collect(self, ticket, parsed, request_id):
            while True:
                if _client_closed(self):
                    return
                if ticket.done.wait(timeout=0.05):
                    break
            if ticket.reject is not None:
                return
            pieces = []
            finish = None
            while True:
                try:
                    kind, payload = ticket.events.get_nowait()
                except Exception:
                    break
                if kind != "token":
                    return
                pieces.append(payload.token_id)
                if payload.finish_reason in ("stop", "length"):
                    finish = payload.finish_reason
            if finish is None:
                return
            text = worker.tokenizer.decode(pieces, skip_special_tokens=True)
            body = wire.chunk_payload(
                request_id,
                int(time.time()),
                parsed["model"],
                text,
                finish,
                wire.usage(ticket.prompt_tokens, len(pieces), ticket.cached_tokens),
            )
            raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Request-Id", request_id)
            self.end_headers()
            self.wfile.write(raw)

        def _error(self, status, kind, message, retry_after=None, request_id=None):
            raw = wire.error_body(kind, message)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if request_id:
                self.send_header("X-Request-Id", request_id)
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self.end_headers()
            self.wfile.write(raw)

        def _json(self, status, body):
            raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return Handler


def _encode(tokenizer, prompt: str):
    encoded = tokenizer.encode(prompt, add_special_tokens=True)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return [int(token) for token in encoded]


class _Decoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = []
        self.seen = ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text.startswith(self.seen):
            piece = text[len(self.seen):]
            self.seen = text
            return piece
        return ""


def _client_closed(handler) -> bool:
    sock = handler.connection
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        return data == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


def _engine_request(request_id, token_ids, max_tokens, stop_ids):
    from engine.sched.request import Request

    return Request(
        request_id=request_id,
        prompt_token_ids=tuple(token_ids),
        max_new_tokens=max_tokens,
        stop_token_ids=stop_ids,
    )
