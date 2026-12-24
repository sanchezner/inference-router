import json
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from worker.load import add_engine_path
from worker.loop import EngineLoop
from worker.server import Worker, serve
from worker.stub import CharTokenizer, StubEngine

add_engine_path()


class WorkerHTTPTest(unittest.TestCase):
    def setUp(self):
        self.engine = StubEngine(blocks_total=32, block_size=16, max_batch=1, max_waiting=1, step_delay=0.03)
        self.loop = EngineLoop(self.engine)
        self.loop.start()
        self.worker = Worker(self.loop, CharTokenizer(), "stub", "float32", "cpu", ())
        self.worker.set_health("ok")
        self.server = serve(self.worker, "127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.loop.stop()

    def test_health_and_stats(self):
        status, _, body = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        status, headers, body = self._get("/stats")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        stats = json.loads(body)
        self.assertEqual(stats["contract_version"], "0")
        self.assertEqual(stats["blocks_free"], stats["blocks_total"])

    def test_stream_and_usage(self):
        body = self._complete("hello", 3, stream=True)
        events = _sse(body)
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual(len(chunks), 3)
        self.assertIsNone(chunks[0]["choices"][0]["finish_reason"])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens"], 5)

    def test_non_stream(self):
        status, headers, body = self._post({
            "model": "stub", "prompt": "hi", "max_tokens": 2, "stream": False,
        })
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        chunk = json.loads(body)
        self.assertEqual(chunk["choices"][0]["text"], "AA")
        self.assertEqual(chunk["usage"]["completion_tokens"], 2)

    def test_cached_tokens_rise_on_repeat(self):
        first = json.loads(self._complete("abcdefghijklmnop", 1, stream=False))
        second = json.loads(self._complete("abcdefghijklmnop", 1, stream=False))
        self.assertEqual(first["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertGreater(second["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

    def test_bad_requests(self):
        status, _, body = self._post_raw(b'{"model":')
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["type"], "invalid_request")
        status, _, _ = self._post({"model": "other", "prompt": "x", "max_tokens": 1})
        self.assertEqual(status, 400)
        status, _, _ = self._post({"model": "stub", "prompt": "x", "max_tokens": 1, "temperature": 0.7})
        self.assertEqual(status, 400)

    def test_impossible_request_is_413(self):
        status, _, body = self._post({"model": "stub", "prompt": "x", "max_tokens": 10_000})
        self.assertEqual(status, 413)
        self.assertEqual(json.loads(body)["error"]["type"], "request_too_large")
        stats = json.loads(self._get("/stats")[2])
        self.assertGreaterEqual(stats["counters"]["requests_rejected"], 1)
        self.assertEqual(stats["blocks_free"], stats["blocks_total"])

    def test_full_queue_is_429(self):
        hold = json.dumps({"model": "stub", "prompt": "a", "max_tokens": 40, "stream": True}).encode()
        first = self._open(hold)
        second = self._open(hold)
        status, headers, body = self._post({"model": "stub", "prompt": "c", "max_tokens": 2, "stream": True})
        self.assertEqual(status, 429)
        self.assertEqual(headers.get("Retry-After"), "1")
        self.assertEqual(json.loads(body)["error"]["type"], "queue_full")
        first.close()
        second.close()
        self._wait_idle()

    def test_cancel_returns_blocks(self):
        hold = json.dumps({"model": "stub", "prompt": "a", "max_tokens": 40, "stream": True}).encode()
        resp = self._open(hold)
        self._wait(lambda stats: stats["blocks_free"] < stats["blocks_total"])
        resp.close()
        self._wait_idle()
        stats = json.loads(self._get("/stats")[2])
        self.assertGreaterEqual(stats["counters"]["requests_aborted"], 1)

    def _complete(self, prompt, max_tokens, stream):
        status, _, body = self._post({
            "model": "stub", "prompt": prompt, "max_tokens": max_tokens, "stream": stream,
        })
        self.assertEqual(status, 200, body)
        return body

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()

    def _post(self, payload):
        return self._post_raw(json.dumps(payload).encode())

    def _post_raw(self, raw):
        req = urllib.request.Request(
            self.base + "/v1/completions",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, exc.headers, exc.read()
            finally:
                exc.close()

    def _open(self, raw):
        req = urllib.request.Request(
            self.base + "/v1/completions",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=10)

    def _wait_idle(self):
        self._wait(lambda stats: stats["blocks_free"] == stats["blocks_total"] and stats["requests_running"] == 0 and stats["requests_waiting"] == 0)

    def _wait(self, pred):
        deadline = time.time() + 5
        last = None
        while time.time() < deadline:
            last = json.loads(self._get("/stats")[2])
            if pred(last):
                return last
            time.sleep(0.02)
        self.fail(f"condition not reached: {last}")


def _sse(body: bytes):
    events = []
    for block in body.decode().split("\n\n"):
        if not block:
            continue
        if not block.startswith("data: "):
            raise AssertionError(block)
        events.append(block[len("data: "):])
    return events


if __name__ == "__main__":
    unittest.main()
