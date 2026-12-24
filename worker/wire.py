import json

CONTRACT_VERSION = "0"

TYPE_INVALID = "invalid_request"
TYPE_TOO_LARGE = "request_too_large"
TYPE_QUEUE_FULL = "queue_full"
TYPE_UNAVAILABLE = "unavailable"
TYPE_INTERNAL = "internal_error"


class BadRequest(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


def parse_completion(raw: bytes) -> dict:
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadRequest(f"body could not be read: {exc}") from exc
    if not isinstance(body, dict):
        raise BadRequest("body must be an object")

    model = _string(body, "model", nonempty=True)
    prompt = _string(body, "prompt", nonempty=False)
    max_tokens = _int(body, "max_tokens", minimum=1)
    stream = False
    if "stream" in body:
        if not isinstance(body["stream"], bool):
            raise BadRequest("stream must be a bool")
        stream = body["stream"]
    if "temperature" in body and not _is_zero(body["temperature"]):
        raise BadRequest("temperature must be 0")
    user = ""
    if "user" in body:
        user = _string(body, "user", nonempty=False)
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": stream,
        "user": user,
    }


def chunk_payload(request_id, created, model, text, finish_reason=None, usage=None) -> dict:
    choice = {"index": 0, "text": text, "finish_reason": finish_reason}
    payload = {
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [choice],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def sse_data(payload) -> bytes:
    if payload == "[DONE]":
        return b"data: [DONE]\n\n"
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n\n"


def error_body(kind, message) -> bytes:
    return json.dumps({"error": {"type": kind, "message": message}}, separators=(",", ":")).encode("utf-8")


def usage(prompt_tokens, completion_tokens, cached_tokens) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }


def _string(body, key, nonempty):
    if key not in body:
        raise BadRequest(f"{key} is required")
    value = body[key]
    if not isinstance(value, str):
        raise BadRequest(f"{key} must be a string")
    if nonempty and value == "":
        raise BadRequest(f"{key} must be non-empty")
    return value


def _int(body, key, minimum):
    if key not in body:
        raise BadRequest(f"{key} is required")
    value = body[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadRequest(f"{key} must be an integer")
    if value < minimum:
        raise BadRequest(f"{key} must be >= {minimum}")
    return value


def _is_zero(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value == 0
