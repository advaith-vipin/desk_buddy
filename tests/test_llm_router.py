"""Tests for the OpenAI-compatible router path (mocked locally)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from desk_buddy.llm.engine import LLMEngine


class _RouterHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        self.server.requests.append(
            (self.path, self.headers.get("Authorization"), payload)
        )
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in ("Hel", "lo"):
                event = {"choices": [{"delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            body = json.dumps(
                {"choices": [{"message": {"content": "Hi there!"}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


@pytest.fixture
def router():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RouterHandler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)


def _engine(server):
    engine = LLMEngine(
        backend="openai_compatible",
        openai_base_url=f"http://127.0.0.1:{server.server_port}/v1",
        openai_api_key="test-key",
        openai_model="test/model",
        fast_model="test-fallback",
    )
    # Skip Ollama probing: these tests exercise only the router path.
    engine._initialized = True
    return engine


def test_stream_from_openai_compatible_router(router):
    engine = _engine(router)
    chunks = []

    reply = engine.generate_stream(
        [{"role": "user", "content": "hi"}], on_token=chunks.append
    )

    assert reply == "Hello"
    assert chunks == ["Hel", "lo"]
    path, auth, payload = router.requests[0]
    assert path == "/v1/chat/completions"
    assert auth == "Bearer test-key"
    assert payload["model"] == "test/model"
    assert payload["stream"] is True
    # Thinking must be off for latency: routers treat "none" as non-thinking.
    assert payload["reasoning_effort"] == "none"


def test_non_streaming_from_openai_compatible_router(router):
    engine = _engine(router)

    reply = engine.generate([{"role": "user", "content": "hi"}])

    assert reply == "Hi there!"
    _, _, payload = router.requests[0]
    assert payload["stream"] is False
    assert payload["reasoning_effort"] == "none"
