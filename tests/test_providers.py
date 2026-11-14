"""Tests for multi-provider failover, health tracking and secure key storage."""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.llm.engine import LLMEngine
from desk_buddy.llm.providers import (
    Provider,
    ProviderManager,
    ProviderRequestError,
    classify_http_error,
    model_supports_images,
)


def test_error_classification():
    assert classify_http_error(402, "insufficient_quota").kind == "quota_exhausted"
    assert classify_http_error(429, "too many requests").kind == "rate_limited"
    assert classify_http_error(503, "service unavailable").kind == "transient"
    assert classify_http_error(401, "bad key").kind == "auth_error"
    assert classify_http_error(400, "invalid request").kind == "request_error"
    assert (
        classify_http_error(400, "tools are not supported").kind
        == "unsupported_feature"
    )


def _manager(tmp_path, providers, priority=None):
    return ProviderManager(
        providers,
        priority=priority,
        overrides_path=tmp_path / "providers.json",
        keys_path=tmp_path / "keys.json",
    )


def test_quota_failure_switches_and_cooldown_recovers(tmp_path):
    first = Provider(
        id="first", name="First", type="openai_compatible",
        base_url="http://first.invalid", models=["m1"], api_key="k1", priority=0,
    )
    second = Provider(
        id="second", name="Second", type="openai_compatible",
        base_url="http://second.invalid", models=["m2"], api_key="k2", priority=1,
    )
    manager = _manager(tmp_path, [first, second], ["first", "second"])

    assert [p.id for p in manager.ordered()] == ["first", "second"]
    manager.mark_failure(
        first, ProviderRequestError("quota", kind="quota_exhausted")
    )

    assert first.status == "quota_exhausted"
    assert [p.id for p in manager.ordered()] == ["second"]

    manager.clear_cooldowns()
    assert [p.id for p in manager.ordered()] == ["first", "second"]


def test_request_error_does_not_disable_provider(tmp_path):
    provider = Provider(
        id="only", name="Only", type="openai_compatible",
        base_url="http://only.invalid", models=["m"], api_key="k", priority=0,
    )
    manager = _manager(tmp_path, [provider])

    manager.mark_failure(provider, ProviderRequestError("bad", kind="request_error"))

    assert provider.status == "available"
    assert [p.id for p in manager.ordered()] == ["only"]


def test_api_key_is_stored_securely_and_masked(tmp_path):
    provider = Provider(
        id="secure", name="Secure", type="openai_compatible",
        base_url="http://secure.invalid", models=["m"], api_key="", priority=0,
    )
    manager = _manager(tmp_path, [provider])

    assert manager.set_api_key("secure", "sk-super-secret-1234") is True
    assert provider.masked_key.endswith("1234")
    assert "super-secret" not in provider.masked_key

    keys_path = tmp_path / "keys.json"
    stored = json.loads(keys_path.read_text())
    assert stored["secure"] == "sk-super-secret-1234"
    assert oct(keys_path.stat().st_mode & 0o777) == "0o600"

    manager.save_configuration()
    overrides_text = (tmp_path / "providers.json").read_text()
    assert "sk-super-secret-1234" not in overrides_text
    assert "secure" in overrides_text


def test_environment_key_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("DESK_BUDDY_TEST_KEY", "from-env")
    provider = Provider(
        id="env", name="Env", type="openai_compatible",
        base_url="http://env.invalid", models=["m"],
        api_key_env="DESK_BUDDY_TEST_KEY", priority=0,
    )
    manager = _manager(tmp_path, [provider])
    assert provider.api_key == "from-env"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        self.server.requests.append(payload)
        if self.server.status != 200:
            body = json.dumps(
                {"error": {"message": self.server.error_message}}
            ).encode()
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps(
            {"choices": [{"message": {"content": self.server.reply}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server_factory():
    servers = []

    def make(status=200, reply="ok", error_message="error"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.status = status
        server.reply = reply
        server.error_message = error_message
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        return server

    try:
        yield make
    finally:
        for server, thread in servers:
            server.shutdown()
            thread.join(timeout=2)


def _engine_for(manager):
    engine = LLMEngine(provider_manager=manager)
    # Skip startup probing; these tests exercise only the HTTP failover path.
    engine._initialized = True
    return engine


def test_engine_switches_after_quota_error(tmp_path, server_factory):
    first = server_factory(429, error_message="rate limit exceeded")
    second = server_factory(200, reply="from the second provider")

    manager = _manager(
        tmp_path,
        [
            Provider(
                id="first", name="First", type="openai_compatible",
                base_url=f"http://127.0.0.1:{first.server_port}/v1",
                models=["m1"], api_key="k1", priority=0,
            ),
            Provider(
                id="second", name="Second", type="openai_compatible",
                base_url=f"http://127.0.0.1:{second.server_port}/v1",
                models=["m2"], api_key="k2", priority=1,
            ),
        ],
        ["first", "second"],
    )
    engine = _engine_for(manager)

    reply = engine.generate([{"role": "user", "content": "hello"}])

    assert reply == "from the second provider"
    assert engine.last_provider_used == "second"
    assert manager.last_switch_from == "first"
    assert manager.last_switch_to == "second"
    assert manager.get("first").status == "rate_limited"
    assert len(first.requests) == 1
    assert len(second.requests) == 1


def test_engine_does_not_switch_for_request_error(tmp_path, server_factory):
    first = server_factory(400, error_message="invalid request")
    second = server_factory(200, reply="should not be used")

    manager = _manager(
        tmp_path,
        [
            Provider(
                id="first", name="First", type="openai_compatible",
                base_url=f"http://127.0.0.1:{first.server_port}/v1",
                models=["m1"], api_key="k1", priority=0,
            ),
            Provider(
                id="second", name="Second", type="openai_compatible",
                base_url=f"http://127.0.0.1:{second.server_port}/v1",
                models=["m2"], api_key="k2", priority=1,
            ),
        ],
        ["first", "second"],
    )
    engine = _engine_for(manager)

    assert engine.generate([{"role": "user", "content": "hello"}]) is None
    assert len(first.requests) == 1
    assert second.requests == []
    assert manager.get("first").status == "available"


def test_active_provider_and_status_snapshot(tmp_path):
    first = Provider(
        id="first", name="First", type="openai_compatible",
        base_url="http://first.invalid", models=["m1"], api_key="k1", priority=0,
    )
    manager = _manager(tmp_path, [first])

    info = manager.active_info()
    assert info["provider"] == "First"
    assert info["model"] == "m1"
    assert info["available"] is True

    rows = manager.statuses()
    assert rows[0]["id"] == "first"
    assert rows[0]["active"] is True
    assert rows[0]["masked_key"] == "••••"
    assert "api_key" not in rows[0]


def test_image_capability_is_conservative_and_overridable():
    # Local text-only models must not receive image messages.
    assert model_supports_images("qwen3.5:4b") is False
    assert model_supports_images("llama3.2:1b-instruct-q4_K_M") is False
    assert model_supports_images("gemma3:1b") is False
    # Known vision models do.
    assert model_supports_images("llava:7b") is True
    assert model_supports_images("qwen2.5-vl:7b") is True
    assert model_supports_images("gemma3:4b") is True

    provider = Provider(
        id="vision", name="Vision", type="openai_compatible",
        base_url="http://vision.invalid", models=["text-only"],
        api_key="k", supports_images=True,
    )
    assert provider.accepts_images("text-only") is True
    provider.supports_images = False
    assert provider.accepts_images("llava:7b") is False
