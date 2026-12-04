"""Fake model backends. Ollama is faked at its httpx transport; the hosted
APIs are faked under the real anthropic/openai SDKs at their httpx2 transport,
so the SDKs' own request building and response parsing run in every test."""

import json

import anthropic
import httpx
import httpx2
import openai
import pytest

from app.config import settings
from app.providers import anthropic_provider, ollama as ollama_provider, openai_provider
from app.services.pricing import daily_spend


class FakeBackend:
    """Records each request body and the API key it carried; `handler`
    decides the response."""

    def __init__(self, handler):
        self.handler = handler
        self.requests: list[dict] = []
        self.keys: list[str] = []

    def __call__(self, request):
        if request.content:
            self.requests.append(json.loads(request.content))
        auth = request.headers.get("x-api-key") or request.headers.get("authorization", "")
        self.keys.append(auth.removeprefix("Bearer "))
        return self.handler(request)


def ollama_ok(request):
    body = json.loads(request.content)
    return httpx.Response(
        200,
        json={"model": body["model"], "response": " ready ", "prompt_eval_count": 3, "eval_count": 1},
    )


def claude_message(text="Paris.", stop_reason="end_turn", stop_details=None):
    content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if text:
        content.append({"type": "text", "text": text})
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_details": stop_details,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 30},
    }


def openai_response(text="Paris.", status="completed"):
    output = []
    if text:
        output.append({
            "type": "message", "id": "m", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    return {
        "id": "resp_1", "object": "response", "created_at": 1, "model": "gpt-5.5",
        "status": status, "output": output, "parallel_tool_calls": True,
        "tool_choice": "auto", "tools": [],
        "usage": {
            "input_tokens": 10, "output_tokens": 20, "total_tokens": 30,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 15},
        },
    }


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    monkeypatch.setattr(settings, "ROUTING_ENABLED", True)
    monkeypatch.setattr(settings, "SMALL_MODEL", "llama3.2:3b")
    monkeypatch.setattr(settings, "LARGE_MODEL", "phi3:latest")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(settings, "HOSTED_DAILY_BUDGET_USD", 0.0)
    monkeypatch.setattr(settings, "MODEL_PRICES", "")
    monkeypatch.setattr(daily_spend, "total", 0.0)


@pytest.fixture
def ollama(monkeypatch):
    backend = FakeBackend(ollama_ok)
    monkeypatch.setattr(
        ollama_provider,
        "http_client",
        lambda timeout: httpx.AsyncClient(transport=httpx.MockTransport(backend), timeout=timeout),
    )
    return backend


@pytest.fixture
def claude(monkeypatch):
    backend = FakeBackend(lambda request: httpx2.Response(200, json=claude_message()))
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(anthropic_provider, "_server_client", None)
    monkeypatch.setattr(
        anthropic_provider,
        "make_client",
        lambda api_key: anthropic.AsyncAnthropic(
            api_key=api_key,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(backend)),
            max_retries=0,
        ),
    )
    return backend


@pytest.fixture
def gpt(monkeypatch):
    backend = FakeBackend(lambda request: httpx2.Response(200, json=openai_response()))
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(openai_provider, "_server_client", None)
    monkeypatch.setattr(
        openai_provider,
        "make_client",
        lambda api_key: openai.AsyncOpenAI(
            api_key=api_key,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(backend)),
            max_retries=0,
        ),
    )
    return backend
