import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.middleware.rate_limit import RateLimitMiddleware
from app.services.cache import TTLCache, gateway_cache

AUTH = {"Authorization": "Bearer dev-secret-key"}

LLM_RESULT = {
    "generated_text": "Paris.",
    "model_name": "llama3.2:3b",
    "usage": {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9},
    "routing": {"decision": "routed_small", "difficulty": 0.05, "fallback_used": False},
}


@pytest.fixture
def downstream(monkeypatch):
    """Fake the internal services behind the gateway."""

    class Fake:
        calls: list[tuple[str, dict]] = []

        @staticmethod
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=LLM_RESULT)

    fake = Fake()
    real_client = httpx.AsyncClient

    def transport(request):
        body = json.loads(request.content) if request.headers.get("content-type") == "application/json" and request.content else None
        fake.calls.append((request.url.path, body))
        return fake.handler(request)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport), **kwargs),
    )
    monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS", 1000)
    gateway_cache.store.clear()
    return fake


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def chat(client, headers_extra=None, **overrides):
    body = {"messages": [{"role": "user", "content": "Capital of France?"}], **overrides}
    return client.post("/v1/chat/completions", headers={**AUTH, **(headers_extra or {})}, json=body)


def test_chat_response_matches_openai_schema(client, downstream):
    body = chat(client).json()

    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int)
    assert body["model"] == "llama3.2:3b"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Paris."}
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
    assert body["routing"]["decision"] == "routed_small"


def test_multi_turn_chat_keeps_system_and_history(client, downstream):
    chat(
        client,
        messages=[
            {"role": "system", "content": "Answer in one word."},
            {"role": "user", "content": "Capital of France?"},
        ],
    )

    prompt = downstream.calls[-1][1]["prompt"]
    assert prompt == "System: Answer in one word.\n\nUser: Capital of France?\n\nAssistant:"


def test_only_deterministic_chat_is_cached(client, downstream):
    chat(client, temperature=0.7)
    chat(client, temperature=0.7)
    assert len(downstream.calls) == 2

    chat(client, temperature=0)
    chat(client, temperature=0)
    assert len(downstream.calls) == 3


@pytest.mark.parametrize(
    "headers, detail",
    [
        ({}, "Authorization header missing"),
        ({"Authorization": "Token abc"}, "Authorization header must be 'Bearer <key>'"),
        ({"Authorization": "Bearer wrong"}, "Invalid API key"),
    ],
)
def test_requests_without_a_valid_key_are_rejected(client, downstream, headers, detail):
    response = client.post("/v1/rag/query", headers=headers, json={"query": "q"})

    assert response.status_code == 401
    assert response.json()["detail"] == detail
    assert downstream.calls == []


@pytest.mark.parametrize(
    "downstream_response, expected_status, expected_detail",
    [
        (httpx.Response(400, json={"detail": "Only .txt and .md files are supported."}), 400, "Only .txt and .md files are supported."),
        (httpx.Response(504, json={"detail": "Generation timed out after 120s."}), 504, "Generation timed out after 120s."),
        (httpx.Response(500, text="Traceback (most recent call last): secret"), 502, "RAG service returned HTTP 500."),
    ],
)
def test_downstream_errors_pass_through_only_safe_details(
    client, downstream, downstream_response, expected_status, expected_detail
):
    downstream.handler = lambda request: downstream_response

    response = client.post("/v1/rag/query", headers=AUTH, json={"query": "q"})

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail


@pytest.mark.parametrize(
    "error, expected_status, expected_detail",
    [
        (httpx.ReadTimeout, 504, "RAG service timed out."),
        (httpx.ConnectError, 502, "RAG service is unavailable."),
    ],
)
def test_unreachable_downstream(client, downstream, error, expected_status, expected_detail):
    def handler(request):
        raise error("boom", request=request)

    downstream.handler = handler
    response = client.post("/v1/rag/query", headers=AUTH, json={"query": "q"})

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail


def test_upload_over_limit_is_rejected_before_forwarding(client, downstream, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 10)

    response = client.post(
        "/v1/documents/upload", headers=AUTH, files={"file": ("a.txt", b"x" * 11, "text/plain")}
    )

    assert response.status_code == 413
    assert downstream.calls == []


def test_rate_limit_sets_retry_after_per_key(client, downstream, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(settings, "API_KEYS", frozenset({"key-a", "key-b"}))
    clock = [1000.0]
    monkeypatch.setattr("app.middleware.rate_limit.time.monotonic", lambda: clock[0])

    def call(key):
        return client.post(
            "/v1/rag/query", headers={"Authorization": f"Bearer {key}"}, json={"query": "q"}
        )

    assert call("key-a").status_code == 200
    clock[0] += 15
    assert call("key-a").status_code == 200

    limited = call("key-a")
    assert limited.status_code == 429
    assert limited.headers["Retry-After"] == "45"
    assert limited.json()["detail"] == "Rate limit exceeded. Retry in 45 seconds."

    assert call("key-b").status_code == 200, "keys must not share a bucket"

    clock[0] += 45
    assert call("key-a").status_code == 200, "window should have rolled over"


def test_health_and_metrics_are_never_rate_limited(client, downstream, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS", 0)

    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_metrics_label_unknown_paths_as_unmatched(client, downstream):
    client.get("/wp-admin/setup.php")

    metrics = client.get("/metrics").text
    assert 'path="unmatched"' in metrics
    assert "wp-admin" not in metrics


def test_response_cache_evicts_oldest_beyond_capacity():
    cache = TTLCache(max_entries=2)
    for key in ("a", "b", "c"):
        cache.set(key, key, ttl_seconds=60)

    assert cache.get("a") is None
    assert cache.get("c") == "c"


def test_provider_key_headers_are_forwarded_and_nothing_else(client, downstream):
    seen = []

    def handler(request):
        seen.append(dict(request.headers))
        return httpx.Response(200, json={**LLM_RESULT, "cost_usd": 0.00002, "key_source": "user"})

    downstream.handler = handler
    body = chat(client, headers_extra={"X-Anthropic-Api-Key": "sk-ant-user"}).json()

    forwarded = seen[-1]
    assert forwarded["x-anthropic-api-key"] == "sk-ant-user"
    assert "authorization" not in forwarded, "the gateway key must not travel downstream"
    assert body["cost_usd"] == 0.00002
    assert body["key_source"] == "user"


@pytest.mark.parametrize("bad", ["has space", "x" * 257, "semi;colon"])
def test_malformed_provider_key_is_rejected_before_any_call(client, downstream, bad):
    response = client.post(
        "/v1/rag/query", headers={**AUTH, "X-OpenAI-Api-Key": bad}, json={"query": "q"}
    )

    assert response.status_code == 400
    assert "x-openai-api-key is malformed" in response.json()["detail"]
    assert bad not in response.text
    assert downstream.calls == []


def test_cached_chat_is_not_shared_between_callers_with_and_without_keys(client, downstream):
    chat(client, temperature=0, headers_extra={"X-Anthropic-Api-Key": "sk-ant-a"})
    chat(client, temperature=0)
    chat(client, temperature=0, headers_extra={"X-Anthropic-Api-Key": "sk-ant-b"})

    assert len(downstream.calls) == 2, "same key providers share a cache entry; none vs some do not"


def test_rag_model_choice_is_forwarded(client, downstream):
    client.post("/v1/rag/query", headers=AUTH, json={"query": "q", "model": "gpt-5.5"})

    assert downstream.calls[-1] == ("/query", {"query": "q", "top_k": 3, "model": "gpt-5.5"})


def test_model_list_is_openai_shaped(client, downstream):
    downstream.handler = lambda request: httpx.Response(200, json={
        "routing_enabled": True,
        "models": [{"id": "claude-haiku-5-5", "provider": "anthropic", "tier": "large", "usable": False}],
    })

    body = client.get("/v1/models", headers=AUTH).json()

    assert body == {"object": "list", "data": [{
        "id": "claude-haiku-5-5", "object": "model", "created": 0,
        "owned_by": "anthropic", "tier": "large", "usable": False,
    }]}
