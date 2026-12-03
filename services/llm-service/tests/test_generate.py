import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

SMALL = settings.OLLAMA_SMALL_MODEL
LARGE = settings.OLLAMA_LARGE_MODEL


@pytest.fixture
def ollama(monkeypatch):
    """Route the service's outbound httpx calls to a fake Ollama.

    `ollama.handler` decides each response; `ollama.requests` records what
    the service sent.
    """

    class FakeOllama:
        requests: list[dict] = []

        @staticmethod
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "response": " ready ",
                    "prompt_eval_count": 3,
                    "eval_count": 1,
                },
            )

    fake = FakeOllama()
    real_client = httpx.AsyncClient

    def transport(request: httpx.Request) -> httpx.Response:
        if request.content:
            fake.requests.append(json.loads(request.content))
        return fake.handler(request)

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(transport), **kwargs),
    )
    monkeypatch.setattr(settings, "ROUTING_ENABLED", True)
    return fake


client = TestClient(app)


@pytest.mark.parametrize("requested", [None, "auto", LARGE])
def test_every_request_caps_the_context_window(ollama, requested):
    response = client.post("/generate", json={"prompt": "Say ready", "model": requested})

    assert response.status_code == 200, response.text
    assert ollama.requests[-1]["options"]["num_ctx"] == 4096


def test_easy_prompt_routes_to_small_model(ollama):
    response = client.post("/generate", json={"prompt": "What is the capital of France?"})

    body = response.json()
    assert body["model_name"] == SMALL
    assert body["routing"]["decision"] == "routed_small"
    assert body["generated_text"] == "ready"
    assert body["usage"] == {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}


def test_failed_tier_falls_back_to_the_other(ollama):
    def handler(request):
        body = json.loads(request.content)
        if body["model"] == SMALL:
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(200, json={"model": body["model"], "response": "ok"})

    ollama.handler = handler
    response = client.post("/generate", json={"prompt": "Hi"})

    assert response.status_code == 200
    assert response.json()["model_name"] == LARGE
    assert response.json()["routing"]["fallback_used"] is True


def test_explicit_model_never_falls_back(ollama):
    ollama.handler = lambda request: httpx.Response(404, json={"error": "missing"})

    response = client.post("/generate", json={"prompt": "Hi", "model": LARGE})

    assert response.status_code == 502
    assert "Ollama is unavailable" in response.json()["detail"]
    assert len(ollama.requests) == 1


def test_timeout_is_504_and_does_not_retry_other_tier(ollama):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    ollama.handler = handler
    response = client.post("/generate", json={"prompt": "Hi"})

    assert response.status_code == 504
    assert "timed out" in response.json()["detail"]
    assert len(ollama.requests) == 1


def test_liveness_never_calls_ollama(ollama):
    ollama.handler = lambda request: pytest.fail("liveness called Ollama")

    assert client.get("/health").status_code == 200


@pytest.mark.parametrize(
    "pulled, expected_status, missing",
    [
        ([SMALL, LARGE], 200, []),
        ([LARGE], 503, [SMALL]),
        ([], 503, sorted([SMALL, LARGE])),
    ],
)
def test_readiness_requires_every_routed_model(ollama, pulled, expected_status, missing):
    ollama.handler = lambda request: httpx.Response(
        200, json={"models": [{"name": name} for name in pulled]}
    )

    response = client.get("/ready")

    assert response.status_code == expected_status
    assert response.json()["missing_models"] == missing


def test_readiness_is_bounded_when_ollama_hangs(ollama):
    def handler(request):
        raise httpx.ConnectTimeout("hang", request=request)

    ollama.handler = handler
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["ollama_reachable"] is False
