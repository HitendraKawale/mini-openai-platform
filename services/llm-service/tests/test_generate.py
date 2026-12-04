import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app

SMALL = "llama3.2:3b"
LARGE = "phi3:latest"

client = TestClient(app)


@pytest.mark.parametrize("requested", [None, "auto", LARGE])
def test_every_ollama_request_caps_the_context_window(ollama, requested):
    response = client.post("/generate", json={"prompt": "Say ready", "model": requested})

    assert response.status_code == 200, response.text
    assert ollama.requests[-1]["options"]["num_ctx"] == 4096


def test_easy_prompt_routes_to_small_model(ollama):
    body = client.post("/generate", json={"prompt": "What is the capital of France?"}).json()

    assert body["model_name"] == SMALL
    assert body["provider"] == "ollama"
    assert body["cost_usd"] == 0.0
    assert body["routing"]["decision"] == "routed_small"
    assert body["generated_text"] == "ready"
    assert body["usage"] == {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}


def test_failed_tier_falls_back_to_the_other(ollama):
    def handler(request):
        if b'"llama3.2:3b"' in request.content:
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(200, json={"model": LARGE, "response": "ok"})

    ollama.handler = handler
    body = client.post("/generate", json={"prompt": "Hi"}).json()

    assert body["model_name"] == LARGE
    assert body["routing"]["fallback_used"] is True
    assert "llama3.2:3b is pulled" in body["routing"]["fallback_reason"]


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


def test_liveness_never_calls_a_backend(ollama):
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
def test_readiness_requires_every_routed_local_model(ollama, pulled, expected_status, missing):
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
