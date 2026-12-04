import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routes import health

client = TestClient(app)


@pytest.mark.parametrize(
    "model_loaded, llm_status, qdrant_up, expected",
    [
        (True, 200, True, 200),
        (False, 200, True, 503),
        (True, 503, True, 503),
        (True, 200, False, 503),
    ],
)
def test_readiness_requires_every_dependency(
    monkeypatch, model_loaded, llm_status, qdrant_up, expected
):
    async def get(self, url, **kwargs):
        if url.endswith("/health"):
            return httpx.Response(200, json={"model_loaded": model_loaded})
        return httpx.Response(llm_status, json={})

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(health, "qdrant_ok", lambda: qdrant_up)

    response = client.get("/ready")

    assert response.status_code == expected
    assert response.json()["qdrant"] is qdrant_up
