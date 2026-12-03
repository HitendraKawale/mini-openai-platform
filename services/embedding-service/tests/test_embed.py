import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest

from app.main import app
from app.services.embedding_registry import embedding_registry


class SlowModel:
    """Blocks inside encode() until released, like a long CPU inference."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def encode(self, texts, **kwargs):
        self.started.set()
        self.release.wait(2)
        self.finished.set()
        return SimpleNamespace(tolist=lambda: [[0.1] * 384 for _ in texts])


@pytest.fixture
def model(monkeypatch):
    fake = SlowModel()
    monkeypatch.setattr(embedding_registry, "model", fake)
    return fake


def test_health_answers_while_inference_is_running(model):
    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            pending = asyncio.create_task(client.post("/embed", json={"input": ["a", "b"]}))
            assert await asyncio.to_thread(model.started.wait, 5)

            health = await client.get("/health")
            assert health.status_code == 200
            assert not model.finished.is_set(), "health waited for inference"

            model.release.set()
            return await pending

    response = asyncio.run(scenario())

    assert response.status_code == 200
    body = response.json()
    assert len(body["data"]) == 2
    assert body["usage"] == {"input_count": 2, "embedding_dimensions": 384}
