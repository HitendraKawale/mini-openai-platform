import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routes import documents, query
from app.services.semantic_cache import semantic_cache
from app.services.store import vector_store

CHUNK = {
    "document_id": "doc_1",
    "filename": "notes.txt",
    "chunk_id": "doc_1_chunk_0",
    "text": "The violet cabinet holds the token.",
    "score": 0.82,
}

client = TestClient(app)


@pytest.fixture
def stack(monkeypatch):
    """Fake embedding service, LLM service and Qdrant at the route boundary."""
    state = {"chunks": [CHUNK], "cache": None, "stored": [], "threads": set()}

    async def embed_texts(texts):
        return [[0.1] * 384 for _ in texts]

    async def generate_answer(prompt):
        return {
            "generated_text": "In the violet cabinet.",
            "model_name": "phi3:latest",
            "routing": {"decision": "routed_large", "difficulty": 0.62, "fallback_used": False},
        }

    def search(embedding, top_k):
        state["threads"].add(threading.current_thread().name)
        return state["chunks"]

    for module in (query, documents):
        monkeypatch.setattr(module, "embed_texts", embed_texts, raising=False)
    monkeypatch.setattr(query, "generate_answer", generate_answer)
    monkeypatch.setattr(vector_store, "search", search)
    monkeypatch.setattr(vector_store, "add_document_chunks", lambda **kw: None)
    monkeypatch.setattr(semantic_cache, "lookup", lambda q, e, top_k: state["cache"])
    monkeypatch.setattr(semantic_cache, "store", lambda **kw: state["stored"].append(kw))
    monkeypatch.setattr(semantic_cache, "clear", lambda: state.update(cleared=True))
    return state


def test_generated_answer_reports_model_routing_and_sources(stack):
    response = client.post("/query", json={"query": "Where is the token?"})

    body = response.json()
    assert response.status_code == 200, body
    assert body["answer"] == "In the violet cabinet."
    assert body["model"] == "phi3:latest"
    assert body["routing"]["decision"] == "routed_large"
    assert body["cached"] is False
    assert body["sources"][0]["chunk_id"] == "doc_1_chunk_0"
    assert stack["stored"][0]["model"] == "phi3:latest"


def test_vector_search_runs_off_the_event_loop(stack):
    client.post("/query", json={"query": "Where is the token?"})

    assert stack["threads"] and threading.main_thread().name not in stack["threads"]


def test_cache_hit_skips_generation_and_shows_the_match(stack, monkeypatch):
    stack["cache"] = {
        "answer": "cached answer",
        "sources": [],
        "model": "phi3:latest",
        "matched_query": "where is the token",
        "similarity": 0.98,
        "generation_seconds": 3.0,
    }

    async def fail(prompt):
        raise AssertionError("cache hit called the LLM")

    monkeypatch.setattr(query, "generate_answer", fail)
    body = client.post("/query", json={"query": "Where is the token?"}).json()

    assert body["cached"] is True
    assert body["cache_match"] == {"query": "where is the token", "similarity": 0.98}


def test_empty_collection_is_a_clear_400(stack):
    stack["chunks"] = []

    response = client.post("/query", json={"query": "anything"})

    assert response.status_code == 400
    assert "No documents have been indexed" in response.json()["detail"]


def test_qdrant_failure_is_503_not_a_misleading_empty_corpus(stack, monkeypatch):
    def down(*args):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(vector_store, "search", down)
    response = client.post("/retrieve", json={"query": "anything"})

    assert response.status_code == 503
    assert "Qdrant" in response.json()["detail"]


def raise_(exc):
    async def call(*args, **kwargs):
        raise exc

    return call


REQUEST = httpx.Request("POST", "http://llm-service:8001/generate")


@pytest.mark.parametrize(
    "error, expected_status, expected_detail",
    [
        (httpx.ReadTimeout("slow", request=REQUEST), 504, "LLM service timed out."),
        (httpx.ConnectError("refused", request=REQUEST), 502, "LLM service is unavailable."),
        (
            httpx.HTTPStatusError(
                "504",
                request=REQUEST,
                response=httpx.Response(504, json={"detail": "Generation timed out after 120s."}),
            ),
            504,
            "Generation timed out after 120s.",
        ),
        (
            httpx.HTTPStatusError(
                "500", request=REQUEST, response=httpx.Response(500, text="<html>trace</html>")
            ),
            502,
            "LLM service returned HTTP 500.",
        ),
    ],
)
def test_llm_failures_map_to_clear_safe_errors(
    stack, monkeypatch, error, expected_status, expected_detail
):
    monkeypatch.setattr(query, "generate_answer", raise_(error))

    response = client.post("/query", json={"query": "Where is the token?"})

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail


def test_upload_rejects_unsupported_type_and_clears_cache_on_success(stack):
    rejected = client.post("/documents/upload", files={"file": ("a.pdf", b"%PDF", "application/pdf")})
    accepted = client.post("/documents/upload", files={"file": ("a.txt", b"some words", "text/plain")})

    assert rejected.status_code == 400
    assert rejected.json()["detail"] == "Only .txt and .md files are supported."
    assert accepted.status_code == 200
    assert accepted.json()["chunk_count"] == 1
    assert stack.get("cleared") is True


def test_liveness_calls_no_dependency(monkeypatch):
    monkeypatch.setattr(httpx.AsyncClient, "get", lambda *a, **k: pytest.fail("network call"))

    assert client.get("/health").json() == {"status": "ok", "service": "rag-service"}
