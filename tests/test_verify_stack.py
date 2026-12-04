import importlib.util
import json
from pathlib import Path

import httpx

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_stack.py"
spec = importlib.util.spec_from_file_location("verify_stack", SCRIPT)
verify_stack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_stack)


def fake_gateway(rag_calls=None, status_override=None):
    """A minimal in-memory gateway that behaves like a healthy stack."""
    uploaded = {}
    rag_calls = [] if rag_calls is None else rag_calls

    def handler(request: httpx.Request) -> httpx.Response:
        if status_override:
            return httpx.Response(status_override, headers={"Retry-After": "12"}, json={})
        if request.headers["authorization"] == "Bearer wrong":
            return httpx.Response(401, json={"detail": "Invalid API key"})
        path = request.url.path
        if path == "/v1/embeddings":
            return httpx.Response(200, json={"data": [{"embedding": [0.0] * 384}]})
        if path == "/v1/documents/upload":
            uploaded["text"] = request.content.decode(errors="ignore")
            return httpx.Response(200, json={"document_id": "doc_1", "chunk_count": 1})
        if path == "/v1/chat/completions":
            prompt = json.loads(request.content)["messages"][0]["content"]
            hard = prompt == verify_stack.HARD_PROMPT
            return httpx.Response(200, json={
                "model": "phi3:latest" if hard else "llama3.2:3b",
                "choices": [{"message": {"content": "ok"}}],
                "routing": {"decision": "routed_large" if hard else "routed_small",
                            "difficulty": 0.5 if hard else 0.05, "fallback_used": False},
            })
        if path == "/v1/rag/query":
            rag_calls.append(1)
            return httpx.Response(200, json={
                "answer": "In a violet cabinet.", "model": "phi3:latest",
                "sources": [{"document_id": "doc_1"}], "cached": len(rag_calls) > 1,
            })
        raise AssertionError(f"unexpected path {path}")

    return httpx.Client(base_url="http://gateway", transport=httpx.MockTransport(handler))


def test_all_checks_pass_against_a_healthy_stack():
    rag_calls = []
    results = verify_stack.run_checks(fake_gateway(rag_calls), "key")

    assert [r["passed"] for r in results] == [True] * 7, results
    assert len(rag_calls) == 2


def test_rate_limit_fails_the_run_and_says_when_to_retry():
    results = verify_stack.run_checks(fake_gateway(status_override=429), "key")

    assert results[-1]["passed"] is False
    assert len(results) <= 2


def test_refuses_to_run_against_the_users_collection(monkeypatch, capsys):
    monkeypatch.setattr(verify_stack, "rag_collection", lambda: "rag_chunks")
    monkeypatch.setattr("sys.argv", ["verify_stack.py"])

    assert verify_stack.main() == 2
    assert "make verify-up" in capsys.readouterr().err
