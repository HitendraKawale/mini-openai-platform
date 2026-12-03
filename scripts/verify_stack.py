"""End-to-end smoke test of the running stack, through the public gateway.

Uploads one synthetic document with a unique made-up fact, then checks auth,
embeddings, routing to both model tiers, grounded RAG generation, and a
semantic-cache hit. Writes a JSON report with per-step timings.

It writes to the vector store, so it refuses to run unless rag-service is
using the throwaway collections that `make verify-up` selects.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

VERIFY_COLLECTION = "portfolio_verify_chunks"
EASY_PROMPT = "Reply with the single word: ready"
HARD_PROMPT = "Explain step by step why HNSW trades recall for speed, and compare it with IVF."


class CheckFailed(Exception):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def rag_collection() -> str | None:
    try:
        env = subprocess.check_output(
            ["docker", "inspect", "--format", "{{json .Config.Env}}", "mini-openai-rag-service"],
            text=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    for item in json.loads(env):
        name, _, value = item.partition("=")
        if name == "QDRANT_COLLECTION_NAME":
            return value
    return None


def run_checks(client: httpx.Client, api_key: str) -> list[dict]:
    auth = {"Authorization": f"Bearer {api_key}"}
    marker = f"Station-{uuid.uuid4().hex[:12]}"
    fact = f"{marker} stores its emergency access token in a violet cabinet."
    question = {"query": f"Where does {marker} store its emergency access token?", "top_k": 1}
    state: dict = {}

    def unauthenticated():
        response = client.post("/v1/embeddings", json={"input": "x"}, headers={"Authorization": "Bearer wrong"})
        require(response.status_code == 401, f"expected 401, got {response.status_code}")

    def embeddings():
        body = call("/v1/embeddings", json={"input": fact})
        require(len(body["data"][0]["embedding"]) == 384, "expected a 384-dim embedding")

    def upload():
        body = call("/v1/documents/upload", files={"file": (f"{marker}.txt", fact.encode(), "text/plain")})
        state["document_id"] = body["document_id"]

    def chat_routes(prompt: str, decision: str):
        def check():
            body = call(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "temperature": 0},
            )
            routing = body["routing"]
            require(routing["decision"] == decision, f"expected {decision}, got {routing['decision']}")
            require(not routing["fallback_used"], "unexpected fallback to the other tier")
            require(body["choices"][0]["message"]["content"].strip() != "", "empty answer")
            return {"model": body["model"], "difficulty": routing["difficulty"]}

        return check

    def rag_generated():
        body = call("/v1/rag/query", json=question)
        require(body["cached"] is False, "first query should not be cached")
        require(body["sources"][0]["document_id"] == state["document_id"], "wrong source retrieved")
        require("violet" in body["answer"].lower(), "answer does not contain the uploaded fact")
        state["answer"] = body["answer"]
        return {"model": body["model"], "answer": body["answer"]}

    def rag_cached():
        body = call("/v1/rag/query", json=question)
        require(body["cached"] is True, "repeat query missed the semantic cache")
        require(body["answer"] == state["answer"], "cached answer differs")

    def call(path: str, **kwargs) -> dict:
        response = client.post(path, headers=auth, **kwargs)
        if response.status_code == 429:
            raise CheckFailed(f"rate limited; retry after {response.headers.get('Retry-After')}s")
        require(response.status_code == 200, f"HTTP {response.status_code}")
        return response.json()

    steps = [
        ("rejects invalid key", unauthenticated),
        ("embeddings", embeddings),
        ("upload document", upload),
        ("easy prompt -> small model", chat_routes(EASY_PROMPT, "routed_small")),
        ("hard prompt -> large model", chat_routes(HARD_PROMPT, "routed_large")),
        ("RAG answer from upload", rag_generated),
        ("RAG repeat served from cache", rag_cached),
    ]

    results = []
    for name, check in steps:
        started = time.perf_counter()
        record = {"check": name, "passed": False}
        try:
            record.update(check() or {})
            record["passed"] = True
        except (CheckFailed, httpx.HTTPError, KeyError, IndexError) as exc:
            record["error"] = str(exc) if isinstance(exc, CheckFailed) else type(exc).__name__
        record["seconds"] = round(time.perf_counter() - started, 3)
        results.append(record)
        if not record["passed"]:
            break
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--report", default="verification-report.json")
    args = parser.parse_args()

    if rag_collection() != VERIFY_COLLECTION:
        print(
            f"Refusing to write test data: rag-service is not using {VERIFY_COLLECTION}. "
            "Start the stack with `make verify-up` first.",
            file=sys.stderr,
        )
        return 2

    api_key = os.environ.get("API_GATEWAY_API_KEY", "dev-secret-key")
    with httpx.Client(base_url=args.base_url, timeout=150, trust_env=False) as client:
        results = run_checks(client, api_key)

    passed = len(results) == 7 and all(r["passed"] for r in results)
    Path(args.report).write_text(json.dumps({"passed": passed, "checks": results}, indent=2) + "\n")

    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        detail = r.get("model") or r.get("error") or ""
        print(f"{status}  {r['check']:<30} {r['seconds']:>7.2f}s  {detail}")
    print(f"\nReport: {args.report}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
