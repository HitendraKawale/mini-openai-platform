import asyncio

import httpx
from fastapi import APIRouter, Response
from qdrant_client import QdrantClient
from starlette.concurrency import run_in_threadpool

from app.config import settings

router = APIRouter()

PROBE_TIMEOUT_SECONDS = 2.0


@router.get("/health")
async def health_check():
    """Liveness: the process is serving. Never calls a dependency."""
    return {"status": "ok", "service": "rag-service"}


async def http_ok(client: httpx.AsyncClient, url: str, require_model: bool = False) -> bool:
    try:
        response = await client.get(url)
        if response.status_code != 200:
            return False
        return response.json().get("model_loaded") is True if require_model else True
    except (httpx.HTTPError, ValueError):
        return False


def qdrant_ok() -> bool:
    try:
        client = QdrantClient(url=settings.QDRANT_URL, timeout=PROBE_TIMEOUT_SECONDS)
        try:
            client.get_collections()
            return True
        finally:
            client.close()
    except Exception:
        return False


async def bounded(awaitable) -> bool:
    try:
        return await asyncio.wait_for(awaitable, timeout=PROBE_TIMEOUT_SECONDS)
    except TimeoutError:
        return False


@router.get("/ready")
async def readiness_check(response: Response):
    """Readiness: probes embedding-service, llm-service and Qdrant in parallel,
    each bounded to two seconds. Never scans or counts the corpus."""
    async with httpx.AsyncClient(timeout=PROBE_TIMEOUT_SECONDS) as client:
        embedding, llm, qdrant = await asyncio.gather(
            bounded(http_ok(client, f"{settings.EMBEDDING_SERVICE_URL}/health", require_model=True)),
            bounded(http_ok(client, f"{settings.LLM_SERVICE_URL}/ready")),
            bounded(run_in_threadpool(qdrant_ok)),
        )

    ready = embedding and llm and qdrant
    response.status_code = 200 if ready else 503
    return {
        "status": "ok" if ready else "not_ready",
        "service": "rag-service",
        "embedding_service": embedding,
        "llm_service": llm,
        "qdrant": qdrant,
    }
