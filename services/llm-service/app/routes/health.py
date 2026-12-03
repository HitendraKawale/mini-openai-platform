import asyncio

from fastapi import APIRouter, Response

from app.config import settings
from app.services.ollama_client import ollama_client

router = APIRouter()


@router.get("/health")
async def health_check():
    """Liveness: the process is serving. Never calls Ollama."""
    return {"status": "ok", "service": "llm-service"}


@router.get("/ready")
async def readiness_check(response: Response):
    """Readiness: Ollama is reachable and every configured model is pulled."""
    try:
        available = await asyncio.wait_for(
            ollama_client.list_models(), timeout=settings.READINESS_TIMEOUT_SECONDS
        )
    except TimeoutError:
        available = []

    required = {settings.OLLAMA_LARGE_MODEL}
    if settings.ROUTING_ENABLED:
        required.add(settings.OLLAMA_SMALL_MODEL)
    missing = sorted(required.difference(available))

    ready = not missing
    response.status_code = 200 if ready else 503
    return {
        "status": "ok" if ready else "not_ready",
        "service": "llm-service",
        "ollama_reachable": bool(available),
        "routing_enabled": settings.ROUTING_ENABLED,
        "missing_models": missing,
    }
