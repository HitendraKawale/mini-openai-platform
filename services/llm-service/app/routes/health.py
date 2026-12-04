import asyncio

from fastapi import APIRouter, Response

from app import providers
from app.config import settings
from app.providers import ollama
from app.services.pricing import daily_spend

router = APIRouter()


@router.get("/health")
async def health_check():
    """Liveness: the process is serving. Never calls a model backend."""
    return {"status": "ok", "service": "llm-service"}


@router.get("/ready")
async def readiness_check(response: Response):
    """Readiness: every routed Ollama model is pulled.

    Hosted tiers never block readiness: without a key (the caller's or the
    server's), or once the server's daily budget is spent, their requests fall
    back to the local tier. `hosted_models` reports whether the server has a key.
    """
    tiers = [settings.LARGE_MODEL]
    if settings.ROUTING_ENABLED:
        tiers.append(settings.SMALL_MODEL)
    local = sorted({m for m in tiers if not providers.is_hosted(m)})
    hosted = sorted({m for m in tiers if providers.is_hosted(m)})

    available: list[str] = []
    if local:
        try:
            available = await asyncio.wait_for(
                ollama.list_models(), timeout=settings.READINESS_TIMEOUT_SECONDS
            )
        except TimeoutError:
            available = []
    missing = [m for m in local if m not in available]

    ready = not missing
    response.status_code = 200 if ready else 503
    return {
        "status": "ok" if ready else "not_ready",
        "service": "llm-service",
        "routing_enabled": settings.ROUTING_ENABLED,
        "ollama_reachable": bool(available) if local else None,
        "missing_models": missing,
        "hosted_models": {model: providers.server_configured(model) for model in hosted},
        "hosted_spend_today_usd": round(daily_spend.total, 6),
    }
