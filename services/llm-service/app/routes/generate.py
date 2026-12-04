import logging
import time

from fastapi import APIRouter, HTTPException, Request, status

from app import providers
from app.config import settings
from app.models.generation import GenerationRequest, GenerationResponse
from app.providers import ProviderTimeout, ProviderUnavailable
from app.services.model_router import choose_model, fallback_model
from app.services.pricing import cost_usd, daily_spend

logger = logging.getLogger(__name__)

router = APIRouter(tags=["generation"])


def user_keys(request: Request) -> dict[str, str]:
    """Callers' own provider keys, from request headers. Never logged or stored."""
    keys = {}
    for provider, header in providers.KEY_HEADERS.items():
        value = request.headers.get(header, "").strip()
        if value:
            keys[provider] = value
    return keys


async def run(payload: GenerationRequest, model: str, keys: dict[str, str]) -> providers.Generation:
    # The daily cap protects the server's key; callers' own keys are theirs to spend.
    if providers.key_source(model, keys) == "server" and daily_spend.exhausted():
        raise ProviderUnavailable("The server's daily budget for hosted models is used up.")
    return await providers.generate(
        payload.prompt, model, payload.max_new_tokens, payload.temperature, keys
    )


@router.post("/generate", response_model=GenerationResponse)
async def generate_text(payload: GenerationRequest, request: Request):
    keys = user_keys(request)
    decision = choose_model(
        prompt=payload.prompt,
        requested_model=payload.model,
        small_model=settings.SMALL_MODEL,
        large_model=settings.LARGE_MODEL,
        routing_enabled=settings.ROUTING_ENABLED,
        threshold=settings.ROUTING_THRESHOLD,
    )
    logger.info(
        "model_routing_decision",
        extra={
            "model_name": decision.model,
            "decision": decision.decision,
            "difficulty": decision.difficulty,
        },
    )

    fallback_reason = None
    start_time = time.perf_counter()
    try:
        try:
            result = await run(payload, decision.model, keys)
        except ProviderUnavailable as exc:
            # A fast failure (model missing, no API key, refusal, budget spent)
            # retries on the other tier. A timeout does not: it would double
            # an already long wait.
            fallback = fallback_model(decision.model, settings.SMALL_MODEL, settings.LARGE_MODEL)
            if fallback is None or decision.decision == "explicit":
                raise
            logger.warning(
                "generation_falling_back",
                extra={"model_name": decision.model, "fallback_model": fallback, "reason": str(exc)},
            )
            fallback_reason = str(exc)
            result = await run(payload, fallback, keys)
    except ProviderTimeout as exc:
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, str(exc)) from exc
    except ProviderUnavailable as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc

    served_by = result.model
    source = providers.key_source(served_by, keys)
    cost = cost_usd(served_by, result.input_tokens, result.output_tokens, hosted=source is not None)
    if source == "server":
        daily_spend.add(cost)

    usage = {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.input_tokens + result.output_tokens,
    }
    request.state.token_usage = usage
    request.state.generation_stats = {
        "model": served_by,
        "decision": decision.decision,
        "fallback_used": fallback_reason is not None,
        "duration_seconds": time.perf_counter() - start_time,
        "cost_usd": cost,
    }

    return {
        "generated_text": result.text,
        "model_name": served_by,
        "provider": providers.provider_name(served_by),
        "key_source": source,
        "usage": usage,
        "cost_usd": cost,
        "routing": {
            "decision": decision.decision,
            "difficulty": decision.difficulty,
            "fallback_used": fallback_reason is not None,
            "fallback_reason": fallback_reason,
        },
    }


@router.get("/models")
async def list_models(request: Request):
    """The models a client can pick, and whether each can serve requests now."""
    keys = user_keys(request)
    tiers = {settings.SMALL_MODEL: "small", settings.LARGE_MODEL: "large"}
    names = list(dict.fromkeys([*tiers, *settings.HOSTED_MODELS]))
    return {
        "routing_enabled": settings.ROUTING_ENABLED,
        "models": [
            {
                "id": name,
                "provider": providers.provider_name(name),
                "tier": tiers.get(name),
                "usable": (
                    not providers.is_hosted(name)
                    or providers.provider_name(name) in keys
                    or providers.server_configured(name)
                ),
            }
            for name in names
        ],
    }
