import logging
import time

import httpx
from fastapi import APIRouter, HTTPException, Request, status

from app.config import settings
from app.models.generation import GenerationRequest, GenerationResponse
from app.services.model_router import choose_model, fallback_model
from app.services.ollama_client import ollama_client

logger = logging.getLogger(__name__)

router = APIRouter(tags=["generation"])


@router.post("/generate", response_model=GenerationResponse)
async def generate_text(payload: GenerationRequest, request: Request):
    decision = choose_model(
        prompt=payload.prompt,
        requested_model=payload.model,
        small_model=settings.OLLAMA_SMALL_MODEL,
        large_model=settings.OLLAMA_LARGE_MODEL,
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

    async def run(model: str) -> dict:
        return await ollama_client.generate(
            prompt=payload.prompt,
            model=model,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
        )

    fallback_used = False
    start_time = time.perf_counter()
    try:
        try:
            result = await run(decision.model)
        except httpx.TimeoutException:
            # Retrying on the other tier would double an already long wait.
            raise
        except httpx.HTTPError:
            fallback = fallback_model(
                decision.model,
                settings.OLLAMA_SMALL_MODEL,
                settings.OLLAMA_LARGE_MODEL,
            )
            if fallback is None or decision.decision == "explicit":
                raise
            logger.warning(
                "generation_failed_falling_back",
                exc_info=True,
                extra={"model_name": decision.model, "fallback_model": fallback},
            )
            fallback_used = True
            result = await run(fallback)
    except httpx.TimeoutException as exc:
        logger.warning("generation_timed_out", extra={"model_name": decision.model})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=(
                f"Generation timed out after {settings.REQUEST_TIMEOUT_SECONDS:.0f}s. "
                "Retry with a shorter prompt or fewer max tokens."
            ),
        ) from exc
    except httpx.HTTPError as exc:
        logger.exception("generation_failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Ollama is unavailable or failed to generate. Check that it is "
            f"running and that {decision.model} is pulled.",
        ) from exc

    request.state.token_usage = result["usage"]
    request.state.generation_stats = {
        "model": result["model_name"],
        "decision": decision.decision,
        "fallback_used": fallback_used,
        "duration_seconds": time.perf_counter() - start_time,
    }

    result["routing"] = {
        "decision": decision.decision,
        "difficulty": decision.difficulty,
        "fallback_used": fallback_used,
    }
    return result
