import logging

import httpx

from app.config import settings
from app.providers.base import Generation, ProviderTimeout, ProviderUnavailable

logger = logging.getLogger(__name__)


def http_client(timeout: float) -> httpx.AsyncClient:
    """Tests replace this to fake Ollama at the transport."""
    return httpx.AsyncClient(timeout=timeout)


async def list_models() -> list[str]:
    """Names of the models Ollama has pulled; empty if Ollama is unreachable."""
    try:
        async with http_client(settings.READINESS_TIMEOUT_SECONDS) as client:
            response = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            data = response.json()
        return [model["name"] for model in data.get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        logger.warning("ollama_list_models_failed", exc_info=True)
        return []


async def generate(prompt: str, model: str, max_new_tokens: int, temperature: float) -> Generation:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            # Without this Ollama sizes the KV cache to the model's full
            # context window (128k tokens for Phi-3, ~48 GiB).
            "num_ctx": settings.OLLAMA_NUM_CTX,
            "num_predict": max_new_tokens,
            "temperature": temperature,
        },
    }
    try:
        async with http_client(settings.REQUEST_TIMEOUT_SECONDS) as client:
            response = await client.post(f"{settings.OLLAMA_BASE_URL}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as exc:
        raise ProviderTimeout(
            f"Generation timed out after {settings.REQUEST_TIMEOUT_SECONDS:.0f}s. "
            "Retry with a shorter prompt or fewer max tokens."
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderUnavailable(
            f"Ollama is unavailable or failed to generate. Check that it is running "
            f"and that {model} is pulled."
        ) from exc

    return Generation(
        text=data.get("response", "").strip(),
        model=data.get("model", model),
        input_tokens=int(data.get("prompt_eval_count", 0)),
        output_tokens=int(data.get("eval_count", 0)),
    )
