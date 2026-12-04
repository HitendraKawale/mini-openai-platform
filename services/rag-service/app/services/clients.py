import httpx
from fastapi import HTTPException, status

from app.config import settings

# Downstream statuses whose `detail` is already written for end users
# (e.g. llm-service's 504 "Generation timed out...") and safe to pass on.
PASSTHROUGH_STATUSES = {502, 503, 504}


async def embed_texts(texts: list[str]) -> list[list[float]]:
    async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{settings.EMBEDDING_SERVICE_URL}/embed",
            json={"input": texts},
        )
        response.raise_for_status()
        data = response.json()
    return [item["embedding"] for item in data["data"]]


# Callers' own provider keys, passed through to llm-service untouched.
KEY_HEADERS = ("x-anthropic-api-key", "x-openai-api-key")


def forwarded_keys(headers) -> dict[str, str]:
    return {name: headers[name] for name in KEY_HEADERS if headers.get(name)}


async def generate_answer(
    prompt: str,
    model: str | None = None,
    key_headers: dict[str, str] | None = None,
    max_new_tokens: int = 160,
) -> dict:
    """Returns llm-service's response: generated_text, model_name, usage,
    cost_usd, key_source and routing."""
    async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{settings.LLM_SERVICE_URL}/generate",
            json={
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": 0.2,
                "model": model,
            },
            headers=key_headers or {},
        )
        response.raise_for_status()
        return response.json()


def downstream_error(exc: httpx.HTTPError, service: str) -> HTTPException:
    """Map a failed call to another service onto a clear, safe HTTP error."""
    if isinstance(exc, httpx.TimeoutException):
        return HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, f"{service} timed out.")

    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = None
        if code in PASSTHROUGH_STATUSES and isinstance(detail, str):
            return HTTPException(code, detail)
        return HTTPException(status.HTTP_502_BAD_GATEWAY, f"{service} returned HTTP {code}.")

    return HTTPException(status.HTTP_502_BAD_GATEWAY, f"{service} is unavailable.")
