import logging

import openai

from app.config import settings
from app.providers.base import Generation, ProviderTimeout, ProviderUnavailable

logger = logging.getLogger(__name__)

_server_client: openai.AsyncOpenAI | None = None


def make_client(api_key: str) -> openai.AsyncOpenAI:
    """Tests replace this to fake the API at the transport."""
    return openai.AsyncOpenAI(
        api_key=api_key, timeout=settings.HOSTED_TIMEOUT_SECONDS, max_retries=1
    )


def server_configured() -> bool:
    return bool(settings.OPENAI_API_KEY)


def _server_client_instance() -> openai.AsyncOpenAI:
    """The server key's client lives for the process, reusing its connections."""
    global _server_client
    if _server_client is None:
        _server_client = make_client(settings.OPENAI_API_KEY)
    return _server_client


async def generate(
    prompt: str, model: str, max_new_tokens: int, temperature: float, user_key: str | None = None
) -> Generation:
    """OpenAI via the Responses API, on the caller's key if given, else the server's.

    `temperature` is ignored: reasoning models reject it. Reasoning tokens
    count toward `max_output_tokens`, so the request gets headroom above the
    answer budget and a low reasoning effort.
    """
    if not user_key and not server_configured():
        raise ProviderUnavailable("No OpenAI API key: add yours in the UI or set OPENAI_API_KEY.")
    key_owner = "Your OpenAI API key" if user_key else "OPENAI_API_KEY"

    request = dict(
        model=model,
        input=prompt,
        max_output_tokens=max_new_tokens + settings.HOSTED_THINKING_HEADROOM_TOKENS,
        reasoning={"effort": settings.HOSTED_EFFORT},
        store=False,
    )
    try:
        if user_key:
            # A caller's key is used for this request only, then dropped.
            async with make_client(user_key) as per_request_client:
                response = await per_request_client.responses.create(**request)
        else:
            response = await _server_client_instance().responses.create(**request)
    # APITimeoutError subclasses APIConnectionError, so it is caught first.
    except openai.APITimeoutError as exc:
        raise ProviderTimeout(
            f"{model} timed out after {settings.HOSTED_TIMEOUT_SECONDS:.0f}s."
        ) from exc
    except openai.AuthenticationError as exc:
        raise ProviderUnavailable(f"{key_owner} was rejected.") from exc
    except openai.PermissionDeniedError as exc:
        raise ProviderUnavailable(f"{key_owner} cannot use {model}.") from exc
    except openai.RateLimitError as exc:
        raise ProviderUnavailable(f"{model} is rate limited.") from exc
    except (openai.APIStatusError, openai.APIConnectionError) as exc:
        logger.warning("openai_request_failed", extra={"error": type(exc).__name__})
        raise ProviderUnavailable(f"{model} is unavailable.") from exc

    text = response.output_text.strip()
    if not text:
        raise ProviderUnavailable(f"{model} returned no answer (status: {response.status}).")

    usage = response.usage
    return Generation(
        text=text,
        model=response.model,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
    )


async def close() -> None:
    global _server_client
    if _server_client is not None:
        await _server_client.close()
        _server_client = None
