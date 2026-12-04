import logging

import anthropic

from app.config import settings
from app.providers.base import Generation, ProviderTimeout, ProviderUnavailable

logger = logging.getLogger(__name__)

_server_client: anthropic.AsyncAnthropic | None = None


def make_client(api_key: str) -> anthropic.AsyncAnthropic:
    """Tests replace this to fake the API at the transport."""
    return anthropic.AsyncAnthropic(
        api_key=api_key, timeout=settings.HOSTED_TIMEOUT_SECONDS, max_retries=1
    )


def server_configured() -> bool:
    return bool(settings.ANTHROPIC_API_KEY)


def _server_client_instance() -> anthropic.AsyncAnthropic:
    """The server key's client lives for the process, reusing its connections."""
    global _server_client
    if _server_client is None:
        _server_client = make_client(settings.ANTHROPIC_API_KEY)
    return _server_client


async def generate(
    prompt: str, model: str, max_new_tokens: int, temperature: float, user_key: str | None = None
) -> Generation:
    """Claude via the Messages API, on the caller's key if given, else the server's.

    `temperature` is ignored: current Claude models reject sampling
    parameters. Thinking is adaptive and counts toward `max_tokens`, so the
    request gets headroom above the answer budget and a low effort level.
    """
    if not user_key and not server_configured():
        raise ProviderUnavailable(
            "No Anthropic API key: add yours in the UI or set ANTHROPIC_API_KEY."
        )
    key_owner = "Your Anthropic API key" if user_key else "ANTHROPIC_API_KEY"

    request = dict(
        model=model,
        max_tokens=max_new_tokens + settings.HOSTED_THINKING_HEADROOM_TOKENS,
        output_config={"effort": settings.HOSTED_EFFORT},
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        if user_key:
            # A caller's key is used for this request only, then dropped.
            async with make_client(user_key) as per_request_client:
                message = await per_request_client.messages.create(**request)
        else:
            message = await _server_client_instance().messages.create(**request)
    # APITimeoutError subclasses APIConnectionError, so it is caught first.
    except anthropic.APITimeoutError as exc:
        raise ProviderTimeout(
            f"{model} timed out after {settings.HOSTED_TIMEOUT_SECONDS:.0f}s."
        ) from exc
    except anthropic.AuthenticationError as exc:
        raise ProviderUnavailable(f"{key_owner} was rejected.") from exc
    except anthropic.PermissionDeniedError as exc:
        raise ProviderUnavailable(f"{key_owner} cannot use {model}.") from exc
    except anthropic.RateLimitError as exc:
        raise ProviderUnavailable(f"{model} is rate limited.") from exc
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
        logger.warning("anthropic_request_failed", extra={"error": type(exc).__name__})
        raise ProviderUnavailable(f"{model} is unavailable.") from exc

    if message.stop_reason == "refusal":
        category = message.stop_details.category if message.stop_details else None
        logger.info("anthropic_refusal", extra={"category": category})
        raise ProviderUnavailable(f"{model} declined the request.")

    # A response can start with thinking blocks; the answer is in text blocks.
    text = "".join(block.text for block in message.content if block.type == "text").strip()
    if not text:
        raise ProviderUnavailable(f"{model} returned no answer (stop: {message.stop_reason}).")

    return Generation(
        text=text,
        model=message.model,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
    )


async def close() -> None:
    global _server_client
    if _server_client is not None:
        await _server_client.close()
        _server_client = None
