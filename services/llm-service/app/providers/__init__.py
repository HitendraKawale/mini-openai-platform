"""Text-generation backends. The model name decides which one serves a request:
`claude-*` goes to Anthropic, `gpt-*`/`o*` to OpenAI, anything else to Ollama.

Hosted calls use the caller's own API key when the request carries one
(X-Anthropic-Api-Key / X-OpenAI-Api-Key), else the server's key."""

from app.providers import anthropic_provider, ollama, openai_provider
from app.providers.base import (
    Generation,
    ProviderError,
    ProviderTimeout,
    ProviderUnavailable,
    provider_name,
)

_HOSTED = {"anthropic": anthropic_provider, "openai": openai_provider}

# Request header that carries a caller's own key, per provider.
KEY_HEADERS = {"anthropic": "x-anthropic-api-key", "openai": "x-openai-api-key"}


def is_hosted(model: str) -> bool:
    return provider_name(model) in _HOSTED


def server_configured(model: str) -> bool:
    return is_hosted(model) and _HOSTED[provider_name(model)].server_configured()


def key_source(model: str, user_keys: dict[str, str]) -> str | None:
    """Whose key pays for a hosted model: "user", "server", or None (local)."""
    if not is_hosted(model):
        return None
    return "user" if user_keys.get(provider_name(model)) else "server"


async def generate(
    prompt: str,
    model: str,
    max_new_tokens: int,
    temperature: float,
    user_keys: dict[str, str],
) -> Generation:
    provider = provider_name(model)
    if provider in _HOSTED:
        return await _HOSTED[provider].generate(
            prompt, model, max_new_tokens, temperature, user_key=user_keys.get(provider)
        )
    return await ollama.generate(prompt, model, max_new_tokens, temperature)


async def close() -> None:
    await anthropic_provider.close()
    await openai_provider.close()


__all__ = [
    "KEY_HEADERS",
    "Generation",
    "ProviderError",
    "ProviderTimeout",
    "ProviderUnavailable",
    "close",
    "generate",
    "is_hosted",
    "key_source",
    "provider_name",
    "server_configured",
]
