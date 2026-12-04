from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


class ProviderError(Exception):
    """A generation failure whose message is safe to show to API clients."""


class ProviderTimeout(ProviderError):
    """The provider took too long. The router does not retry another tier."""


class ProviderUnavailable(ProviderError):
    """The provider is down, refused, or is not configured. The router may
    fall back to the other tier."""


def provider_name(model: str) -> str:
    """Which backend serves a model, decided by its name."""
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return "ollama"
