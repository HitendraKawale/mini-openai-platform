"""Token prices and a daily spend cap for hosted models."""

import datetime as dt
import json
import logging

from app.config import settings

logger = logging.getLogger(__name__)

# USD per million (input, output) tokens. Local models are free.
# Claude Haiku 5.5 bills prompts over 100K tokens at a higher rate card.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
}
LONG_PROMPT_PRICES: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
}


def _overrides() -> dict[str, tuple[float, float]]:
    """MODEL_PRICES='{"gpt-5.5": [in, out]}' adds or replaces prices."""
    if not settings.MODEL_PRICES:
        return {}
    try:
        return {model: (float(p[0]), float(p[1])) for model, p in json.loads(settings.MODEL_PRICES).items()}
    except (ValueError, TypeError, IndexError):
        logger.warning("model_prices_invalid")
        return {}


def cost_usd(model: str, input_tokens: int, output_tokens: int, hosted: bool) -> float | None:
    """Cost of one generation, 0 for local models, None if the price is unknown."""
    if not hosted:
        return 0.0
    prices = {**PRICES, **_overrides()}
    # Providers may report a dated snapshot ("gpt-5.5-2026-08-01"); match the
    # longest priced name it starts with.
    priced = model if model in prices else max(
        (name for name in prices if model.startswith(name + "-")), key=len, default=None
    )
    if priced is None:
        return None
    rate_in, rate_out = prices[priced]
    if priced in LONG_PROMPT_PRICES:
        threshold, long_rates = LONG_PROMPT_PRICES[priced]
        if input_tokens > threshold:
            rate_in, rate_out = long_rates
    return round((input_tokens * rate_in + output_tokens * rate_out) / 1_000_000, 8)


class DailySpend:
    """In-process running total of hosted spend for the current UTC day."""

    def __init__(self) -> None:
        self.day = dt.datetime.now(dt.UTC).date()
        self.total = 0.0

    def _roll(self) -> None:
        today = dt.datetime.now(dt.UTC).date()
        if today != self.day:
            self.day, self.total = today, 0.0

    def add(self, amount: float | None) -> None:
        self._roll()
        self.total += amount or 0.0

    def exhausted(self) -> bool:
        self._roll()
        budget = settings.HOSTED_DAILY_BUDGET_USD
        return budget > 0 and self.total >= budget


daily_spend = DailySpend()
