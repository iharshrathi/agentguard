"""Approximate list prices in USD per 1M tokens: (input, output).

These numbers change often. Treat them as estimates and edit the table (or call
``set_price``) to match your contract. Unknown models cost 0 and are reported as such.
"""

from __future__ import annotations

from agentguard.models import Usage

PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    # fake models used by the built-in simulated providers
    "mock-strong": (1.00, 2.00),
    "mock-average": (0.50, 1.00),
    "mock-weak": (0.10, 0.20),
    "mock-model": (0.50, 1.00),
}


def set_price(model: str, input_per_million: float, output_per_million: float) -> None:
    PRICES_PER_MILLION[model] = (input_per_million, output_per_million)


def lookup_price(model: str) -> tuple[float, float] | None:
    if model in PRICES_PER_MILLION:
        return PRICES_PER_MILLION[model]
    # dated names such as "gpt-4o-mini-2024-07-18": use the longest matching prefix
    matches = [m for m in PRICES_PER_MILLION if model.startswith(m)]
    return PRICES_PER_MILLION[max(matches, key=len)] if matches else None


def estimate_cost(model: str, usage: Usage) -> float:
    price = lookup_price(model)
    if price is None:
        return 0.0
    return (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1_000_000
