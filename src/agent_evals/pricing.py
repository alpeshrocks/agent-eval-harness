"""Model pricing in US dollars per million tokens.

The table is the one in the portfolio contract (section 9). Unknown models cost
zero and are flagged in the report, which is safer than guessing a price.
"""

from dataclasses import dataclass

from agent_evals.types import Usage

CACHE_WRITE_MULTIPLIER = 1.25  # five-minute cache writes are billed at 1.25x the input price


@dataclass(frozen=True)
class ModelPrice:
    input: float
    output: float
    cache_read: float

    @property
    def cache_write(self) -> float:
        return self.input * CACHE_WRITE_MULTIPLIER


PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-2": ModelPrice(8.00, 40.00, 0.20),
    "claude-opus-5-5": ModelPrice(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00, 0.10),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.01),
}


def price_for(model: str | None) -> ModelPrice | None:
    """Exact match first, then the longest known prefix (for dated snapshots)."""
    if not model:
        return None
    if model in PRICES:
        return PRICES[model]
    prefixes = [name for name in PRICES if model.startswith(name)]
    return PRICES[max(prefixes, key=len)] if prefixes else None


def cost_usd(model: str | None, usage: Usage) -> float | None:
    """Cost of ``usage`` at the listed price, or ``None`` when the model is not in the table."""
    price = price_for(model)
    if price is None:
        return None
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1_000_000
