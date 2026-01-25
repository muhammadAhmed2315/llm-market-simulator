from dataclasses import dataclass
from typing import Literal

from market_engine.models.money import Money


@dataclass
class TradingSignal:
    """
    Dataclass used to represent a trading signal.
    TODO: Should this belong in market_engine/models package or should I create a new a
    new package in /simulation called /simulation/models and store it in there? Or
    perhaps an entirely new folder that stores values used by both? Not too sure.

    Typically returned by some function to return whether the agent should buy, sell,
    or continue holding (do nothing).
    """

    side: Literal["buy", "sell", "hold"]
    intent: Literal["market", "limit", None] = None
    size: int | None = None
    price: Money | None = None

    def __post_init__(self):
        if self.side == "hold":
            invalid = [
                name
                for name, value in {
                    "intent": self.intent,
                    "size": self.size,
                    "price": self.price,
                }.items()
                if value is not None
            ]

            if invalid:
                raise ValueError(
                    f"'hold' side cannot have values for: {', '.join(invalid)}"
                )

            return

        # buy / sell
        if self.intent is None:
            raise ValueError(f"intent must be set for {self.side} signals")

        if self.size is None:
            raise ValueError(f"size must be set for {self.side} signals")

        if self.intent == "limit" and self.price is None:
            raise ValueError("price must be set for limit orders")

        if self.intent == "market" and self.price is not None:
            raise ValueError("price must be None for market orders")
