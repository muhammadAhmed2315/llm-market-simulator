from dataclasses import dataclass
from typing import Literal

from market_engine.models.money import Money


@dataclass
class OrderRequest:
    """
    Instruction from an agent to the simulator.

    Specifies whether to buy, sell, or hold, and if applicable, the order type
    (market or limit) with the required parameters to construct an Order.
    """

    side: Literal["buy", "sell", "hold"]
    intent: Literal["market", "limit", None] = None
    size: int | None = None
    price: Money | None = None

    def __post_init__(self):
        """Enforces invariants for hold, market, and limit requests."""
        if self.side not in ("buy", "sell", "hold"):
            raise ValueError(f"invalid side for OrderRequest: {self.side}")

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
                    f"hold side of an OrderRequest cannot have values for: {', '.join(invalid)}"
                )

            return

        # buy / sell
        if self.intent not in ("market", "limit"):
            raise ValueError(f"invalid intent for OrderRequest: {self.intent}")

        if self.size is None:
            raise ValueError(f"size cannot be None for {self.side} OrderRequests")

        if not isinstance(self.size, int):
            raise TypeError(f"size must be int, got {type(self.size).__name__}")

        if self.intent == "limit":
            if self.price is None:
                raise ValueError("price must be set for limit OrderRequests")

            if not isinstance(self.price, Money):
                raise TypeError(f"price must be Money, got {type(self.price).__name__}")

        if self.intent == "market" and self.price is not None:
            raise ValueError("price must be None for market OrderRequests")

        # no negative or zero values
        if self.size <= 0:
            raise ValueError(
                f"size must be strictly positive for {self.intent} {self.side} OrderRequests: {self.size}"
            )

        if self.intent == "limit" and self.price <= Money(0):
            raise ValueError(
                f"price must be strictly positive for limit {self.side} OrderRequests: {self.price}"
            )
