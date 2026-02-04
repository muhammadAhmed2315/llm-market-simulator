from dataclasses import dataclass
from typing import Literal

from market_engine.models.money import Money
from utils.order import LimitOrder, MarketOrder, OrderBase
from utils.side import Side


@dataclass
class OrderRequest:
    """
    Instruction from an agent to the simulator.

    Specifies whether to buy, sell, or none, and if applicable, the order type
    (market or limit) with the required parameters to construct an Order.
    """

    side: Literal["buy", "sell", "none"]
    intent: Literal["market", "limit", None] = None
    size: int | None = None
    price: Money | None = None

    def __post_init__(self):
        """Enforces invariants for none, market, and limit requests."""
        if self.side not in ("buy", "sell", "none"):
            raise ValueError(f"invalid side for OrderRequest: {self.side}")

        if self.side == "none":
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
                    f"none side of an OrderRequest cannot have values for: {', '.join(invalid)}"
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

    def to_order(self, timestamp: int, agent_id: str) -> OrderBase | None:
        """
        Converts the OrderRequest into an executable Order.
        """
        if self.side == "none":
            return None

        if self.intent == "market":
            return MarketOrder(
                volume=self.size,
                side=Side.BUY if self.side == "buy" else Side.SELL,
                timestamp=timestamp,
                agent_id=agent_id,
            )
        elif self.intent == "limit":
            return LimitOrder(
                volume=self.size,
                price=self.price,
                side=Side.BUY if self.side == "buy" else Side.SELL,
                timestamp=timestamp,
                agent_id=agent_id,
            )
