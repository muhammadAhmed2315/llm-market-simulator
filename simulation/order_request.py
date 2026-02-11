from dataclasses import dataclass
from typing import Literal

from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.side import Side


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """
    Instruction from an agent to the simulator.

    Specifies whether to buy or sell, and the order type (market or limit) with the
    required parameters to construct an Order.
    """

    side: Literal["buy", "sell"]
    intent: Literal["market", "limit"]
    size: int
    price: Money | None = None

    def __post_init__(self):
        """Enforces invariants for none, market, and limit requests."""
        if self.side not in ("buy", "sell"):
            raise ValueError(f"invalid side for OrderRequest: {self.side}")

        if self.intent not in ("market", "limit"):
            raise ValueError(f"invalid intent for OrderRequest: {self.intent}")

        if not isinstance(self.size, int):
            raise TypeError(f"size must be int, got {type(self.size).__name__}")

        if self.intent == "limit":
            if self.price is None:
                raise ValueError("price must be set for limit OrderRequests")

            if type(self.price) is not Money:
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

    def to_order(self, timestamp: int, agent_id: int) -> OrderBase | None:
        """
        Converts the OrderRequest into an executable Order.
        """
        if self.intent == "market":
            return MarketOrder(
                size=self.size,
                side=Side.BUY if self.side == "buy" else Side.SELL,
                timestamp=timestamp,
                agent_id=agent_id,
            )
        elif self.intent == "limit":
            return LimitOrder(
                size=self.size,
                price=self.price,
                side=Side.BUY if self.side == "buy" else Side.SELL,
                timestamp=timestamp,
                agent_id=agent_id,
            )
