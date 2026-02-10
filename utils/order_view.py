from dataclasses import dataclass
from typing import TypeVar

from market_engine.models.money import Money
from utils.side import Side


@dataclass(frozen=True, slots=True)
class MarketOrderView:  # TODO: Is this even needed?
    """
    Immutable, read-only snapshot of a MarketOrder.

    Attributes:
        id: Unique identifier of the order.
        size: Remaining order size.
        side: Order side (i.e., BUY or SELL).
        timestamp: Timestamp of when the order was executed.
    """

    id: int
    size: int
    side: Side
    timestamp: int


@dataclass(frozen=True, slots=True)
class LimitOrderView:
    """
    Immutable, read-only snapshot of a LimitOrder.

    Attributes:
        id: Unique identifier of the order.
        size: Remaining order size.
        price: Limit price of the order.
        side: Order side (i.e.,, BUY or SELL).
        timestamp: Timestamp of when the order was executed.
    """

    id: int
    size: int
    price: Money
    side: Side
    timestamp: int


TView = TypeVar("TView", MarketOrderView, LimitOrderView)
