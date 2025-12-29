from dataclasses import dataclass
from typing import TypeVar

from .Money import Money
from .Side import Side


@dataclass(frozen=True)
class MarketOrderView:  # TODO: Is this even needed?
    """
    Immutable, read-only snapshot of a MarketOrder.

    Attributes:
        id (str): Unique identifier of the order.
        volume (int): Remaining order volume.
        side (Side): Order side (i.e.,, BUY or SELL).
    """

    id: str
    volume: int
    side: Side


@dataclass(frozen=True)
class LimitOrderView:
    """
    Immutable, read-only snapshot of a LimitOrder.

    Attributes:
        id (str): Unique identifier of the order.
        volume (int): Remaining order volume.
        price (Money): Limit price of the order.
        side (Side): Order side (i.e.,, BUY or SELL).
    """

    id: str
    volume: int
    price: Money
    side: Side


TView = TypeVar("TView", MarketOrderView, LimitOrderView)
