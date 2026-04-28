from dataclasses import dataclass
from typing import TypeVar

from utils.models.money import Money
from utils.models.side import Side


@dataclass(frozen=True, slots=True)
class MarketOrderView:
    """Immutable, read-only snapshot of a MarketOrder."""

    id: int
    size: int
    side: Side
    timestamp: int


@dataclass(frozen=True, slots=True)
class LimitOrderView:
    """Immutable, read-only snapshot of a LimitOrder."""

    id: int
    size: int
    price: Money
    side: Side
    timestamp: int


TView = TypeVar("TView", MarketOrderView, LimitOrderView)
