from dataclasses import dataclass
from .Trade import Trade
from .Order import Order


@dataclass(frozen=True)
class TradeExecuted:
    trade: Trade


@dataclass(frozen=True)
class OrderPlaced:
    order: Order


@dataclass(frozen=True)
class OrderCancelled:
    order: Order
