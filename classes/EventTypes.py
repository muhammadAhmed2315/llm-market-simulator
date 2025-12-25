from dataclasses import dataclass
from .Trade import Trade
from .Order import OrderView
from .VolumeMap import VolumeMapView


@dataclass(frozen=True)
class TradeExecuted:
    trade: Trade


@dataclass(frozen=True)
class OrderPlaced:
    order: OrderView | None


@dataclass(frozen=True)
class OrderCancelled:
    order: OrderView | None


@dataclass(frozen=True)
class BBOUpdated:  # BBO = Best Bid and Offer
    best_bid: OrderView | None
    best_ask: OrderView | None


@dataclass(frozen=True)
class VolumeUpdated:
    bid_volume: VolumeMapView
    ask_volume: VolumeMapView
