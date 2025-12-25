from dataclasses import dataclass
from .Trade import Trade
from .Order import Order
from .VolumeMap import VolumeMapView


@dataclass(frozen=True)
class TradeExecuted:
    trade: Trade


@dataclass(frozen=True)
class OrderPlaced:
    order: Order


@dataclass(frozen=True)
class OrderCancelled:
    order: Order


@dataclass(frozen=True)
class BBOUpdated:  # BBO = Best Bid and Offer
    best_bid: Order | None
    best_ask: Order | None


@dataclass(frozen=True)
class VolumeUpdated:
    bid_volume: VolumeMapView
    ask_volume: VolumeMapView
