from dataclasses import dataclass
from ..models.Trade import Trade
from ..models.Order import OrderView
from ..datastructures.VolumeMap import VolumeMapView


@dataclass(frozen=True)
class TradeExecuted:
    """
    Event representing the execution of a trade.

    This event is emitted when a trade has been successfully executed and contains the
    immutable trade details.

    Attributes:
        trade (Trade): The executed trade with all immutable execution details.
    """

    trade: Trade


@dataclass(frozen=True)
class BBOUpdated:
    """
    Event representing an update to the current Best Bid and Offer (BBO).

    This event is emitted whenever the best bid or best ask in the order book changes.

    Attributes:
        best_bid (OrderView | None): The current best bid order, or None if no bids exist.
        best_ask (OrderView | None): The current best ask order, or None if no asks exist.
    """

    best_bid: OrderView | None
    best_ask: OrderView | None


@dataclass(frozen=True)
class VolumeUpdated:
    """
    Event representing an update to the order book volume.

    This event is emitted when the aggregated bid or ask depth changes, providing
    updated volume maps for both sides of the book.

    Attributes:
        bid_depth (VolumeMapView): Aggregated volume information for the bid side.
        ask_depth (VolumeMapView): Aggregated volume information for the ask side.
    """

    bid_depth: VolumeMapView
    ask_depth: VolumeMapView
