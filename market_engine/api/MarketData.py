from sortedcontainers import SortedDict
from ..events.EventBus import EventBus
from ..models.Trade import Trade
from ..events.EventTypes import BBOUpdated, TradeExecuted, VolumeUpdated
from ..models.Order import OrderView
from ..datastructures.VolumeMap import VolumeMapView


class MarketData:
    """
    Aggregates and maintains market data state based on published events.

    The MarketData class listens to events on the EventBus and updates its internal
    state to reflect executed trades, best bid and offer (BBO), and order book volume
    depth.
    """

    def __init__(self, event_bus: EventBus):
        self.trades: list[Trade] = []
        self.best_bid: OrderView | None = None
        self.best_ask: OrderView | None = None
        self.bid_depth: VolumeMapView = SortedDict()
        self.ask_depth: VolumeMapView = SortedDict()

        event_bus.subscribe(TradeExecuted, self._on_trade)
        event_bus.subscribe(BBOUpdated, self._on_order_placed)
        event_bus.subscribe(VolumeUpdated, self._on_volume_updated)

    def _on_trade(self, event: TradeExecuted) -> None:
        """
        Handle a TradeExecuted event.

        Appends the executed trade to the internal trade history.
        """
        self.trades.append(event.trade)

    def _on_order_placed(self, event: BBOUpdated) -> None:
        """
        Handle a BBOUpdated event.

        Updates the best bid and best ask based on the latest order book state.
        """
        self.best_bid = event.best_bid
        self.best_ask = event.best_ask

    def _on_volume_updated(self, event: VolumeUpdated) -> None:
        """
        Handle a VolumeUpdated event.

        Updates the bid and ask volume depth maps.
        """
        self.bid_depth = event.bid_depth
        self.ask_depth = event.ask_depth
