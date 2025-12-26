from sortedcontainers import SortedDict
from .EventBus import EventBus
from .Trade import Trade
from .EventTypes import BBOUpdated, TradeExecuted, VolumeUpdated
from .Order import OrderView
from .VolumeMap import VolumeMapView


class MarketData:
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
        self.trades.append(event.trade)
r
    def _on_order_placed(self, event: BBOUpdated) -> None:
        self.best_bid = event.best_bid
        self.best_ask = event.best_ask

    def _on_volume_updated(self, event: VolumeUpdated) -> None:
        self.bid_depth = event.bid_depth
        self.ask_depth = event.ask_depth
