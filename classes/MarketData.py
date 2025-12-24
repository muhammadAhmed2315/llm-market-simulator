from .EventBus import EventBus
from .Trade import Trade
from .EventTypes import BBOUpdated, TradeExecuted, VolumeUpdated
from .Order import Order
from .VolumeMap import VolumeMapView
from .Side import Side


class MarketData:
    def __init__(self, event_bus: EventBus):
        self.trades: list[Trade] = []
        self.best_bid: Order | None = None
        self.best_ask: Order | None = None
        self.bid_volume: VolumeMapView | None = None
        self.ask_volume: VolumeMapView | None = None

        event_bus.subscribe(TradeExecuted, self._on_trade)
        event_bus.subscribe(BBOUpdated, self._on_order_placed)
        event_bus.subscribe(VolumeUpdated, self._on_volume_updated)

    def _on_trade(self, event: TradeExecuted) -> None:
        self.trades.append(event.trade)

    def _on_order_placed(self, event: BBOUpdated) -> None:
        self.best_bid = event.best_bid
        self.best_ask = event.best_ask

    def _on_volume_updated(self, event: VolumeUpdated) -> None:
        self.bid_volume = event.bid_volume.as_read_only()
        self.ask_volume = event.ask_volume.as_read_only()
