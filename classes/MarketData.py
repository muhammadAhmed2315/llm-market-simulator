from .EventBus import EventBus
from .Trade import Trade
from .EventTypes import TradeExecuted


class MarketData:
    def __init__(self, event_bus: EventBus):
        self.trades: list[Trade] = []

        event_bus.subscribe(TradeExecuted, self._on_trade)

    def _on_trade(self, event: TradeExecuted) -> None:
        print("On trade")
        self.trades.append(event.trade)
