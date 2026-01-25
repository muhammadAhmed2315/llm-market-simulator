from collections import defaultdict

from sortedcontainers import SortedDict

from utils.clock import ClockView

from ..datastructures.volume_map import VolumeMapView
from ..events.event_bus import EventBus
from ..events.event_types import BBOUpdated, TradeExecuted, VolumeUpdated
from ..models.money import Money
from ..models.order_view import TView
from ..models.trade import Trade, TradeView
from ..models.trading_signal import TradingSignal


class MarketData:
    """
    Aggregates and maintains market data state based on published events.

    The MarketData class listens to events on the EventBus and updates its internal
    state to reflect executed trades, best bid and offer (BBO), and order book volume
    depth.
    """

    def __init__(self, event_bus: EventBus, clock_view: ClockView):
        # TODO:
        # - self._mao_cache needs to be cleared on every new tick of the simulation, so
        #   create an event for this

        self.clock = clock_view
        self._trades: list[Trade] = []
        self._trade_views: list[TradeView] = []
        self._trade_views_per_agent: dict[str, list[TradeView]] = defaultdict(list)
        self._best_bid: TView | None = None
        self._best_ask: TView | None = None
        self._bid_depth: VolumeMapView = SortedDict()
        self._ask_depth: VolumeMapView = SortedDict()

        self._mao_previous: dict[tuple[int, int], Money] = {}  # (fast, slow) → money
        self._mao_cache: dict[int, Money] = {}

        event_bus.subscribe(TradeExecuted, self._on_trade)
        event_bus.subscribe(BBOUpdated, self._on_order_placed)
        event_bus.subscribe(VolumeUpdated, self._on_volume_updated)

    @property
    def trade_views(self) -> list[TradeView]:
        return self._trade_views

    @property
    def best_bid(self) -> TView | None:
        return self._best_bid

    @property
    def best_ask(self) -> TView | None:
        return self._best_ask

    @property
    def bid_depth(self) -> VolumeMapView:
        return self._bid_depth

    @property
    def ask_depth(self) -> VolumeMapView:
        return self._ask_depth

    def _on_trade(self, event: TradeExecuted) -> None:
        """
        Handle a TradeExecuted event.

        Appends the executed trade to the internal trade history.
        """
        trade_view = event.trade.to_view()

        self._trades.append(event.trade)
        self._trade_views.append(trade_view)
        self._trade_views_per_agent[event.trade.maker_agent_id].append(trade_view)
        self._trade_views_per_agent[event.trade.taker_agent_id].append(trade_view)

    def _on_order_placed(self, event: BBOUpdated) -> None:
        """
        Handle a BBOUpdated event.

        Updates the best bid and best ask based on the latest order book state.
        """
        self._best_bid = event.best_bid
        self._best_ask = event.best_ask

    def _on_volume_updated(self, event: VolumeUpdated) -> None:
        """
        Handle a VolumeUpdated event.

        Updates the bid and ask volume depth maps.
        """
        self._bid_depth = event.bid_depth
        self._ask_depth = event.ask_depth

    def moving_average_oscillator(self, fast: int, slow: int) -> TradingSignal:
        """
        Compute a moving average oscillator (MAO) trading signal.

        Calculates the difference between a fast and a slow simple moving average of
        recent prices and generates a signal when the oscillator crosses zero:
        BUY on negative→positive crossover, SELL on positive→negative crossover,
        otherwise HOLD.
        """
        if fast <= 0 or slow <= 0:
            raise ValueError(
                f"Moving average windows must be positive: fast={fast}, slow={slow}"
            )
        if slow <= fast:
            raise ValueError(
                f"slow moving average window ({slow}) cannot be shorter than fast moving average window ({fast})"
            )

        # If not enough historical data to compute either fast or slow window, return
        # HOLD signal
        if len(self._trades) < fast or len(self._trades) < slow:
            return TradingSignal.HOLD

        prices = [trade.price for trade in self._trades]

        # Compute fast average
        if fast not in self._mao_cache:
            self._mao_cache[fast] = sum(prices[-fast:]) / fast
        fast_average = self._mao_cache[fast]

        # Compute slow average
        if slow not in self._mao_cache:
            self._mao_cache[slow] = sum(prices[-slow:]) / slow
        slow_average = self._mao_cache[slow]

        # Update the cache
        if fast not in self._mao_cache:
            self._mao_cache[fast] = fast_average
        if slow not in self._mao_cache:
            self._mao_cache[slow] = slow_average

        # Compute oscillator value
        oscillator = fast_average - slow_average

        # If no previous value
        if (fast, slow) not in self._mao_previous:
            self._mao_previous[(fast, slow)] = oscillator
            return TradingSignal.HOLD

        # If previous value, update previous and compute signal
        prev, curr = self._mao_previous[(fast, slow)], oscillator
        self._mao_previous[(fast, slow)] = oscillator

        if prev < 0 and curr > 0:
            return TradingSignal.BUY
        elif prev > 0 and curr < 0:
            return TradingSignal.SELL
        else:
            return TradingSignal.HOLD

    def get_trade_views_for_agent(self, agent_id: str) -> list[TradeView]:
        return self._trade_views_per_agent[agent_id]
