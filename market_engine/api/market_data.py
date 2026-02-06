from collections import defaultdict

import numpy as np
from sortedcontainers import SortedDict

from market_engine.models.trade_signal import TradeSignal
from utils.clock import ClockView
from utils.order_view import TView

from ..datastructures.volume_map import VolumeMapView
from ..events.event_bus import EventBus
from ..events.event_types import BBOUpdated, TimestepTick, TradeExecuted, VolumeUpdated
from ..models.money import Money
from ..models.trade import AgentTradeView, Trade, TradeView


class MarketData:
    """
    Aggregates and maintains market data state based on published events.

    The MarketData class listens to events on the EventBus and updates its internal
    state to reflect executed trades, best bid and offer (BBO), and order book volume
    depth.
    """

    def __init__(self, event_bus: EventBus, clock_view: ClockView):
        # Core market data state: trade history, BBO, and order book depth
        self._clock = clock_view
        self._trades: list[Trade] = []
        self._trade_views: list[TradeView] = []
        self._agent_trade_views: dict[str, list[AgentTradeView]] = defaultdict(list)
        self._best_bid: TView | None = None
        self._best_ask: TView | None = None
        self._bid_depth: VolumeMapView = SortedDict()
        self._ask_depth: VolumeMapView = SortedDict()

        # Moving Average Oscillator (MAO) caching for performance optimization
        self._mao_previous: dict[tuple[int, int], Money] = {}  # (fast, slow) → money
        self._mao_cache: dict[int, Money] = {}

        # Subscribe to relevant market events to keep state in sync
        event_bus.subscribe(TradeExecuted, self._on_trade)
        event_bus.subscribe(BBOUpdated, self._on_order_placed)
        event_bus.subscribe(VolumeUpdated, self._on_volume_updated)
        event_bus.subscribe(TimestepTick, self._on_tick)

    # ================
    # == PUBLIC API ==
    # ================
    @property
    def current_price(self) -> Money | None:
        return self._trades[-1].price if self._trades else None

    @property
    def now(self) -> int:
        return self._clock.now

    @property
    def all_trades(self) -> list[TradeView]:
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

    def get_personal_trades(self, agent_id: str) -> list[AgentTradeView]:
        return self._agent_trade_views[agent_id]

    def moving_average_oscillator(self, short: int, long: int) -> TradeSignal:
        """
        Compute a moving average oscillator (MAO) trading signal.

        Calculates the difference between a short and a long simple moving average of
        recent prices and generates a signal when the oscillator crosses zero:
        BUY on negative→positive crossover, SELL on positive→negative crossover,
        otherwise NONE.
        """
        if short <= 0 or long <= 0:
            raise ValueError(
                f"Moving average windows must be positive: short={short}, long={long}"
            )
        if long <= short:
            raise ValueError(
                f"long moving average window ({long}) cannot be shorter than short moving average window ({short})"
            )

        # If not enough price data to compute either the short or long window, compute
        # the windows using all available data. If no data is available, then just
        # return a NONE signal.
        if len(self._trades) == 0:
            return TradeSignal.NONE

        if len(self._trades) < short:
            short = len(self._trades)

        if len(self._trades) < long:
            long = len(self._trades)

        # Compute long and short window averages
        trades = self._trades
        cache = self._mao_cache
        n = len(trades)
        need_short = short not in cache
        need_long = long not in cache

        if need_short or need_long:
            prices = np.fromiter(
                (t.price.amount for t in trades[n - long : n]),
                dtype=np.float64,
                count=long,
            )
            if need_long:
                cache[long] = Money(prices.sum() / long)
            if need_short:
                cache[short] = Money(prices[-short:].sum() / short)

        short_average = cache[short]
        long_average = cache[long]

        # Compute oscillator value
        oscillator = short_average - long_average

        # If no previous value
        if (short, long) not in self._mao_previous:
            self._mao_previous[(short, long)] = oscillator
            return TradeSignal.NONE

        # If previous value, update previous and compute signal
        prev, curr = self._mao_previous[(short, long)], oscillator
        self._mao_previous[(short, long)] = oscillator

        # Return TradeSignal based on computed values
        if prev < Money(0) and curr > Money(0):
            return TradeSignal.BUY
        elif prev > Money(0) and curr < Money(0):
            return TradeSignal.SELL
        else:
            return TradeSignal.NONE

    # =================
    # == PRIVATE API ==
    # =================
    def _on_trade(self, event: TradeExecuted) -> None:
        """
        Handle a TradeExecuted event.

        Appends the executed trade to the internal trade history.
        """
        self._trades.append(event.trade)
        self._trade_views.append(event.trade.to_view())

        maker_id, taker_id = event.trade.maker_agent_id, event.trade.taker_agent_id
        self._agent_trade_views[maker_id].append(event.trade.to_agent_view(maker_id))
        self._agent_trade_views[taker_id].append(event.trade.to_agent_view(taker_id))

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

    def _on_tick(self, event: TimestepTick) -> None:
        """
        Handle a TimestepTick event.

        Clears the moving average oscillator cache so that values are
        recomputed fresh each timestep.
        """
        self._mao_cache.clear()
