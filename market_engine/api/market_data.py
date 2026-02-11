from collections import defaultdict, deque
from decimal import Decimal

from sortedcontainers import SortedDict

from utils.events.event_bus import EventBus
from utils.events.event_types import (
    AgentAdded,
    BBOUpdated,
    TimestepTick,
    TradeExecuted,
    VolumeUpdated,
)
from utils.models.money import Money
from utils.models.order_view import TView
from utils.models.trade import AgentTradeView, Trade, TradeView
from utils.models.trade_signal import TradeSignal

from ..datastructures.volume_map import VolumeMapView


class MarketData:
    """
    Aggregates and maintains market data state based on published events.

    The MarketData class listens to events on the EventBus and updates its internal
    state to reflect executed trades, best bid and offer (BBO), and order book volume
    depth.

    TODO: Complete this docstring to also describe what the different attributes of
          this class do
    POTENTIAL TODO: Implement a low memory mode for the simulation, where you use a
                    deque() for `self._trade_views` and `self._agent_trade_views` with
                    a `maxlen` parameter passed in to limit the amount of memory the
                    simulation uses
    """

    def __init__(self, event_bus: EventBus, clock: int = 0):
        # Core market data state: trade history, BBO, and order book depth
        self._clock: int = clock
        self._trades: list[Trade] = []
        self._trade_views: list[TradeView] = []
        self._agent_trade_views: dict[int, list[AgentTradeView]] = defaultdict(list)
        self._best_bid: TView | None = None
        self._best_ask: TView | None = None
        self._bid_depth: VolumeMapView = SortedDict()
        self._ask_depth: VolumeMapView = SortedDict()

        # Moving Average Oscillator (MAO) caching for performance optimization
        self._mao_previous: dict[tuple[int, int], Decimal] = {}  # (fast,slow)->Decimal
        self._mao_window_cache: dict[int, Money] = {}
        self._mao_signal_cache: dict[tuple[int, int], TradeSignal] = {}

        # TODO: Limit the size of this in the future (especially important for memory
        #       usage of longer simulations)
        self._cum_sums: deque[Decimal] = deque([Decimal(0)])

        # Subscribe to relevant market events to keep state in sync
        event_bus.subscribe(TradeExecuted, self._on_trade)
        event_bus.subscribe(BBOUpdated, self._on_order_placed)
        event_bus.subscribe(VolumeUpdated, self._on_volume_updated)
        event_bus.subscribe(TimestepTick, self._on_tick)
        event_bus.subscribe(AgentAdded, self._on_agent_added)

    # ================
    # == PUBLIC API ==
    # ================
    @property
    def current_price(self) -> Money | None:
        return self._trades[-1].price if self._trades else None

    @property
    def now(self) -> int:
        return self._clock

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

    def get_personal_trades(self, agent_id: int) -> list[AgentTradeView]:
        return self._agent_trade_views[agent_id]

    def moving_average_oscillator(self, short: int, long: int) -> TradeSignal:
        """
        Compute a moving average oscillator (MAO) trading signal.

        Calculates the difference between a short and a long simple moving average of
        recent prices and generates a signal when the oscillator crosses zero:
        BUY on negative -> positive crossover, SELL on positive -> negative crossover,
        otherwise NONE.

        # TODO: Could make this so that t_wait() is selected on each timestep, like in
        #       the source code
        """
        # If this signal has already been computed by another agent this timestep
        original_key = (short, long)
        if original_key in self._mao_signal_cache:
            return self._mao_signal_cache[original_key]

        # If not enough price data to compute either the short or long window, compute
        # the windows using all available data. If no data is available, then just
        # return a NONE signal.
        if len(self._cum_sums) == 1:
            self._mao_signal_cache[original_key] = TradeSignal.NONE
            return TradeSignal.NONE

        cum_sums_length = len(self._cum_sums) - 1

        if cum_sums_length < short:
            short = cum_sums_length

        if cum_sums_length < long:
            long = cum_sums_length

        # Compute long and short window averages
        total = self._cum_sums
        cache = self._mao_window_cache

        if short not in cache:
            cache[short] = (total[-1] - total[-1 * (short + 1)]) / short

        if long not in cache:
            cache[long] = (total[-1] - total[-1 * (long + 1)]) / long

        # Compute oscillator value
        oscillator = cache[short] - cache[long]

        # If no previous value
        if original_key not in self._mao_previous:
            self._mao_previous[original_key] = oscillator
            self._mao_signal_cache[original_key] = TradeSignal.NONE
            return TradeSignal.NONE

        # If previous value, update previous and compute signal
        prev, curr = self._mao_previous[original_key], oscillator
        self._mao_previous[original_key] = oscillator

        # Return TradeSignal based on computed values
        if prev < 0 and curr > 0:
            signal = TradeSignal.BUY
        elif prev > 0 and curr < 0:
            signal = TradeSignal.SELL
        else:
            signal = TradeSignal.NONE

        self._mao_signal_cache[original_key] = signal
        return signal

    # ====================
    # == EVENT HANDLERS ==
    # ====================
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
        self._mao_window_cache.clear()
        self._mao_signal_cache.clear()
        self._clock = event.step
        self._cum_sums.append(self._cum_sums[-1] + self.current_price.amount)

    def _on_agent_added(self, event: AgentAdded) -> None:
        from simulation.agents.technical_agent import TechnicalAgent

        agent = event.agent

        if isinstance(agent, TechnicalAgent):
            long_window = agent._long_window
            cum_sums_size = self._cum_sums.maxlen

            if cum_sums_size is None:
                self._cum_sums = deque([Decimal(0)], maxlen=long_window + 1)
            else:
                if long_window > cum_sums_size - 1:
                    self._cum_sums = deque([Decimal(0)], maxlen=long_window + 1)
