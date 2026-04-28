import random
from typing import TYPE_CHECKING, override

from config import settings
from market_engine.api.market_data import MarketData
from simulation.agents.agent import Agent
from simulation.news_event import NewsEvent
from utils.models.order import MarketOrder, OrderBase
from utils.models.side import Side
from utils.models.trade_signal import TradeSignal

if TYPE_CHECKING:
    from simulation.simulation_stats import SimulationStats


class TechnicalAgent(Agent):
    """
    Technical trading agent from Mota Navarro & Larralde (2017).

    Trades using a Moving Average Oscillator (MAO) crossover strategy with
    profit-taking after buys. Only ever issues market orders or abstains.

    Args:
        short_window: Fast moving-average window (in ticks) for short-term trends.
        long_window: Slow moving-average window (in ticks) for long-term trends.
        gamma: Profit-taking threshold (`γ`). After a buy fills, the agent sells
            immediately if the price rises by more than `gamma` above its last
            trade price.
        max_t_wait: Maximum delay (in ticks) between an MAO signal and order
            execution; the actual delay is sampled uniformly from `[0, max_t_wait]`.

    References:
        Mota Navarro, R., & Larralde, H. (2017). A detailed heterogeneous agent model
        for a single asset financial market with trading via an order book. PLoS ONE,
        12(2), e0170766.
    """

    __slots__ = (
        "_short_window",
        "_long_window",
        "_gamma",
        "_max_t_wait",
        "_mao_pending",
        "_mao_execution_time",
        "_mao_order_type",
        "_profit_taking_active",
    )

    def __init__(
        self,
        short_window: int,
        long_window: int,
        gamma: float,
        max_t_wait: int,
    ):
        if short_window <= 0 or long_window <= 0:
            raise ValueError(
                f"Window sizes must be positive integers (short_window={short_window}, long_window={long_window})."
            )

        if long_window <= short_window:
            raise ValueError(
                f"'long_window' must be greater than 'short_window' (short_window={short_window}, long_window={long_window})."
            )

        super().__init__()
        self._short_window = short_window
        self._long_window = long_window
        self._gamma = gamma
        self._max_t_wait = max_t_wait

        self._mao_pending: bool = False
        self._mao_execution_time: int = -1
        self._mao_order_type: TradeSignal = TradeSignal.NONE
        self._profit_taking_active = False

    @override
    def decide(
        self,
        market_data: MarketData,
        news: NewsEvent | None,
        stats: "SimulationStats",
    ) -> OrderBase | None:
        """
        Decide whether to submit a market order based on MAO signals and profit-taking.

        Two paths can fire on a given tick:
            - MAO scheduling: a fresh BUY/SELL crossover schedules a market order
              after a uniform `[0, max_t_wait]`-tick delay, modelling the varying
              reaction times in Mota Navarro & Larralde (2017).
            - Profit-taking: after a scheduled buy executes, the agent watches its
              last fill and sends an immediate market sell once the price rises by
              more than `gamma`, even if the MAO signal has not flipped.

        Technical agents only ever issue market orders or abstain.
        """

        signal = market_data.moving_average_oscillator(
            self._short_window, self._long_window
        )

        current_time = market_data.now
        current_price = market_data.current_price
        agent_class = type(self).__name__

        # Schedule a delayed market order when the MAO generates a crossover signal
        if signal == TradeSignal.BUY or signal == TradeSignal.SELL:
            self._mao_pending = True
            delay = random.randint(0, self._max_t_wait)
            self._mao_execution_time = current_time + delay
            self._mao_order_type = signal
            self._profit_taking_active = False

        # Profit-taking (only active after a scheduled buy executes)
        if self._profit_taking_active:
            my_trades = market_data.get_personal_trades(self.id)
            last_trade_price = my_trades[-1].price if my_trades else None

            if (
                last_trade_price is not None
                and current_price > (1 + self._gamma) * last_trade_price
            ):
                self._profit_taking_active = False
                self._mao_pending = False
                self._mao_execution_time = -1
                stats.record_decision(agent_class, "MARKET_SELL")
                return MarketOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    side=Side.SELL,
                    timestamp=current_time,
                    agent_id=self.id,
                )

        # Execute the scheduled order once the wait time has elapsed
        if self._mao_pending and current_time >= self._mao_execution_time:
            self._profit_taking_active = self._mao_order_type == TradeSignal.BUY
            self._mao_pending = False
            self._mao_execution_time = -1
            if self._mao_order_type == TradeSignal.BUY:
                stats.record_decision(agent_class, "MARKET_BUY")
                return MarketOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    side=Side.BUY,
                    timestamp=current_time,
                    agent_id=self.id,
                )
            else:
                stats.record_decision(agent_class, "MARKET_SELL")
                return MarketOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    side=Side.SELL,
                    timestamp=current_time,
                    agent_id=self.id,
                )

        # Technical agents have no probabilistic activity gate, so every tick where
        # decide() is called counts as active: an untraded tick is recorded as ABSTAIN.
        stats.record_decision(agent_class, "ABSTAIN")
        return None
