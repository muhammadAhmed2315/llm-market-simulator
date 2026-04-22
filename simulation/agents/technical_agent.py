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
    Technical trading agent that uses Moving Average Oscillator (MAO) strategy, can
    engage in profit-taking.

    This is an implementation of the technical agent described in Mota Navarro &
    Larralde (2017).

    Note that the agent is only capable of issuing market orders or abstaining (no
    limit orders).

    Parameters
    ----------
    short_window : int
        Window size for the fast moving average; captures short-term trends.
    long_window : int
        Window size for the slow moving average; captures long-term trends.
    gamma (γ) : float
        Profit taking threshold. Used to compute whether an agent should engage in
        profit taking or not.
    max_t_wait : int
        Maximum waiting time (in time steps) before executing an order after receiving a
        signal from the MAO indicator. The actual wait time is sampled from [1, max_t_wait].
        This delay allows the price to move in the predicted direction.

    References
    ----------
    Mota Navarro, R., & Larralde, H. (2017). A detailed heterogeneous agent model for a
    single asset financial market with trading via an order book. PLoS ONE, 12(2),
    e0170766.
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
        Make a trading decision based on the Moving Average Oscillator strategy and
        profit-taking logic.

        Two paths can fire on a given tick:
            - MAO scheduling: a fresh BUY/SELL signal does not place an order
              immediately; it schedules a market order to be sent after a uniform
              [0, max_t_wait]-tick delay, mimicking the heterogeneous reaction times
              in Mota Navarro & Larralde (2017).
            - Profit-taking: after a scheduled BUY has executed, the agent watches
              its last fill and emits an immediate market sell once the price has
              risen by more than gamma — even if the original MAO signal has not
              flipped.

        Technical agents only ever issue market orders or abstain.
        """

        # Get the MAO signal and current market state
        signal = market_data.moving_average_oscillator(
            self._short_window, self._long_window
        )
        # if signal != TradeSignal.NONE:
        # print(signal)

        current_time = market_data.now
        current_price = market_data.current_price
        agent_class = type(self).__name__

        # When the MAO indicator generates a signal, schedule an order for execution
        # after a random delay up to max_t_wait time steps
        if signal == TradeSignal.BUY or signal == TradeSignal.SELL:
            self._mao_pending = True
            delay = random.randint(0, self._max_t_wait)
            self._mao_execution_time = current_time + delay
            self._mao_order_type = signal
            self._profit_taking_active = False
            # print(f"Scheduled an order for: {self._mao_execution_time}")

        # Check if profit-taking conditions are met (only active after a buy order)
        if self._profit_taking_active:
            my_trades = market_data.get_personal_trades(self.id)
            last_trade_price = my_trades[-1].price if my_trades else None

            # If price has risen by more than gamma threshold, sell immediately to
            # secure profit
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

        # Execute pending order if the waiting time has elapsed
        if self._mao_pending and current_time >= self._mao_execution_time:
            self._profit_taking_active = self._mao_order_type == TradeSignal.BUY
            self._mao_pending = False
            self._mao_execution_time = -1
            # print("Placing an order")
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

        # Else no action is required at this time step. Technical agents have no
        # probabilistic activity gate, so every tick where decide() is called
        # counts as active — an untraded tick is an abstain.
        stats.record_decision(agent_class, "ABSTAIN")
        return None
