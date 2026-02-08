from dataclasses import dataclass
from typing import override

from market_engine.api.market_data import MarketData
from market_engine.models.trade_signal import TradeSignal
from simulation.agents.agent import Agent
from simulation.news_event import NewsEvent
from simulation.order_request import OrderRequest
from utils.side import Side


@dataclass
class MaoExecutionState:
    pending: bool = False
    execution_time: int = -1
    order_type: TradeSignal = TradeSignal.NONE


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
    t_wait : int
        Waiting time (in time steps) before executing an order after receiving a signal
        from the MAO indicator. This delay allows the price to move in the predicted
        direction.

    References
    ----------
    Mota Navarro, R., & Larralde, H. (2017). A detailed heterogeneous agent model for a
    single asset financial market with trading via an order book. PLoS ONE, 12(2),
    e0170766.
    """

    def __init__(
        self,
        short_window: int,
        long_window: int,
        gamma: float,
        t_wait: int,
    ):
        super().__init__()
        self._short_window = short_window
        self._long_window = long_window
        self._gamma = gamma
        self._t_wait = t_wait

        self._mao_state = MaoExecutionState()
        self._profit_taking_active = False

    @override
    def decide(
        self, market_data: MarketData, news: NewsEvent | None
    ) -> OrderRequest | None:
        """
        Make a trading decision based on the Moving Average Oscillator strategy and
        profit-taking logic.
        """

        # Get the MAO signal and current market state
        signal = market_data.moving_average_oscillator(
            self._short_window, self._long_window
        )
        current_time = market_data.now
        current_price = market_data.current_price

        # When the MAO indicator generates a signal, schedule an order for execution
        # after t_wait time steps
        if signal == TradeSignal.BUY or signal == TradeSignal.SELL:
            self._mao_state.pending = True
            self._mao_state.execution_time = current_time + self._t_wait
            self._mao_state.order_type = signal
            self._profit_taking_active = False

        # Check if profit-taking conditions are met (only active after a buy order)
        if self._profit_taking_active:
            last_buy_trade_price = None
            my_trades = market_data.get_personal_trades(self.id)
            for i in range(len(my_trades) - 1, -1, -1):
                if my_trades[i].side == Side.BUY:
                    last_buy_trade_price = my_trades[i].price
                    break

            # If price has risen by more than gamma threshold, sell immediately to
            # secure profit
            if (
                last_buy_trade_price is not None
                and current_price > (1 + self._gamma) * last_buy_trade_price
            ):
                self._profit_taking_active = False
                self._mao_state.pending = False
                self._mao_state.execution_time = -1
                return OrderRequest(side="sell", intent="market", size=1)

        # Execute pending order if the waiting time has elapsed
        if self._mao_state.pending and current_time >= self._mao_state.execution_time:
            self._profit_taking_active = self._mao_state.order_type == TradeSignal.BUY
            self._mao_state.pending = False
            self._mao_state.execution_time = -1
            if self._mao_state.order_type == TradeSignal.BUY:
                return OrderRequest(side="buy", intent="market", size=1)
            else:
                return OrderRequest(side="sell", intent="market", size=1)

        # Else no action is required at this time step
        return None
