from dataclasses import dataclass
import math
import random
import uuid
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import override

from market_engine.api.market_data import MarketData
from market_engine.models.money import Money
from market_engine.models.side import Side
from market_engine.models.trade_signal import TradeSignal
from simulation.order_request import OrderRequest
from simulation.simulation import NewsEvent


@dataclass
class MaoExecutionState:
    pending: bool = False
    execution_time: int = -1
    order_type: TradeSignal = TradeSignal.NONE


class Agent(ABC):
    def __init__(self):
        self.cash = Money(0)
        self.portfolio = {}
        self.id = str(uuid.uuid4())

    @abstractmethod
    def decide(self, market_data: MarketData, news: NewsEvent | None) -> OrderRequest:
        pass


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
    gamma (γ) : Decimal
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
        gamma: Decimal,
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
    def decide(self, market_data: MarketData, news: NewsEvent | None) -> OrderRequest:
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
        return OrderRequest(side="none")


class FundamentalAgent(Agent):
    """
    Fundamental trading agent that estimates the intrinsic value of an asset and trades
    based on deviations between market price and fundamental price, whilst also
    incorporating news events and herding behaviour when estimating the fundamental
    price.

    This is an implementation of the fundamentl agent described in Mota Navarro &
    Larralde (2017).

    Note that the agent is capable of issuing market and limit orders (or abstaining).

    Parameters
    ----------
    p_active : float
        Probability (0 - 1) that the agent becomes active and considers trading at each
        time step
    intial_p_f : float
        Initial estimate of the asset's fundamental price
    sigma_delta_p_f : float
        Variance parameter for how news impacts this agent's fundamental price estimate.
        Higher values mean more diverse interpretations of news.
    x_opinion : float
        Opinion threshold (χ_opinion). If |1 - p_f/μ_spread| > x_opinion, the agent
        adjusts p_f towards the market consensus (herding behavior).
    x_market : float
        Market order threshold (χ_market). Determines when to place market orders vs.
        limit orders.
    lambda_limit : float
        Rate parameter for the exponential distribution used to determine limit order
        prices. Higher values concentrate limit orders closer to the spread midpoint.

    Attributes
    ----------
    p_f : float
        Current fundamental price estimate (updated by news events)

    References
    ----------
    Mota Navarro, R., & Larralde, H. (2017). A detailed heterogeneous agent model for a
    single asset financial market with trading via an order book. PLoS ONE, 12(2),
    e0170766.
    """

    def __init__(
        self,
        p_active: float,
        intial_p_f: float,
        sigma_delta_p_f: float,
        x_opinion: float,
        x_market: float,
        lambda_limit: float,
    ):
        super().__init__()
        self.p_active = p_active
        self.p_f = intial_p_f
        self.sigma_delta_p_f = sigma_delta_p_f
        self.x_opinion = x_opinion
        self.x_market = x_market
        self.lambda_limit = lambda_limit

    def _compute_limit_price(self, mu_spread: float, order_type: TradeSignal) -> float:
        """
        Compute the price for a limit order using a shifted exponential distribution,
        as described in the paper.
        """

        if order_type == TradeSignal.NONE:
            raise ValueError("order_type cannot be TradeSignal.NONE")

        # exponential distance
        d = random.expovariate(self.lambda_limit)

        if order_type == TradeSignal.BUY:
            price = mu_spread - d
            while price < 0:  # matches their reflection loop
                d = random.expovariate(self.lambda_limit)
                price = mu_spread - d
        else:
            price = mu_spread + d

        return round(price, 2)  # Is rounding necessary?

    @override
    def decide(self, market_data: MarketData, news: NewsEvent | None) -> OrderRequest:
        """
        Make a trading decision based on the agent's estimated fundamental price of the
        asset and the best bid and best asks. Also updates agent's estimated
        fundamental price based on any news events and herding behaviour.
        """

        # Update agent's current estimate of stock's intrinsic value
        if news is not None:
            news_impact = random.gauss(
                mu=news.value, sigma=math.sqrt(self.sigma_delta_p_f)
            )
            self.p_f += news_impact

        # Decide if the agent is active
        if not random.random() < self.p_active:
            return OrderRequest("none")

        # Store for later
        best_ask = market_data.best_ask.price
        best_bid = market_data.best_bid.price

        # Incorporate herding behaviour
        mu_spread = (best_ask + best_bid) / 2
        consensus_gap = abs(1 - (self.p_f / mu_spread))

        if self.x_opinion < consensus_gap:
            if self.p_f < mu_spread:
                self.p_f = mu_spread * (1 - self.x_opinion)
            else:
                self.p_f = mu_spread * (1 + self.x_opinion)

        # Decide order type
        if self.p_f > best_ask:  # BUY order
            if self.p_f > best_ask * (1 + self.x_market):
                return OrderRequest(side="buy", intent="market", size=1)
            else:
                return OrderRequest(
                    side="buy",
                    intent="limit",
                    price=Money(self._compute_limit_price(mu_spread, TradeSignal.BUY)),
                    size=1,
                )

        elif self.p_f < best_bid:  # SELL order
            if self.p_f < best_bid * (1 - self.x_market):
                return OrderRequest(side="sell", intent="market", size=1)
            else:
                return OrderRequest(
                    side="sell",
                    intent="limit",
                    price=Money(self._compute_limit_price(mu_spread, TradeSignal.SELL)),
                    size=1,
                )

        else:
            return OrderRequest("none")  # Abstain
