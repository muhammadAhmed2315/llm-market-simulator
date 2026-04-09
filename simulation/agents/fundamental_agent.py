import random
from decimal import Decimal
from typing import TYPE_CHECKING, override

from config import settings
from market_engine.api.market_data import MarketData
from simulation.agents.agent import Agent
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.side import Side
from utils.models.trade_signal import TradeSignal

if TYPE_CHECKING:
    from simulation.simulation_stats import SimulationStats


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
    initial_p_f : float
        Initial estimate of the asset's fundamental price
    sigma_delta_p_f : float
        Variance parameter for how news impacts this agent's fundamental price estimate.
        Higher values mean more diverse interpretations of news. This is square rooted
        (converted to standard deviation) so it can be used with `random.gauss()`.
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

    __slots__ = (
        "p_active",
        "p_f",
        "sigma_delta_p_f",
        "x_opinion",
        "x_market",
        "lambda_limit",
        "_resting_order_id",
    )

    def __init__(
        self,
        p_active: Decimal,
        initial_p_f: Decimal,
        sigma_delta_p_f: float,
        x_opinion: Decimal,
        x_market: Decimal,
        lambda_limit: float,
    ):
        super().__init__()
        self.p_active = p_active
        self.p_f = Money(initial_p_f)
        self.sigma_delta_p_f = sigma_delta_p_f
        self.x_opinion = x_opinion
        self.x_market = x_market
        self.lambda_limit = lambda_limit
        self._resting_order_id: int | None = None

    def _compute_limit_price(
        self, mu_spread: Decimal, order_type: TradeSignal
    ) -> Money:
        """
        Compute the price for a limit order using a shifted exponential distribution,
        as described in the paper.
        """

        if order_type == TradeSignal.NONE:
            raise ValueError("order_type cannot be TradeSignal.NONE")

        # exponential distance
        d = Decimal(random.expovariate(self.lambda_limit))

        if order_type == TradeSignal.BUY:
            price = mu_spread - d
            while (
                price < settings.MONEY_QUANTIZATION_TEMPLATE
            ):  # matches their reflection loop
                d = Decimal(random.expovariate(self.lambda_limit))
                price = mu_spread - d
        else:
            price = mu_spread + d

        return Money(price)

    @override  # TODO: Update `news` to be float instead of NewsEvent
    def decide(
        self,
        market_data: MarketData,
        news: NewsEvent | None,
        stats: "SimulationStats",
    ) -> OrderBase | None:
        """
        Make a trading decision based on the agent's estimated fundamental price of the
        asset and the best bid and best asks. Also updates agent's estimated
        fundamental price based on any news events and herding behaviour.
        """

        # Update agent's current estimate of stock's intrinsic value
        if news is not None:
            news_impact = random.gauss(mu=news.value, sigma=self.sigma_delta_p_f)
            self.p_f += Money(news_impact)
            print(news_impact)

        # Decide if the agent is active. Inactive ticks are not recorded as
        # decisions at all — only the active branch below contributes to
        # `stats.decision_counts`.
        if not random.random() < self.p_active:
            return None

        agent_class = type(self).__name__

        # Resolve best ask and best bid, falling back to last trade price if one
        # side of the book has been swept (e.g. by a burst of technical market orders)
        best_ask_raw = market_data.best_ask
        best_bid_raw = market_data.best_bid

        # if best_ask_raw is None or best_bid_raw is None:
        # return None
        # else:
        best_ask = best_ask_raw.price.amount
        best_bid = best_bid_raw.price.amount

        # Incorporate herding behaviour
        current_estimate = self.p_f.amount
        mu_spread = (best_ask + best_bid) / 2
        consensus_gap = abs(1 - (current_estimate / mu_spread))

        if self.x_opinion < consensus_gap:
            if current_estimate < mu_spread:
                self.p_f = Money(mu_spread * (1 - self.x_opinion))
            else:
                self.p_f = Money(mu_spread * (1 + self.x_opinion))

        # Decide order type
        current_estimate = self.p_f.amount
        if current_estimate > best_ask:  # BUY order
            if current_estimate > best_ask * (1 + self.x_market):
                stats.record_decision(agent_class, "MARKET_BUY")
                return MarketOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    side=Side.BUY,
                    timestamp=market_data.now,
                    agent_id=self.id,
                )
            else:
                stats.record_decision(agent_class, "LIMIT_BUY")
                return LimitOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    price=self._compute_limit_price(mu_spread, TradeSignal.BUY),
                    side=Side.BUY,
                    timestamp=market_data.now,
                    agent_id=self.id,
                )
        elif current_estimate < best_bid:  # SELL order
            if current_estimate < best_bid * (1 - self.x_market):
                stats.record_decision(agent_class, "MARKET_SELL")
                return MarketOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    side=Side.SELL,
                    timestamp=market_data.now,
                    agent_id=self.id,
                )
            else:
                stats.record_decision(agent_class, "LIMIT_SELL")
                return LimitOrder(
                    size=settings.DEFAULT_ORDER_SIZE,
                    price=self._compute_limit_price(mu_spread, TradeSignal.SELL),
                    side=Side.SELL,
                    timestamp=market_data.now,
                    agent_id=self.id,
                )
        else:
            stats.record_decision(agent_class, "ABSTAIN")
            return None  # Abstain
