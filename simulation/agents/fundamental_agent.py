import random
from decimal import Decimal
from typing import TYPE_CHECKING, Callable, override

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


FOUR_DP = Decimal("0.0001")


def resolve_best_quotes(market_data: MarketData) -> tuple[Decimal, Decimal] | None:
    """
    Return (best_ask, best_bid) for a fundamental agent's decision.

    If one side of the book has been swept (e.g. by a burst of technical market
    orders), the last trade price stands in for the missing side. Without this, an
    empty side never refills: every fundamental agent would skip its turn, nobody
    would post new orders on that side, and the market would freeze for the rest of
    the run. Returns None only if a side is empty and no trade has happened yet.
    """
    best_ask_raw = market_data.best_ask
    best_bid_raw = market_data.best_bid
    if best_ask_raw is not None and best_bid_raw is not None:
        return best_ask_raw.price.amount, best_bid_raw.price.amount

    fallback = market_data.current_price
    if fallback is None:
        return None
    best_ask = best_ask_raw.price.amount if best_ask_raw is not None else fallback.amount
    best_bid = best_bid_raw.price.amount if best_bid_raw is not None else fallback.amount
    return best_ask, best_bid


def compute_limit_price(
    mu_spread: Decimal, order_type: TradeSignal, lambda_limit: float
) -> Money:
    """
    Compute a limit-order price using a shifted exponential distribution
    (Mota Navarro & Larralde, 2017). Shared by FundamentalAgent and
    LLMFundamentalAgent so both price limit orders identically.
    """

    if order_type == TradeSignal.NONE:
        raise ValueError("order_type cannot be TradeSignal.NONE")

    # Exponential distance from the midpoint
    d = Decimal(random.expovariate(lambda_limit))

    if order_type == TradeSignal.BUY:
        price = mu_spread - d
        while (
            price < settings.MONEY_QUANTIZATION_TEMPLATE
        ):  # redraw until the buy price is at least one cent
            d = Decimal(random.expovariate(lambda_limit))
            price = mu_spread - d
    else:
        price = mu_spread + d

    return Money(price)


class FundamentalAgent(Agent):
    """
    Rule-based fundamental agent from Mota Navarro & Larralde (2017).

    Estimates the asset's intrinsic value `p_f` (updated by exogenous news shocks
    and herding towards the spread midpoint) and issues market orders, limit
    orders, or abstains based on deviations from the best bid and ask.

    Args:
        p_active: Probability (0 to 1) that the agent considers trading on a given tick.
        initial_p_f: Starting estimate of the asset's fundamental price.
        sigma_delta_p_f: Standard deviation of the agent's own noise when reacting to
            news. On a news shock, `p_f` shifts by a draw from
            `N(news.value, sigma_delta_p_f)`, so larger values mean agents disagree
            more on the same headline.
        x_opinion: Herding threshold (`χ_opinion`). If `p_f` drifts further than this
            fraction from the spread midpoint (`μ_spread`), the agent pulls `p_f` back
            towards the market consensus.
        x_market: Market-order threshold (`χ_market`). Controls how far `p_f` must be
            beyond the best quote before the agent uses a market order instead of a
            limit order.
        lambda_limit: Rate parameter for the exponential distribution used to price
            limit orders. Higher values place limit orders closer to the midpoint.
        state_logger: Optional callback that records each active tick's inputs and
            chosen action (used when building offline datasets).

    References:
        Mota Navarro, R., & Larralde, H. (2017). A detailed heterogeneous agent model
        for a single asset financial market with trading via an order book. PLoS ONE,
        12(2), e0170766.
    """

    __slots__ = (
        "p_active",
        "p_f",
        "sigma_delta_p_f",
        "x_opinion",
        "x_market",
        "lambda_limit",
        "_resting_order_id",
        "_state_logger",
    )

    def __init__(
        self,
        p_active: Decimal,
        initial_p_f: Decimal,
        sigma_delta_p_f: float,
        x_opinion: Decimal,
        x_market: Decimal,
        lambda_limit: float,
        state_logger: Callable[[dict[str, str]], None] | None = None,
    ):
        super().__init__()
        self.p_active = p_active
        self.p_f = Money(initial_p_f)
        self.sigma_delta_p_f = sigma_delta_p_f
        self.x_opinion = x_opinion
        self.x_market = x_market
        self.lambda_limit = lambda_limit
        self._resting_order_id: int | None = None
        self._state_logger = state_logger

    @staticmethod
    def _classify_logged_state(
        current_estimate: Decimal,
        best_ask: Decimal,
        best_bid: Decimal,
        x_market: Decimal,
    ) -> tuple[Decimal, Decimal, str]:
        market_buy_threshold = (best_ask * (Decimal(1) + x_market)).quantize(FOUR_DP)
        market_sell_threshold = (best_bid * (Decimal(1) - x_market)).quantize(FOUR_DP)

        if current_estimate > market_buy_threshold:
            correct_action = "MARKET_BUY"
        elif current_estimate > best_ask:
            correct_action = "LIMIT_BUY"
        elif current_estimate < market_sell_threshold:
            correct_action = "MARKET_SELL"
        elif current_estimate < best_bid:
            correct_action = "LIMIT_SELL"
        else:
            correct_action = "ABSTAIN"

        return market_buy_threshold, market_sell_threshold, correct_action

    @override
    def decide(
        self,
        market_data: MarketData,
        news: NewsEvent | None,
        stats: "SimulationStats",
    ) -> OrderBase | None:
        """
        Update `p_f` and choose an order via the four-step rule of Mota Navarro & Larralde (2017).

        Steps:
            1. News update: if news fired this tick, shift `p_f` by a noisy draw around
               the news value.
            2. Activity gate: become active with probability `p_active`; otherwise skip
               this tick.
            3. Herding: if `p_f` is further than `x_opinion` from the spread midpoint,
               pull it back towards the midpoint.
            4. Order choice: compare `p_f` against `best_ask`, `best_bid`, and the
               `x_market` thresholds to pick MARKET_BUY, LIMIT_BUY, ABSTAIN,
               LIMIT_SELL, or MARKET_SELL.
        """

        # Update agent's current estimate of the stock's intrinsic value
        if news is not None:
            news_impact = random.gauss(mu=news.value, sigma=self.sigma_delta_p_f)
            self.p_f += Money(news_impact)

        # Decide whether the agent is active; inactive ticks are not recorded in
        # stats.decision_counts.
        if not random.random() < self.p_active:
            return None

        agent_class = type(self).__name__

        quotes = resolve_best_quotes(market_data)
        if quotes is None:
            return None
        best_ask, best_bid = quotes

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
        if self._state_logger is not None:
            logged_current_estimate = current_estimate.quantize(FOUR_DP)
            logged_best_ask = best_ask.quantize(FOUR_DP)
            logged_best_bid = best_bid.quantize(FOUR_DP)
            logged_x_market = self.x_market.quantize(FOUR_DP)
            market_buy_threshold, market_sell_threshold, correct_action = (
                self._classify_logged_state(
                    current_estimate=logged_current_estimate,
                    best_ask=logged_best_ask,
                    best_bid=logged_best_bid,
                    x_market=logged_x_market,
                )
            )
            self._state_logger(
                {
                    "tick": str(market_data.now),
                    "agent_id": str(self.id),
                    "current_estimate": str(logged_current_estimate),
                    "best_ask": str(logged_best_ask),
                    "best_bid": str(logged_best_bid),
                    "x_market": str(logged_x_market),
                    "market_buy_threshold": str(market_buy_threshold),
                    "market_sell_threshold": str(market_sell_threshold),
                    "correct_action": correct_action,
                }
            )

        if current_estimate > best_ask:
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
                    price=compute_limit_price(
                        mu_spread, TradeSignal.BUY, self.lambda_limit
                    ),
                    side=Side.BUY,
                    timestamp=market_data.now,
                    agent_id=self.id,
                )
        elif current_estimate < best_bid:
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
                    price=compute_limit_price(
                        mu_spread, TradeSignal.SELL, self.lambda_limit
                    ),
                    side=Side.SELL,
                    timestamp=market_data.now,
                    agent_id=self.id,
                )
        else:
            stats.record_decision(agent_class, "ABSTAIN")
            return None
