import random
from decimal import Decimal
from typing import TYPE_CHECKING, Literal, override

from pydantic import BaseModel


from config import settings
from llms.BaseLLMClient import BaseLLMClient
from market_engine.api.market_data import MarketData
from simulation.agents.agent import Agent
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.side import Side
from utils.models.trade_signal import TradeSignal

if TYPE_CHECKING:
    from simulation.simulation_stats import SimulationStats


class ToolCall(BaseModel):
    action: Literal["MARKET_BUY", "MARKET_SELL", "LIMIT_BUY", "LIMIT_SELL", "ABSTAIN"]


PROMPT = (
    "You are a fundamental trader. You believe the stock has an intrinsic value and "
    "you compare it to current market prices to decide whether to buy, sell, or abstain.\n\n"
    "<market_data>\n"
    "Your estimated intrinsic value of the stock: ${current_estimate}\n"
    "Best ask (lowest sell offer): ${best_ask}\n"
    "Best bid (highest buy offer): ${best_bid}\n"
    "Market buy threshold: ${market_buy_threshold}\n"
    "Market sell threshold: ${market_sell_threshold}\n"
    "</market_data>\n\n"
    "<decision_rules>\n"
    "Follow these steps in order:\n\n"
    "1. If your estimate is above the best ask, you want to BUY:\n"
    "   a. If your estimate is also above the market buy threshold, place a MARKET_BUY.\n"
    "   b. Otherwise, place a LIMIT_BUY.\n\n"
    "2. If your estimate is below the best bid, you want to SELL:\n"
    "   a. If your estimate is also below the market sell threshold, place a MARKET_SELL.\n"
    "   b. Otherwise, place a LIMIT_SELL.\n\n"
    "3. If your estimate is between the best bid and best ask (inclusive), ABSTAIN.\n"
    "</decision_rules>\n\n"
    "<output_format>\n"
    'Respond with a single JSON object: {{"action": "<ACTION>"}} where ACTION is one of: '
    "MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, ABSTAIN. "
    "Do not include any other text before or after the JSON.\n"
    "</output_format>\n\n"
    "<examples>\n"
    "<example>\n"
    "Input: estimate=$23.10, best_ask=$22.80, best_bid=$22.70, market_buy_threshold=$23.03\n"
    "Reasoning: $23.10 > $22.80 (estimate > best_ask), so I want to BUY. "
    "$23.10 > $23.03 (estimate > market_buy_threshold), so MARKET_BUY.\n"
    'Output: {{"action": "MARKET_BUY"}}\n'
    "</example>\n\n"
    "<example>\n"
    "Input: estimate=$22.85, best_ask=$22.80, best_bid=$22.70, market_buy_threshold=$23.03\n"
    "Reasoning: $22.85 > $22.80 (estimate > best_ask), so I want to BUY. "
    "$22.85 < $23.03 (estimate < market_buy_threshold), so LIMIT_BUY.\n"
    'Output: {{"action": "LIMIT_BUY"}}\n'
    "</example>\n\n"
    "<example>\n"
    "Input: estimate=$22.60, best_ask=$22.80, best_bid=$22.70, market_sell_threshold=$22.47\n"
    "Reasoning: $22.60 < $22.70 (estimate < best_bid), so I want to SELL. "
    "$22.60 > $22.47 (estimate > market_sell_threshold), so LIMIT_SELL.\n"
    'Output: {{"action": "LIMIT_SELL"}}\n'
    "</example>\n\n"
    "<example>\n"
    "Input: estimate=$22.40, best_ask=$22.80, best_bid=$22.70, market_sell_threshold=$22.47\n"
    "Reasoning: $22.40 < $22.70 (estimate < best_bid), so I want to SELL. "
    "$22.40 < $22.47 (estimate < market_sell_threshold), so MARKET_SELL.\n"
    'Output: {{"action": "MARKET_SELL"}}\n'
    "</example>\n\n"
    "<example>\n"
    "Input: estimate=$22.75, best_ask=$22.80, best_bid=$22.70\n"
    "Reasoning: $22.70 <= $22.75 <= $22.80 (best_bid <= estimate <= best_ask), so ABSTAIN.\n"
    'Output: {{"action": "ABSTAIN"}}\n'
    "</example>\n"
    "</examples>\n"
)


class LLMFundamentalAgent(Agent):
    __slots__ = (
        "p_active",
        "p_f",
        "sigma_delta_p_f",
        "x_opinion",
        "x_market",
        "lambda_limit",
        "_resting_order_id",
        "_llm_client",
    )

    def __init__(
        self,
        p_active: Decimal,
        initial_p_f: Decimal,
        sigma_delta_p_f: float,
        x_opinion: Decimal,
        x_market: Decimal,
        lambda_limit: float,
        llm_client: BaseLLMClient,
    ):
        super().__init__()
        self.p_active = p_active
        self.p_f = Money(initial_p_f)
        self.sigma_delta_p_f = sigma_delta_p_f
        self.x_opinion = x_opinion
        self.x_market = x_market
        self.lambda_limit = lambda_limit
        self._resting_order_id: int | None = None
        self._llm_client = llm_client

    @staticmethod
    def _convert_tool_call_to_order(
        tool_call: ToolCall,
        agent_id: int,
        timestamp: int,
        limit_buy_price: Money | None,
        limit_sell_price: Money | None,
    ) -> OrderBase | None:
        if tool_call.action == "ABSTAIN":
            return None

        elif tool_call.action == "MARKET_BUY":
            return MarketOrder(
                size=1, side=Side.BUY, timestamp=timestamp, agent_id=agent_id
            )

        elif tool_call.action == "MARKET_SELL":
            return MarketOrder(
                size=1, side=Side.SELL, timestamp=timestamp, agent_id=agent_id
            )

        elif tool_call.action == "LIMIT_BUY":
            return LimitOrder(
                size=1,
                side=Side.BUY,
                price=limit_buy_price,
                timestamp=timestamp,
                agent_id=agent_id,
            )

        elif tool_call.action == "LIMIT_SELL":
            return LimitOrder(
                size=1,
                side=Side.SELL,
                price=limit_sell_price,
                timestamp=timestamp,
                agent_id=agent_id,
            )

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

        # Decide if the agent is active. Inactive ticks are not recorded as
        # decisions — only the active branch below contributes.
        if not random.random() < self.p_active:
            return None

        agent_class = type(self).__name__

        # Resolve best ask and best bid, falling back to last trade price if one
        # side of the book has been swept (e.g. by a burst of technical market orders)
        best_ask_raw = market_data.best_ask
        best_bid_raw = market_data.best_bid

        if best_ask_raw is None or best_bid_raw is None:
            # Active but unable to act — counts as an abstain.
            stats.record_decision(agent_class, "ABSTAIN")
            return None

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

        # Pre-compute the market-order thresholds so the LLM only has to compare
        # values, not perform arithmetic. Wrap in Money() to keep the displayed
        # precision consistent with best_ask / best_bid.
        market_buy_threshold = Money(best_ask * (Decimal(1) + self.x_market)).amount
        market_sell_threshold = Money(best_bid * (Decimal(1) - self.x_market)).amount

        prompt = PROMPT.format(
            current_estimate=self.p_f.amount,
            best_ask=best_ask,
            best_bid=best_bid,
            market_buy_threshold=market_buy_threshold,
            market_sell_threshold=market_sell_threshold,
        )

        # Query the LLM
        response = self._llm_client.generate(prompt=prompt, schema=ToolCall)

        if not response:
            # LLM call failed — active but no trade placed.
            stats.record_decision(agent_class, "ABSTAIN")
            return

        limit_buy_price = self._compute_limit_price(mu_spread, TradeSignal.BUY)
        limit_sell_price = self._compute_limit_price(mu_spread, TradeSignal.SELL)

        stats.record_decision(agent_class, response.action)

        return self._convert_tool_call_to_order(
            tool_call=response,
            agent_id=self.id,
            timestamp=market_data.now,
            limit_buy_price=limit_buy_price,
            limit_sell_price=limit_sell_price,
        )
