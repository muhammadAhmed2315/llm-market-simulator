import random
from decimal import Decimal
from typing import TYPE_CHECKING, override

from llms.BaseLLMClient import BaseLLMClient
from market_engine.api.market_data import MarketData
from simulation.agents.agent import Agent
from simulation.agents.fundamental_agent import (
    compute_limit_price,
    resolve_best_quotes,
)
from simulation.agents.llm_prompts import PromptInputs, get_prompt_variant
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.side import Side
from utils.models.trade_signal import TradeSignal

if TYPE_CHECKING:
    from simulation.simulation_stats import SimulationStats


class LLMFundamentalAgent(Agent):
    """
    Hybrid fundamental agent that delegates step-4 order classification to an LLM.

    The news update, activity gate, and herding adjustment in `decide()` match the
    rule-based `FundamentalAgent`; only the final five-way classification
    (MARKET_BUY, LIMIT_BUY, ABSTAIN, LIMIT_SELL, MARKET_SELL) is delegated to the
    LLM so any divergence from the baseline is attributable to the model.

    `prompt_variant` selects the prompt template and response schema from
    `simulation/agents/llm_prompts.py`.
    """

    __slots__ = (
        "p_active",
        "p_f",
        "sigma_delta_p_f",
        "x_opinion",
        "x_market",
        "lambda_limit",
        "_resting_order_id",
        "_llm_client",
        "_prompt_variant",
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
        prompt_variant: str,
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
        self._prompt_variant = get_prompt_variant(prompt_variant)

    @staticmethod
    def _convert_tool_call_to_order(
        action: str,
        agent_id: int,
        timestamp: int,
        limit_buy_price: Money | None,
        limit_sell_price: Money | None,
    ) -> OrderBase | None:
        if action == "ABSTAIN":
            return None

        elif action == "MARKET_BUY":
            return MarketOrder(
                size=1, side=Side.BUY, timestamp=timestamp, agent_id=agent_id
            )

        elif action == "MARKET_SELL":
            return MarketOrder(
                size=1, side=Side.SELL, timestamp=timestamp, agent_id=agent_id
            )

        elif action == "LIMIT_BUY":
            return LimitOrder(
                size=1,
                side=Side.BUY,
                price=limit_buy_price,
                timestamp=timestamp,
                agent_id=agent_id,
            )

        elif action == "LIMIT_SELL":
            return LimitOrder(
                size=1,
                side=Side.SELL,
                price=limit_sell_price,
                timestamp=timestamp,
                agent_id=agent_id,
            )

    @override
    def decide(
        self,
        market_data: MarketData,
        news: NewsEvent | None,
        stats: "SimulationStats",
    ) -> OrderBase | None:
        """
        Update `p_f` via news and herding, then ask the LLM to classify the order action.

        Follows the same news, activity-gate, and herding steps as `FundamentalAgent`,
        but queries `_llm_client` for the five-way action instead of applying the
        threshold rules directly.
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
            # Active but unable to act (empty side, no trade yet): counts as an abstain.
            stats.record_decision(agent_class, "ABSTAIN")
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

        current_estimate = self.p_f.amount
        # Round x_market for the prompt: unrounded it can run to ~55 decimal places,
        # which confused the LLMs. Thresholds are pre-computed so variants that show
        # them only ask the model to compare values, not do arithmetic.
        rounded_x_market = Decimal(str(round(float(self.x_market), 4)))
        market_buy_threshold = Money(best_ask * (Decimal(1) + self.x_market)).amount
        market_sell_threshold = Money(best_bid * (Decimal(1) - self.x_market)).amount

        state = PromptInputs(
            current_estimate=str(current_estimate),
            best_ask=str(best_ask),
            best_bid=str(best_bid),
            x_market=str(rounded_x_market),
            market_buy_threshold=str(market_buy_threshold),
            market_sell_threshold=str(market_sell_threshold),
        )
        # The live experiment runs sent the prompt with a trailing newline; keep it
        # so re-runs send byte-identical prompts.
        prompt = self._prompt_variant.render(state) + "\n"

        response = self._llm_client.generate(
            prompt=prompt, schema=self._prompt_variant.schema
        )

        if not response:
            # No usable answer after retries: recorded as ABSTAIN in decision_counts
            # and separately counted in llm_failures so failures and deliberate
            # abstentions can be told apart.
            stats.record_decision(agent_class, "ABSTAIN")
            stats.record_llm_failure(market_data.now)
            return

        limit_buy_price = compute_limit_price(mu_spread, TradeSignal.BUY, self.lambda_limit)
        limit_sell_price = compute_limit_price(mu_spread, TradeSignal.SELL, self.lambda_limit)

        action = self._prompt_variant.to_action(response.action)
        stats.record_decision(agent_class, action)

        return self._convert_tool_call_to_order(
            action=action,
            agent_id=self.id,
            timestamp=market_data.now,
            limit_buy_price=limit_buy_price,
            limit_sell_price=limit_sell_price,
        )
