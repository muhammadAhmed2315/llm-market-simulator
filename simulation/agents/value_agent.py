from decimal import Decimal
import random
from typing import TYPE_CHECKING, Literal, override

from pydantic import BaseModel, Field, model_validator

from simulation.agents.llm_based.disposition import Disposition
from llms.BaseLLMClient import BaseLLMClient
from market_engine.api.market_data import MarketData
from simulation.agents.agent import Agent
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.side import Side

if TYPE_CHECKING:
    from simulation.simulation_stats import SimulationStats


class ToolCall(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    order_type: Literal["LIMIT", "HOLD"]
    price: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_fields(self) -> "ToolCall":
        if self.action == "HOLD":
            if self.order_type != "HOLD" or self.price != 0:
                raise ValueError("TODO")

        if self.action == "BUY" or self.action == "SELL":
            if self.order_type == "HOLD" or self.price < 0.01:
                raise ValueError("TODO")

        return self


TOOL_PROMPT = (
    f"You must respond with a trading decision using the following rules:"
    f"If you choose to HOLD: action must be 'HOLD', order_type must be 'HOLD', and price must be 0. "
    f"If you choose to BUY or SELL: action must be 'BUY' or 'SELL', order_type must be 'LIMIT', and price must be a float representing your desired limit price. The price must be at least 0.01."
    f"Note that the size of every order you make is ALWAYS 1."
)


class ValueAgent(Agent):
    def __init__(self, llm_client: BaseLLMClient, disposition: Disposition):
        super().__init__(cash=10_000)
        self._llm_client = llm_client
        self.disposition_name = disposition.name
        if disposition == Disposition.VALUE_INVESTOR:
            fair_value = Money(Decimal(random.uniform(15.0, 30.0)))
            self.prompt = disposition.value.format(fair_value=fair_value)
            print(fair_value)
        else:
            self.prompt = disposition.value

    @staticmethod
    def _convert_tool_call_to_order(
        tool_call: ToolCall, agent_id: int, timestamp: int
    ) -> OrderBase | None:
        if tool_call.action == "HOLD":
            return None

        if tool_call.order_type == "LIMIT":
            temp_side = Side.BUY if tool_call.action == "BUY" else Side.SELL
            return LimitOrder(
                size=1,
                side=temp_side,
                price=Money(tool_call.price),
                timestamp=timestamp,
                agent_id=agent_id,
            )

        if tool_call.order_type == "MARKET":
            temp_side = Side.BUY if tool_call.action == "BUY" else Side.SELL
            return MarketOrder(
                size=1,
                side=temp_side,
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
        last_twenty_prices = [t.price for t in market_data.all_trades[-20:]]
        best_bid = market_data.best_bid.price if market_data.best_bid else None
        best_ask = market_data.best_ask.price if market_data.best_ask else None
        spread = best_ask - best_bid if best_ask and best_bid else None
        cash = self.cash
        shares = self.portfolio

        info_prompt = (
            f"Here is some information about the current state of the market "
            f"Price of the last twenty trades: {last_twenty_prices} "
            f"Best bid: {best_bid} "
            f"Best ask: {best_ask} "
            f"Your cash: {cash} "
            f"The number of shares you currently own: {shares} "
            f"The current spread is: {spread} "
        )

        # print(
        #     f"{self.id}, {last_twenty_prices}, {best_bid}, {best_ask}, {cash}, {shares}"
        # )
        print(self.id, last_twenty_prices, cash)

        response = self._llm_client.generate(
            prompt=self.prompt + info_prompt + TOOL_PROMPT, schema=ToolCall
        )

        if not response:
            self.last_action = "HOLD"
            return

        self.last_action = response.action
        print(response)

        return self._convert_tool_call_to_order(
            tool_call=response, agent_id=self.id, timestamp=market_data.now
        )
