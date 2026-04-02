- Dispositions:
  - VALUE_INVESTOR = "You are a value investor. You believe this asset's true value is {fair_value}. Compare the current market price to {fair_value}: if the market price is more than $1 above {fair_value}, the asset is overvalued and you must sell. If the market price is more than $1 below {fair_value}, the asset is undervalued and you must buy. If the market price is within $1 of {fair_value}, you hold."
  - CONTRARIAN = "You are a contrarian investor. You believe market sentiment usually overshoots. If prices have been rising steadily and sentiment seems euphoric, you sell expecting a correction. If prices have been falling steadily and sentiment seems fearful, you buy expecting a recovery. If there is no clear trend to fade, you hold."
- random.seed(42)
- np.random.seed(42)
- 50 VALUE_INVESTORS
- 50 CONTRARIANS
- Initial agent portfolio = 50
- Initial agent cash = 10_000
- Agent anchor prices: $24.59, $15.38, $19.13, $18.35, $26.05, $25.15, $28.38, $16.30, $21.33, $15.45, $18.28, $22.58, $15.40, $17.98, $24.75, $23.17, $18.31, $23.84, $27.14, $15.10, $27.09, $25.47, $20.10, $17.33, $29.36, $20.05, $16.39, $16.45, $27.71, $24.06, $27.11, $25.95, $23.04, $29.60, $20.68, $23.28, $27.44, $24.28, $27.93, $23.66, $25.57, $15.69, $18.42, $19.34, $16.20, $18.49, $16.52, $19.17, $24.54, $20.47
- Mean anchor price: $21.76

- Order book initialisation:
  ```
  initial_orders = [
    # Bids
    LimitOrder(
        size=5, price=Money(25), side=Side.BUY, timestamp=0, agent_id=0
    ),
    LimitOrder(
        size=8, price=Money(21.50), side=Side.BUY, timestamp=0, agent_id=1
    ),
    LimitOrder(size=3, price=Money(21), side=Side.BUY, timestamp=0, agent_id=2),
    # Asks
    LimitOrder(
        size=4, price=Money(23), side=Side.SELL, timestamp=0, agent_id=3
    ),
    LimitOrder(
        size=6, price=Money(23.5), side=Side.SELL, timestamp=0, agent_id=4
    ),
    LimitOrder(
        size=2, price=Money(24), side=Side.SELL, timestamp=0, agent_id=5
    ),
  ]
  for order in initial_orders:
      self.order_book.place_order(order)
  ```
- Ran for 1_000 timesteps
- Model = qwen3.5:2b
- Model temperature = 0.8
- Order types = LIMIT BUY, LIMIT SELL, HOLD
- Order size = 1

VALUE_AGENT.PY:
from decimal import Decimal
import random
from typing import Literal, override

from pydantic import BaseModel, Field, model_validator

from simulation.agents.llm_based.disposition import Disposition
from llms.LLMClient import LLMClient
from market_engine.api.market_data import MarketData
from simulation.agents.agent import Agent
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.side import Side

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
def **init**(self, llm_client: LLMClient, disposition: Disposition):
super().**init**(cash=10_000)
self.\_llm_client = llm_client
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
        self, market_data: MarketData, news: NewsEvent | None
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
