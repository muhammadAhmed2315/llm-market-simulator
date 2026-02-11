from dataclasses import dataclass

from utils.models.side import Side

from .money import Money


@dataclass(frozen=True, slots=True)
class TradeView:
    """
    Immutable, read-only snapshot of a Trade, to be exposed to all agents.

    Attributes:
         price: The price at which the trade executed.
         volume: The quantity of the asset traded.
         timestamp: timestamp of when the trade was made.
    """

    price: Money
    volume: int
    timestamp: int


@dataclass(frozen=True, slots=True)
class AgentTradeView:
    """
    Immutable, read-only snapshot of a Trade, to be exposed to the agent who took part
    in that trade.

    Attributes:
         price: The price at which the trade executed.
         volume: The quantity of the asset traded.
         timestamp: timestamp of when the trade was made.
    """

    price: Money
    volume: int
    timestamp: int
    side: Side


@dataclass(frozen=True, slots=True)
class Trade:
    """
    Immutable record of a single executed trade.

    Attributes:
        price: The price at which the trade executed.
        volume: The quantity of the asset traded.
        timestamp: timestamp of when the trade was made.
        maker_order_id: ID of the maker (liquidity-providing) order.
        taker_order_id: ID of the taker (liquidity-consuming) order.
        maker_agent_id: ID of the agent who placed the maker order.
        taker_agent_id: ID of the agent who placed the taker order.
    """

    id: int
    price: Money
    volume: int
    timestamp: int
    maker_order_id: int
    taker_order_id: int
    maker_agent_id: int
    taker_agent_id: int
    maker_side: Side
    taker_side: Side

    def to_view(self) -> TradeView:
        return TradeView(self.price, self.volume, self.timestamp)

    def to_agent_view(self, agent_id: int) -> AgentTradeView:
        if self.maker_agent_id == agent_id:
            return AgentTradeView(
                self.price, self.volume, self.timestamp, self.maker_side
            )
        elif self.taker_agent_id == agent_id:
            return AgentTradeView(
                self.price, self.volume, self.timestamp, self.taker_side
            )
        else:
            raise ValueError(f"invalid agent id: {agent_id}")
