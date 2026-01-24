from dataclasses import dataclass

from .money import Money


@dataclass(frozen=True, slots=True)
class TradeView:
    """
     Immutable, read-only snapshot of a Trade, to be exposed to agents.

    Attributes:
         price: The price at which the trade executed.
         volume: The quantity of the asset traded.
         timestamp: timestamp of when the trade was made.
    """

    price: Money
    volume: int
    timestamp: int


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

    price: Money
    volume: int
    timestamp: int
    maker_order_id: str
    taker_order_id: str
    maker_agent_id: str
    taker_agent_id: str

    def to_view(self) -> TradeView:
        return TradeView(self.price, self.volume, self.timestamp)
