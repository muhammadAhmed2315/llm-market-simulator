from dataclasses import dataclass

from .money import Money


@dataclass(frozen=True, slots=True)
class Trade:
    """
    Immutable record of a single executed trade.

    Attributes:
        price: The price at which the trade executed.
        volume: The quantity of the asset traded.
        maker_order_id: ID of the maker (liquidity-providing) order.
        taker_order_id: ID of the taker (liquidity-consuming) order.
        timestamp: timestamp of when the trade was made.
    """

    price: Money
    volume: int
    maker_order_id: str
    taker_order_id: str
    timestamp: int
