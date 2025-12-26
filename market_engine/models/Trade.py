from dataclasses import dataclass
from .Money import Money

# TODO: Add timestamp?


@dataclass(frozen=True, slots=True)
class Trade:
    """
    Immutable record of a single executed trade.

    Attributes:
        price (Money): The price at which the trade executed.
        volume (int): The quantity of the asset traded.
        maker_order_id (str): ID of the maker (liquidity-providing) order.
        taker_order_id (str): ID of the taker (liquidity-consuming) order.
    """

    price: Money
    volume: int
    maker_order_id: str
    taker_order_id: str
