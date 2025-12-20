from dataclasses import dataclass
from .Money import Money

# TODO: Add timestamp?


@dataclass(frozen=True, slots=True)
class Trade:
    """
    Immutable record of a single executed trade.

    Attributes:
        price: The execution price per unit.
        volume: The quantity of assets exchanged.
        maker_order_id: Unique identifier for the providing (passive) order.
        taker_order_id: Unique identifier for the aggressive (liquidity-taking) order.
    """

    price: Money
    volume: int
    maker_order_id: str
    taker_order_id: str
