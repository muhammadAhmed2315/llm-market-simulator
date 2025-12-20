from dataclasses import dataclass
from .Money import Money

# TODO: Add timestamp?


@dataclass(frozen=True, slots=True)
class Trade:
    """
    Immutable record of a single executed trade.
    """

    price: Money
    volume: int
    maker_order_id: str
    taker_order_id: str
