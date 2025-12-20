from dataclasses import dataclass
from .Money import Money

# TODO: Add timestamp?


@dataclass(frozen=True, slots=True)
class Trade:
    price: Money
    volume: int
    maker_order_id: str
    taker_order_id: str
