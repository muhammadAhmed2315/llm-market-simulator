import uuid
from dataclasses import dataclass
from .Money import Money
from .Side import Side
from .OrderType import OrderType


@dataclass(frozen=True)
class OrderView:
    """
    Immutable, read-only snapshot of an Order.

    Attributes:
        id (str): Unique identifier of the order.
        volume (int): Remaining order volume.
        price (Money): Limit price of the order.
        side (Side): Order side (i.e.,, BUY or SELL).
        order_type (OrderType): Type of order (i.e., MARKET or LIMIT).
    """

    id: str
    volume: int
    price: Money
    side: Side
    order_type: OrderType


class Order:
    """
    Represents a trading order.
    """

    __slots__ = ("_id", "_volume", "_price", "_side", "_order_type")

    def __init__(self, volume: int, price: Money, side: Side, order_type: OrderType):
        if volume <= 0:
            raise ValueError(f"order volume must be positive: {volume}")
        elif price.amount <= 0:
            raise ValueError(f"order price must be positive: {price.amount}")

        self._id = str(uuid.uuid4())
        self._volume = volume
        self._price = price
        self._side = side
        self._order_type = order_type

    @property
    def id(self) -> str:
        return self._id

    @property
    def short_id(self) -> str:
        return self._id[:8]

    @property
    def volume(self) -> int:
        return self._volume

    @property
    def price(self) -> Money:
        return self._price

    @property
    def side(self) -> Side:
        return self._side

    @property
    def order_type(self) -> OrderType:
        return self._order_type

    def snapshot(self) -> OrderView:
        """Returns a read-only, immutable snapshot of the Order object."""
        return OrderView(self.id, self.volume, self.price, self.side, self.order_type)

    def fill(self, qty: int) -> None:
        """
        Fills part (or all) of the order by reducing the remaining volume by `qty`.

        Raises a ValueError if `qty` is non-positive or exceed the current order volume.
        """
        if qty <= 0:
            raise ValueError(
                f"order fill quantity cannot be less than or equal to 0: {qty}"
            )
        elif qty > self._volume:
            raise ValueError(
                f"order fill quantity cannot be greater than order volume: {qty}"
            )
        self._volume -= qty

    def __str__(self) -> str:
        return f"{self._order_type} {self._side} Order: {self._volume} @ {self._price} ({self.id[:8]})"
