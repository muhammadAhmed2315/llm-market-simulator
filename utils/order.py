import uuid
from abc import ABC, abstractmethod
from typing import Generic, override

from market_engine.models.money import Money
from utils.side import Side

from .order_view import LimitOrderView, MarketOrderView, TView


class OrderBase(ABC, Generic[TView]):
    __slots__ = ("_id", "_size", "_side", "_timestamp", "_agent_id")

    def __init__(self, size: int, side: Side, timestamp: int, agent_id: str) -> None:
        if size <= 0:
            raise ValueError(f"order size must be positive: {size}")

        self._id = str(uuid.uuid4())
        self._size = size
        self._side = side
        self._timestamp = timestamp
        self._agent_id = agent_id

    @property
    def id(self) -> str:
        return self._id

    @property
    def short_id(self) -> str:
        return self._id[:8]

    @property
    def size(self) -> int:
        return self._size

    @property
    def side(self) -> Side:
        return self._side

    @property
    def timestamp(self) -> int:
        return self._timestamp

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def short_agent_id(self) -> str:
        return self._agent_id[:8]

    def fill(self, qty: int) -> None:
        """
        Fills part (or all) of the order by reducing the remaining size by `qty`.

        Raises a ValueError if `qty` is non-positive or exceed the current order size.
        """
        if qty <= 0:
            raise ValueError(
                f"order fill quantity cannot be less than or equal to 0: {qty}"
            )
        elif qty > self._size:
            raise ValueError(
                f"order fill quantity cannot be greater than order size: {qty}"
            )
        self._size -= qty

    @abstractmethod
    def to_view(self) -> TView:
        pass

    @abstractmethod
    def __str__(self) -> str:
        pass


class MarketOrder(OrderBase[MarketOrderView]):
    __slots__ = ()

    @override
    def to_view(self) -> MarketOrderView:
        return MarketOrderView(self.id, self.size, self.side, self.timestamp)

    @override
    def __str__(self) -> str:
        return f"Market{self.side.name} Order [ID: {self.short_id}, Agent: {self.short_agent_id}, Time: {self._timestamp}, Size: {self._size}]"


class LimitOrder(OrderBase[LimitOrderView]):
    __slots__ = ("_price",)

    def __init__(
        self, size: int, price: Money, side: Side, timestamp: int, agent_id: str
    ) -> None:
        if price.amount <= 0:
            raise ValueError(f"order price must be positive: {price.amount}")
        self._price = price
        super().__init__(size, side, timestamp, agent_id)

    @property
    def price(self) -> Money:
        return self._price

    @override
    def to_view(self) -> LimitOrderView:
        return LimitOrderView(self.id, self.size, self.price, self.side, self.timestamp)

    @override
    def __str__(self) -> str:
        return f"Limit{self.side.name} Order [ID: {self.short_id}, Agent: {self.short_agent_id}, Time: {self._timestamp}, Size: {self._size}, Price: {self._price}]"
