import uuid
from abc import ABC, abstractmethod
from typing import Generic, override


from market_engine.models.money import Money
from .order_view import LimitOrderView, MarketOrderView, TView
from utils.side import Side


class OrderBase(ABC, Generic[TView]):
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
    @override
    def to_view(self) -> MarketOrderView:
        return MarketOrderView(self.id, self.size, self.side, self.timestamp)

    @override
    def __str__(self) -> str:
        return f"MarketOrder ({self.short_agent_id} @ {self._timestamp}): {self._size} ({self.short_id})"


class LimitOrder(OrderBase[LimitOrderView]):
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
        return f"LimitOrder ({self.short_agent_id} @ {self._timestamp}): {self._size} @ {self._price} ({self.short_id})"
