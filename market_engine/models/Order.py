import uuid
from typing import Generic
from abc import ABC, abstractmethod
from typing import override
from .Money import Money
from .Side import Side
from .OrderView import LimitOrderView, MarketOrderView, TView


class OrderBase(ABC, Generic[TView]):
    def __init__(self, volume: int, side: Side) -> None:
        if volume <= 0:
            raise ValueError(f"order volume must be positive: {volume}")

        self._id = str(uuid.uuid4())
        self._volume = volume
        self._side = side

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
    def side(self) -> Side:
        return self._side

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

    @abstractmethod
    def snapshot(self) -> TView:
        pass

    @abstractmethod
    def __str__(self) -> str:
        pass


class MarketOrder(OrderBase[MarketOrderView]):
    @override
    def snapshot(self) -> MarketOrderView:
        return MarketOrderView(self.id, self.volume, self.side)

    @override
    def __str__(self) -> str:
        return f"MarketOrder {self._side} Order: {self._volume} ({self.short_id})"


class LimitOrder(OrderBase[LimitOrderView]):
    def __init__(self, volume: int, price: Money, side: Side) -> None:
        if price.amount <= 0:
            raise ValueError(f"order price must be positive: {price.amount}")
        self._price = price
        super().__init__(volume, side)

    @property
    def price(self) -> Money:
        return self._price

    @override
    def snapshot(self) -> LimitOrderView:
        return LimitOrderView(self.id, self.volume, self.price, self.side)

    @override
    def __str__(self) -> str:
        return f"LimitOrder {self._side} Order: {self._volume} @ {self._price} ({self.short_id})"
