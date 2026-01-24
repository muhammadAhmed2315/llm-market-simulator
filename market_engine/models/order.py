import uuid
from abc import ABC, abstractmethod
from typing import Generic, override

from utils.clock import ClockView

from .money import Money
from .order_view import LimitOrderView, MarketOrderView, TView
from .side import Side


class OrderBase(ABC, Generic[TView]):
    def __init__(self, volume: int, side: Side, timestamp: int, agent_id: str) -> None:
        if volume <= 0:
            raise ValueError(f"order volume must be positive: {volume}")

        self._id = str(uuid.uuid4())
        self._volume = volume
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
    def volume(self) -> int:
        return self._volume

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
        return MarketOrderView(self.id, self.volume, self.side, self.timestamp)

    @override
    def __str__(self) -> str:
        return f"MarketOrder ({self.short_agent_id} @ {self._timestamp}): {self._volume} ({self.short_id})"


class LimitOrder(OrderBase[LimitOrderView]):
    def __init__(
        self, volume: int, price: Money, side: Side, timestamp: int, agent_id: str
    ) -> None:
        if price.amount <= 0:
            raise ValueError(f"order price must be positive: {price.amount}")
        self._price = price
        super().__init__(volume, side, timestamp, agent_id)

    @property
    def price(self) -> Money:
        return self._price

    @override
    def snapshot(self) -> LimitOrderView:
        return LimitOrderView(
            self.id, self.volume, self.price, self.side, self.timestamp
        )

    @override
    def __str__(self) -> str:
        return f"LimitOrder ({self.short_agent_id} @ {self._timestamp}): {self._volume} @ {self._price} ({self.short_id})"
