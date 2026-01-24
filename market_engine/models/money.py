from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext
from functools import total_ordering
from typing import Any

# sensible default precision for money
getcontext().prec = 28


@total_ordering
@dataclass(frozen=True)
class Money:
    """
    Immutable value object used to represent a monetary amount.

    Internally uses Decimal for exact arithmetic and predictable behaviour.
    Supports comparison, addition, subtraction, and multiplication (by integers).

    Attributes:
        amount (Decimal): The monetary value represented by this object.
    """

    amount: Decimal

    def __post_init__(self):
        """
        Normalises and validates the monetary amount after initialisation.

        Ensures the provided value is a `Decimal` instance, and ensures the value is
        not a NaN or infinite value.
        """
        if isinstance(self.amount, bool):
            raise TypeError("Money cannot be constructed from bool")

        if isinstance(self.amount, Decimal):
            value = self.amount
        elif isinstance(self.amount, float):
            value = Decimal(str(self.amount))
        else:
            value = Decimal(self.amount)
        object.__setattr__(self, "amount", value)

        if self.amount.is_nan():
            raise ValueError("Money amount cannot be NaN")
        if self.amount.is_infinite():
            raise ValueError("Money amount must be finite")

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Money):
            return self.amount == other.amount
        return NotImplemented

    def __lt__(self, other: Money) -> bool:
        if isinstance(other, Money):
            return self.amount < other.amount
        return NotImplemented

    def __add__(self, other: Money) -> Money:
        if isinstance(other, Money):
            return Money(self.amount + other.amount)
        return NotImplemented

    def __radd__(self, other: Money | int) -> Money:
        if other == 0:
            return self
        elif isinstance(other, Money):
            return self.__add__(other)
        return NotImplemented

    def __sub__(self, other: Money) -> Money:
        if isinstance(other, Money):
            return Money(self.amount - other.amount)
        return NotImplemented

    def __mul__(self, other: int | float | Decimal) -> Money:
        if isinstance(other, bool):
            return NotImplemented
        if isinstance(other, (int, float, Decimal)):
            if isinstance(other, float):
                multiplier = Decimal(str(other))
            else:
                multiplier = Decimal(other)
            return Money(self.amount * multiplier)
        return NotImplemented

    def __rmul__(self, other: int | float | Decimal) -> Money:
        if isinstance(other, bool):
            return NotImplemented
        if isinstance(other, (int, float, Decimal)):
            return self.__mul__(other)
        return NotImplemented

    def __truediv__(self, other: int) -> Money:
        if isinstance(other, int):
            return self.amount / other
        return NotImplemented

    def __str__(self) -> str:
        return f"Money({self.amount})"
