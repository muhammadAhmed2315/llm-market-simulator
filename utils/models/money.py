from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, getcontext
from typing import Any

from config import settings

# sensible default precision for money
getcontext().prec = settings.MONEY_DECIMAL_PRECISION

TWO_PLACES = settings.MONEY_QUANTIZATION_TEMPLATE


@dataclass(frozen=True, slots=True)
class Money:
    """
    Immutable value object used to represent a monetary amount.

    Internally uses Decimal for exact arithmetic and predictable behaviour.
    Values are always stored quantized to two decimal places; intermediate
    arithmetic is carried out at full Decimal precision before the result
    is quantized on construction.

    Supports comparison, addition, subtraction, and multiplication (by scalars).

    Attributes:
        amount (Decimal): The monetary value, always quantized to 2 d.p.
    """

    amount: Decimal

    def __post_init__(self) -> None:
        """
        Normalises, validates, and quantizes the monetary amount after
        initialisation.

        Ensures the provided value is converted to a `Decimal`, rejects NaN
        and infinite values, and rounds to two decimal places using
        banker's rounding (ROUND_HALF_EVEN).
        """
        amount = self.amount

        if isinstance(amount, bool):
            raise TypeError("Money cannot be constructed from bool")

        if not isinstance(amount, Decimal):
            # A float is converted via its shortest repr (2.675 -> Decimal("2.675")),
            # not its exact binary value (2.67499999...), the same way __mul__ and
            # __truediv__ convert float scalars, so Money(2.675) == Money(1) * 2.675.
            amount = Decimal(str(amount)) if isinstance(amount, float) else Decimal(amount)

        if not amount.is_finite():
            raise ValueError("Money amount must be finite (not NaN or Infinity)")

        object.__setattr__(
            self, "amount", amount.quantize(TWO_PLACES, rounding=ROUND_HALF_EVEN)
        )

    # --- comparison -----------------------------------------------------------

    def __eq__(self, other: Any) -> bool:
        if type(other) is Money:
            return self.amount == other.amount
        return NotImplemented

    def __lt__(self, other: Money) -> bool:
        if type(other) is Money:
            return self.amount < other.amount
        return NotImplemented

    def __le__(self, other):
        if type(other) is Money:
            return self.amount <= other.amount
        return NotImplemented

    def __gt__(self, other):
        if type(other) is Money:
            return self.amount > other.amount
        return NotImplemented

    def __ge__(self, other):
        if type(other) is Money:
            return self.amount >= other.amount
        return NotImplemented

    # --- arithmetic -----------------------------------------------------------

    def __add__(self, other: Money) -> Money:
        if type(other) is Money:
            return Money(self.amount + other.amount)
        return NotImplemented

    def __radd__(self, other: Money | int) -> Money:
        if other == 0:
            return self
        if type(other) is Money:
            return self.__add__(other)
        return NotImplemented

    def __sub__(self, other: Money) -> Money:
        if type(other) is Money:
            return Money(self.amount - other.amount)
        return NotImplemented

    def __mul__(self, other: int | Decimal | float) -> Money:
        if isinstance(other, bool):
            return NotImplemented
        if isinstance(other, (int, Decimal, float)):
            multiplier = (
                Decimal(str(other)) if isinstance(other, float) else Decimal(other)
            )
            return Money(self.amount * multiplier)
        return NotImplemented

    def __rmul__(self, other: int | Decimal | float) -> Money:
        if isinstance(other, bool):
            return NotImplemented
        if isinstance(other, (int, Decimal, float)):
            return self.__mul__(other)
        return NotImplemented

    def __truediv__(self, other: int | Decimal | float | Money) -> Money | Decimal:
        if isinstance(other, bool):
            return NotImplemented
        if type(other) is Money:
            # ratio – full precision, not Money
            return self.amount / other.amount
        if isinstance(other, (int, Decimal, float)):
            divisor = (
                Decimal(str(other)) if isinstance(other, float) else Decimal(other)
            )
            return Money(self.amount / divisor)
        return NotImplemented

    # --- display --------------------------------------------------------------

    def __str__(self) -> str:
        return f"${self.amount}"

    def __repr__(self) -> str:
        return f"${self.amount}"
