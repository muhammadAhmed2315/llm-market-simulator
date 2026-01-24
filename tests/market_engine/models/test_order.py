import pytest

from market_engine.models.money import Money
from market_engine.models.order import LimitOrder
from market_engine.models.side import Side


def test_invalid_volume() -> None:
    """Ensure Order raises ValueError for non-positive volumes."""
    with pytest.raises(ValueError):
        LimitOrder(-100, Money(100), Side.BUY, 0, "")

    with pytest.raises(ValueError):
        LimitOrder(0, Money(100), Side.SELL, 0, "")


def test_invalid_price() -> None:
    """Ensure Order raises ValueError for negative or zero price values."""
    with pytest.raises(ValueError):
        LimitOrder(100, Money(-100), Side.BUY, 0, "")

    with pytest.raises(ValueError):
        LimitOrder(100, Money(0), Side.BUY, 0, "")


def test_properties() -> None:
    """Verify that Order properties are correctly initialized and accessible."""
    order = LimitOrder(100, Money(100), Side.BUY, 0, "")

    assert order.volume == 100
    assert order.price == Money(100)
    assert order.side == Side.BUY


def test_valid_fills() -> None:
    """Verify that partial and full fills correctly decrement the remaining volume."""
    order = LimitOrder(100, Money(100), Side.BUY, 0, "")

    order.fill(50)
    assert order.volume == 50

    order.fill(50)
    assert order.volume == 0


def test_invalid_fills() -> None:
    """Ensure fill() raises ValueError for negative amounts or exceeding available volume."""
    order = LimitOrder(100, Money(100), Side.SELL, 0, "")

    with pytest.raises(ValueError):
        order.fill(-100)

    with pytest.raises(ValueError):
        order.fill(101)
