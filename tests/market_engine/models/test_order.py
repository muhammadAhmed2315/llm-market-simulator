import pytest
from market_engine.models.Order import Order
from market_engine.models.Money import Money
from market_engine.models.Side import Side
from market_engine.models.OrderType import OrderType


def test_invalid_volume() -> None:
    """Ensure Order raises ValueError for non-positive volumes."""
    with pytest.raises(ValueError):
        Order(-100, Money(100), Side.BUY, OrderType.LIMIT)

    with pytest.raises(ValueError):
        Order(0, Money(100), Side.SELL, OrderType.LIMIT)


def test_invalid_price() -> None:
    """Ensure Order raises ValueError for negative or zero price values."""
    with pytest.raises(ValueError):
        Order(100, Money(-100), Side.BUY, OrderType.LIMIT)

    with pytest.raises(ValueError):
        Order(100, Money(0), Side.BUY, OrderType.LIMIT)


def test_properties() -> None:
    """Verify that Order properties are correctly initialized and accessible."""
    order = Order(100, Money(100), Side.BUY, OrderType.LIMIT)

    assert order.volume == 100
    assert order.price == Money(100)
    assert order.side == Side.BUY


def test_valid_fills() -> None:
    """Verify that partial and full fills correctly decrement the remaining volume."""
    order = Order(100, Money(100), Side.BUY, OrderType.LIMIT)

    order.fill(50)
    assert order.volume == 50

    order.fill(50)
    assert order.volume == 0


def test_invalid_fills() -> None:
    """Ensure fill() raises ValueError for negative amounts or exceeding available volume."""
    order = Order(100, Money(100), Side.SELL, OrderType.LIMIT)

    with pytest.raises(ValueError):
        order.fill(-100)

    with pytest.raises(ValueError):
        order.fill(101)
