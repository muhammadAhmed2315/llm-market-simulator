import pytest

from utils.models.money import Money
from utils.models.order import LimitOrder
from utils.models.side import Side


def test_invalid_volume() -> None:
    with pytest.raises(ValueError):
        LimitOrder(-100, Money(100), Side.BUY, 0, "")

    with pytest.raises(ValueError):
        LimitOrder(0, Money(100), Side.SELL, 0, "")


def test_invalid_price() -> None:
    with pytest.raises(ValueError):
        LimitOrder(100, Money(-100), Side.BUY, 0, "")

    with pytest.raises(ValueError):
        LimitOrder(100, Money(0), Side.BUY, 0, "")


def test_properties() -> None:
    order = LimitOrder(100, Money(100), Side.BUY, 0, "")

    assert order.size == 100
    assert order.price == Money(100)
    assert order.side == Side.BUY


def test_valid_fills() -> None:
    order = LimitOrder(100, Money(100), Side.BUY, 0, "")

    order.fill(50)
    assert order.size == 50

    order.fill(50)
    assert order.size == 0


def test_invalid_fills() -> None:
    order = LimitOrder(100, Money(100), Side.SELL, 0, "")

    with pytest.raises(ValueError):
        order.fill(-100)

    with pytest.raises(ValueError):
        order.fill(101)
