from decimal import Decimal

import pytest

from utils.models.money import Money


def test_money_constructor_invalid() -> None:
    """Money rejects invalid constructor inputs and non-finite numbers."""
    with pytest.raises(TypeError):
        Money(True)
    with pytest.raises(TypeError):
        Money(False)
    with pytest.raises(ValueError):
        Money(float("inf"))
    with pytest.raises(ValueError):
        Money(float("-inf"))
    with pytest.raises(ValueError):
        Money(float("nan"))


def test_money_equality() -> None:
    """Money instances compare equal only when values are equivalent."""
    assert Money(10) == Money(10)
    assert Money(10.05) == Money(Decimal("10.05"))


def test_money_inequality() -> None:
    """Money is not equal to non-Money types or mismatched numeric values."""
    assert Money(10) != 10
    assert Money(10) != "string"
    assert Money(10.05) != 10.05
    assert Money(10.05) != Decimal(10.05)
    assert Money(10.05) != Decimal("10.05")


def test_money_and_money_comparison() -> None:
    """Money supports rich comparisons with other Money instances."""
    assert Money(10) < Money(20)
    assert Money(-20) < Money(-10)
    assert Money(10) <= Money(20)
    assert Money(-20) <= Money(-10)
    assert Money(-10) <= Money(-10)

    assert Money(20) > Money(10)
    assert Money(-10) > Money(-20)
    assert Money(20) >= Money(10)
    assert Money(-10) >= Money(-20)
    assert Money(-10) >= Money(-10)


def test_money_and_other_comparison() -> None:
    """Comparisons between Money and non-Money types raise TypeError."""
    with pytest.raises(TypeError):
        Money(10) < 10.05
    with pytest.raises(TypeError):
        Decimal(10) < Money(10.05)
    with pytest.raises(TypeError):
        Money(20) <= 25
    with pytest.raises(TypeError):
        Money(10) <= 10

    with pytest.raises(TypeError):
        Money(15) > 10.05
    with pytest.raises(TypeError):
        Decimal(15) > Money(10.05)
    with pytest.raises(TypeError):
        Money(15) >= 5
    with pytest.raises(TypeError):
        Money(15) >= 15


def test_add_money_and_money() -> None:
    """Addition is supported only between Money instances."""
    assert Money(10) + Money(10) == Money(20)
    assert Money(-20) + Money(-10) == Money(-30)


def test_add_money_and_other() -> None:
    """Addition between Money and non-Money types raises TypeError."""
    with pytest.raises(TypeError):
        10 + Money(10)
    with pytest.raises(TypeError):
        Money(10) + 10.05
    with pytest.raises(TypeError):
        Decimal(10) + Money(10)
    with pytest.raises(TypeError):
        Money(10) + Decimal("10")


def test_sub_money_and_money() -> None:
    """Subtraction is supported only between Money instances."""
    assert Money(20) - Money(10) == Money(10)
    assert Money(-20) - Money(-20) == Money(0)


def test_sub_money_and_other() -> None:
    """Subtraction involving non-Money types raises TypeError."""
    with pytest.raises(TypeError):
        Money(10) - 5
    with pytest.raises(TypeError):
        5 - Money(10)
    with pytest.raises(TypeError):
        Money(20) - 10.05
    with pytest.raises(TypeError):
        10.05 - Money(20)
    with pytest.raises(TypeError):
        Decimal(10) - Money(20)
    with pytest.raises(TypeError):
        Money(20) - Decimal("10.05")


def test_mul_money_and_int() -> None:
    """Money can be multiplied by integers from either side."""
    assert Money(20) * 10 == Money(200)
    assert 10 * Money(20) == Money(200)


def test_mul_money_and_decimal() -> None:
    """Money can be multiplied by Decimals from either side."""
    assert Money(20) * Decimal("10") == Money(200)
    assert Decimal("10") * Money(20) == Money(200)


def test_mul_money_and_float() -> None:
    """Money can be multiplied by floats from either side."""
    assert Money(20) * float(10.05) == Money(201)
    assert float(10.05) * Money(20) == Money(201)


def test_float_constructor_matches_float_multiplication() -> None:
    """
    A float is converted the same way whether it is passed to the constructor or used
    as a multiplier: via its decimal repr, so 2.675 rounds half-even to $2.68 (its
    exact binary value, 2.67499999..., would round down to $2.67).
    """
    assert Money(2.675) == Money(1) * 2.675 == Money("2.68")


def test_mul_money_and_others() -> None:
    """Multiplication with non-integer or Money operands raises TypeError."""
    with pytest.raises(TypeError):
        Money(10) * Money(10)
    with pytest.raises(TypeError):
        Money(20) * True
    with pytest.raises(TypeError):
        True * Money(20)
