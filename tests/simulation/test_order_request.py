import pytest

from market_engine.models.money import Money
from simulation.order_request import OrderRequest


# ==============================
# VALID ORDERS
# ==============================
def test_valid_none_orders() -> None:
    """Test that none orders are valid with various attribute combinations."""
    OrderRequest(side="none")
    OrderRequest(intent=None, side="none")
    OrderRequest(side="none", size=None)
    OrderRequest(side="none", price=None)


def test_valid_market_buy_orders() -> None:
    """Test that market buy orders with valid parameters are accepted."""
    OrderRequest(intent="market", side="buy", size=1)
    OrderRequest(intent="market", side="buy", size=1, price=None)


def test_valid_market_sell_orders() -> None:
    """Test that market sell orders with valid parameters are accepted."""
    OrderRequest(intent="market", side="sell", size=1)
    OrderRequest(intent="market", side="sell", size=1, price=None)


def test_valid_limit_buy_orders() -> None:
    """Test that limit buy orders with valid parameters are accepted."""
    OrderRequest(intent="limit", side="buy", size=1, price=Money(1))


def test_valid_limit_sell_orders() -> None:
    """Test that limit sell orders with valid parameters are accepted."""
    OrderRequest(intent="limit", side="sell", size=1, price=Money(1))


# ==============================
# INVALID ORDERS
# ==============================
def test_invalid_side_orders() -> None:
    """Test that orders with invalid side values raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(side="BUY")

    with pytest.raises(ValueError):
        OrderRequest(side="SELL")

    with pytest.raises(ValueError):
        OrderRequest(side="NONE")

    with pytest.raises(ValueError):
        OrderRequest(side="random")

    with pytest.raises(ValueError):
        OrderRequest(side="")


def test_invalid_none_orders() -> None:
    """Test that none orders with intent or size/price parameters raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(intent="market", side="none")

    with pytest.raises(ValueError):
        OrderRequest(side="none", size=10)

    with pytest.raises(ValueError):
        OrderRequest(side="none", price=10)


def test_invalid_intent_orders() -> None:
    """Test that orders with invalid intent values raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(intent="MARKET", side="buy")

    with pytest.raises(ValueError):
        OrderRequest(intent="LIMIT", side="sell")

    with pytest.raises(ValueError):
        OrderRequest(intent="random", side="buy")

    with pytest.raises(ValueError):
        OrderRequest(intent="", side="sell")


@pytest.mark.parametrize("side,intent", [("buy", "market"), ("sell", "limit")])
def test_none_size_orders(side: str, intent: str) -> None:
    """Test that buy/sell orders without a size raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(side=side, intent=intent, size=None)


@pytest.mark.parametrize(
    "side,intent",
    [("buy", "market"), ("sell", "market"), ("buy", "limit"), ("sell", "limit")],
)
def test_non_int_size_orders(side: str, intent: str) -> None:
    """Test that orders with non-integer size values raise TypeError."""
    with pytest.raises(TypeError):
        OrderRequest(side=side, intent=intent, size=1.5)

    with pytest.raises(TypeError):
        OrderRequest(side=side, intent=intent, size="1")

    with pytest.raises(TypeError):
        OrderRequest(side=side, intent=intent, size=[1])


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_none_price_for_limit_orders(side: str) -> None:
    """Test that limit orders without a price raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(intent="limit", side=side, size=1, price=None)


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_non_money_price_orders(side: str) -> None:
    """Test that orders with non-Money price values raise TypeError."""
    with pytest.raises(TypeError):
        OrderRequest(intent="limit", side=side, size=1, price=1)

    with pytest.raises(TypeError):
        OrderRequest(intent="limit", side=side, size=1, price="1.00")

    with pytest.raises(TypeError):
        OrderRequest(intent="limit", side=side, size=1, price=1.5)


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_market_order_with_price(side: str) -> None:
    """Test that market orders with a price set raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(intent="market", side=side, size=1, price=Money(10))


@pytest.mark.parametrize(
    "side,intent",
    [("buy", "market"), ("sell", "market"), ("buy", "limit"), ("sell", "limit")],
)
def test_zero_or_negative_size_orders(side: str, intent: str) -> None:
    """Test that orders with zero or negative size values raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(side=side, intent=intent, size=0)

    with pytest.raises(ValueError):
        OrderRequest(side=side, intent=intent, size=-1)

    with pytest.raises(ValueError):
        OrderRequest(side=side, intent=intent, size=-100)


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_zero_or_negative_price_orders(side: str) -> None:
    """Test that limit orders with zero or negative price values raise ValueError."""
    with pytest.raises(ValueError):
        OrderRequest(intent="limit", side=side, size=1, price=Money(0))

    with pytest.raises(ValueError):
        OrderRequest(intent="limit", side=side, size=1, price=Money(-1))

    with pytest.raises(ValueError):
        OrderRequest(intent="limit", side=side, size=1, price=Money(-100))
