import pytest

from market_engine.api.OrderBook import OrderBook
from market_engine.events.EventBus import EventBus
from market_engine.models.Money import Money
from market_engine.models.Order import LimitOrder, MarketOrder
from market_engine.models.Side import Side


@pytest.fixture
def market() -> OrderBook:
    """Creates a fresh OrderBook instance for each test (limit orders only)."""
    event_bus = EventBus()
    return OrderBook(event_bus)


@pytest.mark.parametrize(
    "order",
    [
        LimitOrder(100, Money(100), Side.BUY),
        LimitOrder(100, Money(100), Side.SELL),
    ],
)
def test_single_limit_order(market: OrderBook, order: LimitOrder) -> None:
    """
    Verify that placing a single limit order with no opposing liquidity produces no trades.
    """
    assert market.place_order(order) == []


@pytest.mark.parametrize(
    "first_side, second_side", [(Side.BUY, Side.SELL), (Side.SELL, Side.BUY)]
)
def test_zero_spread_limit_order_trades(
    market: OrderBook, first_side: Side, second_side: Side
) -> None:
    """
    Ensure that two opposing limit orders at the same price execute immediately at that
    price, regardless of which side arrives first.
    """
    orders = [
        LimitOrder(100, Money(50), first_side),
        LimitOrder(100, Money(50), second_side),
    ]

    trades = []
    for order in orders:
        trades += market.place_order(order)
    trade = trades[0]

    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == orders[0].id
    assert trade.taker_order_id == orders[1].id


def test_uncrossed_spread_limit_orders(market: OrderBook) -> None:
    """Verify that limit orders with a non-crossing spread do not trade."""
    orders = [
        LimitOrder(100, Money(50), Side.BUY),
        LimitOrder(100, Money(55), Side.SELL),
    ]
    for order in orders:
        assert market.place_order(order) == []


def test_partial_fill_limit_orders(market: OrderBook) -> None:
    """
    Verify that a larger resting limit order is partially filled when matched against a
    smaller opposing limit order.
    """
    orders = [
        LimitOrder(150, Money(50), Side.BUY),
        LimitOrder(100, Money(50), Side.SELL),
    ]

    trades = []
    for order in orders:
        trades += market.place_order(order)
    trade = trades[0]

    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == orders[0].id
    assert trade.taker_order_id == orders[1].id


def test_time_priority_limit_orders(market: OrderBook) -> None:
    """
    Ensure FIFO time priority among limit orders at the same price level. Earlier orders
    should be matched before later ones when prices are equal.
    """
    orders = [
        LimitOrder(100, Money(50), Side.BUY),
        LimitOrder(100, Money(50), Side.BUY),
        LimitOrder(150, Money(50), Side.SELL),
    ]

    trades = []
    for order in orders:
        trades += market.place_order(order)
    first_trade, second_trade = trades

    assert first_trade.price == Money(50)
    assert first_trade.volume == 100
    assert first_trade.maker_order_id == orders[0].id
    assert first_trade.taker_order_id == orders[2].id

    assert second_trade.price == Money(50)
    assert second_trade.volume == 50
    assert second_trade.maker_order_id == orders[1].id
    assert second_trade.taker_order_id == orders[2].id


def test_price_priority_limit_orders(market: OrderBook) -> None:
    """Ensure that higher-priced buy limit orders have priority over lower-priced ones."""
    orders = [
        LimitOrder(100, Money(49), Side.BUY),
        LimitOrder(100, Money(51), Side.BUY),
        LimitOrder(100, Money(49), Side.SELL),
    ]

    trades = []
    for order in orders:
        trades += market.place_order(order)
    trade = trades[0]

    assert trade.price == Money(51)
    assert trade.volume == 100
    assert trade.maker_order_id == orders[1].id
    assert trade.taker_order_id == orders[2].id


def test_walking_the_book_limit_orders(market: OrderBook) -> None:
    """
    Verify that a large aggressive limit order walks the book, matching across multiple
    price levels in order of priority.
    """
    orders = [
        LimitOrder(100, Money(50), Side.BUY),
        LimitOrder(100, Money(49), Side.BUY),
        LimitOrder(100, Money(48), Side.BUY),
        LimitOrder(250, Money(48), Side.SELL),
    ]

    assert market.place_order(orders[0]) == []
    assert market.place_order(orders[1]) == []
    assert market.place_order(orders[2]) == []

    trades = market.place_order(orders[3])
    assert len(trades) == 3

    assert trades[0].price == Money(50)
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == orders[0].id
    assert trades[0].taker_order_id == orders[3].id

    assert trades[1].price == Money(49)
    assert trades[1].volume == 100
    assert trades[1].maker_order_id == orders[1].id
    assert trades[1].taker_order_id == orders[3].id

    assert trades[2].price == Money(48)
    assert trades[2].volume == 50
    assert trades[2].maker_order_id == orders[2].id
    assert trades[2].taker_order_id == orders[3].id


def test_aggressive_buy_limit_order_crosses_spread(market: OrderBook) -> None:
    """
    Verify that an aggressive buy limit order crossing the spread executes at the resting
    sell limit order price.
    """
    orders = [
        LimitOrder(100, Money(50), Side.SELL),
        LimitOrder(100, Money(52), Side.BUY),
    ]

    market.place_order(orders[0])
    trade = market.place_order(orders[1])[0]

    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == orders[0].id
    assert trade.taker_order_id == orders[1].id


def test_multiple_price_levels_limit_orders(market: OrderBook) -> None:
    """
    Verify that a single limit order can match against multiple price levels until its
    volume is exhausted.
    """
    orders = [
        LimitOrder(50, Money(51), Side.SELL),
        LimitOrder(50, Money(52), Side.SELL),
        LimitOrder(50, Money(53), Side.SELL),
        LimitOrder(120, Money(53), Side.BUY),
    ]

    for order in orders[:3]:
        assert market.place_order(order) == []

    trades = market.place_order(orders[3])
    assert len(trades) == 3

    assert trades[0].price == Money(51)
    assert trades[0].volume == 50
    assert trades[0].maker_order_id == orders[0].id
    assert trades[0].taker_order_id == orders[3].id

    assert trades[1].price == Money(52)
    assert trades[1].volume == 50
    assert trades[1].maker_order_id == orders[1].id
    assert trades[1].taker_order_id == orders[3].id

    assert trades[2].price == Money(53)
    assert trades[2].volume == 20
    assert trades[2].maker_order_id == orders[2].id
    assert trades[2].taker_order_id == orders[3].id
