import pytest
from market_engine.events.EventBus import EventBus
from market_engine.api.OrderBook import OrderBook
from market_engine.models.Order import Order
from market_engine.models.Money import Money
from market_engine.models.Side import Side
from market_engine.models.OrderType import OrderType


@pytest.fixture
def market() -> OrderBook:
    """Creates a fresh OrderBook instance for each test (limit orders only)."""
    event_bus = EventBus()
    return OrderBook(event_bus)


@pytest.mark.parametrize(
    "order",
    [
        Order(100, Money(100), Side.BUY, OrderType.LIMIT),
        Order(100, Money(100), Side.SELL, OrderType.LIMIT),
    ],
)
def test_single_limit_order(market: OrderBook, order: Order) -> None:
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
        Order(100, Money(50), first_side, OrderType.LIMIT),
        Order(100, Money(50), second_side, OrderType.LIMIT),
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
        Order(100, Money(50), Side.BUY, OrderType.LIMIT),
        Order(100, Money(55), Side.SELL, OrderType.LIMIT),
    ]
    for order in orders:
        assert market.place_order(order) == []


def test_partial_fill_limit_orders(market: OrderBook) -> None:
    """
    Verify that a larger resting limit order is partially filled when matched against a
    smaller opposing limit order.
    """
    orders = [
        Order(150, Money(50), Side.BUY, OrderType.LIMIT),
        Order(100, Money(50), Side.SELL, OrderType.LIMIT),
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
        Order(100, Money(50), Side.BUY, OrderType.LIMIT),
        Order(100, Money(50), Side.BUY, OrderType.LIMIT),
        Order(150, Money(50), Side.SELL, OrderType.LIMIT),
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
        Order(100, Money(49), Side.BUY, OrderType.LIMIT),
        Order(100, Money(51), Side.BUY, OrderType.LIMIT),
        Order(100, Money(49), Side.SELL, OrderType.LIMIT),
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
        Order(100, Money(50), Side.BUY, OrderType.LIMIT),
        Order(100, Money(49), Side.BUY, OrderType.LIMIT),
        Order(100, Money(48), Side.BUY, OrderType.LIMIT),
        Order(250, Money(48), Side.SELL, OrderType.LIMIT),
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
        Order(100, Money(50), Side.SELL, OrderType.LIMIT),
        Order(100, Money(52), Side.BUY, OrderType.LIMIT),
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
        Order(50, Money(51), Side.SELL, OrderType.LIMIT),
        Order(50, Money(52), Side.SELL, OrderType.LIMIT),
        Order(50, Money(53), Side.SELL, OrderType.LIMIT),
        Order(120, Money(53), Side.BUY, OrderType.LIMIT),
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
