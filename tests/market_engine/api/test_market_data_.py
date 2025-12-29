import pytest
from market_engine.events.EventBus import EventBus
from market_engine.api.OrderBook import OrderBook
from market_engine.api.MarketData import MarketData
from market_engine.models.Order import Order
from market_engine.models.Money import Money
from market_engine.models.Side import Side
from market_engine.models.OrderType import OrderType


type MarketContext = tuple[OrderBook, MarketData]


@pytest.fixture
def market_context() -> MarketContext:
    """Creates a fresh OrderBook and MarketData instance for each test (limit orders only)."""
    event_bus = EventBus()
    market = OrderBook(event_bus)
    market_data = MarketData(event_bus)
    return market, market_data


def test_cancel_single_limit_orders(market_context: MarketContext) -> None:
    """
    Verify that cancelling a single limit order from the order book updates the depth map.
    """
    market, market_data = market_context
    buy_order = Order(100, Money(50), Side.BUY, OrderType.LIMIT)
    sell_order = Order(100, Money(50), Side.SELL, OrderType.LIMIT)

    market.place_order(buy_order)
    assert market_data.bid_depth[Money(50)].total_volume == 100
    assert market_data.bid_depth[Money(50)].order_count == 1

    market.cancel_order(buy_order.id)
    assert Money(50) not in market_data.bid_depth

    market.place_order(sell_order)
    assert market_data.ask_depth[Money(50)].total_volume == 100
    assert market_data.ask_depth[Money(50)].order_count == 1

    market.cancel_order(sell_order.id)
    assert Money(50) not in market_data.ask_depth


@pytest.mark.parametrize(
    "side, depth_attr",
    [
        (Side.BUY, "bid_depth"),
        (Side.SELL, "ask_depth"),
    ],
)
def test_cancel_multiple_limit_orders(
    market_context: MarketContext, side: Side, depth_attr: str
) -> None:
    """
    Verify that cancelling multiple limit orders from the order book updates the depth map.
    """
    market, market_data = market_context
    depth = getattr(market_data, depth_attr)
    assert len(depth) == 0

    orders = [Order(100, Money(50), side, OrderType.LIMIT) for _ in range(3)]
    for order in orders:
        market.place_order(order)

    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 300
    assert depth[Money(50)].order_count == 3

    market.cancel_order(orders[1].id)
    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 200
    assert depth[Money(50)].order_count == 2

    market.cancel_order(orders[0].id)
    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 100
    assert depth[Money(50)].order_count == 1

    market.cancel_order(orders[2].id)
    depth = getattr(market_data, depth_attr)
    assert len(depth) == 0


@pytest.mark.parametrize(
    "side, price, depth_attr",
    [
        (Side.BUY, 48, "bid_depth"),
        (Side.SELL, 53, "ask_depth"),
    ],
)
def test_single_limit_order_depth(
    market_context: MarketContext, side: Side, price: int, depth_attr: str
) -> None:
    """
    Verify that placing a single limit order on the order book updates the depth map.
    """
    market, market_data = market_context

    order = Order(100, Money(price), side, OrderType.LIMIT)
    market.place_order(order)

    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert Money(price) in depth
    assert depth[Money(price)].total_volume == 100
    assert depth[Money(price)].order_count == 1


def test_limit_order_trades_history(market_context: MarketContext) -> None:
    """
    Verify that the trades history is updated when a limit order trade is executed.
    """
    market, market_data = market_context
    assert len(market_data.trades) == 0

    order1 = Order(100, Money(50), Side.BUY, OrderType.LIMIT)
    market.place_order(order1)
    assert len(market_data.trades) == 0

    order2 = Order(100, Money(50), Side.SELL, OrderType.LIMIT)
    market.place_order(order2)
    assert len(market_data.trades) == 1

    trade = market_data.trades[0]
    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == order1.id
    assert trade.taker_order_id == order2.id


def test_best_bids_limit_orders(market_context: MarketContext) -> None:
    """
    Verify that the best bid is updated when a new buy limit order is placed.
    """
    market, market_data = market_context
    assert market_data.best_bid is None
    assert market_data.best_ask is None

    order1 = Order(100, Money(50), Side.BUY, OrderType.LIMIT)
    market.place_order(order1)
    assert market_data.best_bid == order1.snapshot()
    assert market_data.best_ask is None

    order2 = Order(100, Money(51), Side.BUY, OrderType.LIMIT)
    market.place_order(order2)
    assert market_data.best_bid == order2.snapshot()
    assert market_data.best_ask is None

    order3 = Order(100, Money(49), Side.BUY, OrderType.LIMIT)
    market.place_order(order3)
    assert market_data.best_bid == order2.snapshot()
    assert market_data.best_ask is None


def test_best_asks_limit_orders(market_context: MarketContext) -> None:
    """
    Verify that the best ask is updated when a new sell limit order is placed.
    """
    market, market_data = market_context
    assert market_data.best_bid is None
    assert market_data.best_ask is None

    order1 = Order(100, Money(50), Side.SELL, OrderType.LIMIT)
    market.place_order(order1)
    assert market_data.best_ask == order1.snapshot()
    assert market_data.best_bid is None

    order2 = Order(100, Money(49), Side.SELL, OrderType.LIMIT)
    market.place_order(order2)
    assert market_data.best_ask == order2.snapshot()
    assert market_data.best_bid is None

    order3 = Order(100, Money(51), Side.SELL, OrderType.LIMIT)
    market.place_order(order3)
    assert market_data.best_ask == order2.snapshot()
    assert market_data.best_bid is None
