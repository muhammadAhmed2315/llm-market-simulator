import pytest

from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from market_engine.events.event_bus import EventBus
from market_engine.models.money import Money
from market_engine.models.order import LimitOrder, MarketOrder
from market_engine.models.side import Side

type MarketContext = tuple[OrderBook, MarketData]


# ==============================
# FIXTURES
# ==============================
@pytest.fixture
def market_context() -> MarketContext:
    """Creates a fresh OrderBook and MarketData instance for each test (limit orders only)."""
    event_bus = EventBus()
    market = OrderBook(event_bus)
    market_data = MarketData(event_bus)
    return market, market_data


# ==============================
# LIMIT ORDERS
# ==============================
def test_cancel_single_limit_orders(market_context: MarketContext) -> None:
    """
    Verify that cancelling a single limit order from the order book updates the depth map.
    """
    market, market_data = market_context
    buy_order = LimitOrder(100, Money(50), Side.BUY)
    sell_order = LimitOrder(100, Money(50), Side.SELL)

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

    orders = [LimitOrder(100, Money(50), side) for _ in range(3)]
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

    order = LimitOrder(100, Money(price), side)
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

    order1 = LimitOrder(100, Money(50), Side.BUY)
    market.place_order(order1)
    assert len(market_data.trades) == 0

    order2 = LimitOrder(100, Money(50), Side.SELL)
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

    order1 = LimitOrder(100, Money(50), Side.BUY)
    market.place_order(order1)
    assert market_data.best_bid == order1.snapshot()
    assert market_data.best_ask is None

    order2 = LimitOrder(100, Money(51), Side.BUY)
    market.place_order(order2)
    assert market_data.best_bid == order2.snapshot()
    assert market_data.best_ask is None

    order3 = LimitOrder(100, Money(49), Side.BUY)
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

    order1 = LimitOrder(100, Money(50), Side.SELL)
    market.place_order(order1)
    assert market_data.best_ask == order1.snapshot()
    assert market_data.best_bid is None

    order2 = LimitOrder(100, Money(49), Side.SELL)
    market.place_order(order2)
    assert market_data.best_ask == order2.snapshot()
    assert market_data.best_bid is None

    order3 = LimitOrder(100, Money(51), Side.SELL)
    market.place_order(order3)
    assert market_data.best_ask == order2.snapshot()
    assert market_data.best_bid is None


# ==============================
# MARKET ORDERS
# ==============================
def test_market_order_immediate_execution_buy(market_context: MarketContext) -> None:
    """
    Verify that a buy market order executes immediately against existing sell limit orders.
    """
    market, market_data = market_context

    # Place sell limit orders at different prices
    sell_orders = [
        LimitOrder(50, Money(100), Side.SELL),
        LimitOrder(30, Money(101), Side.SELL),
    ]
    for order in sell_orders:
        market.place_order(order)

    assert len(market_data.trades) == 0
    assert market_data.ask_depth[Money(100)].total_volume == 50
    assert market_data.ask_depth[Money(101)].total_volume == 30

    # Place buy market order that should match against best ask
    market_order = MarketOrder(40, Side.BUY)
    market.place_order(market_order)

    assert len(market_data.trades) == 1
    assert market_data.trades[0].price == Money(100)
    assert market_data.trades[0].volume == 40
    assert market_data.ask_depth[Money(100)].total_volume == 10


def test_market_order_immediate_execution_sell(market_context: MarketContext) -> None:
    """
    Verify that a sell market order executes immediately against existing buy limit orders.
    """
    market, market_data = market_context

    # Place buy limit orders at different prices
    buy_orders = [
        LimitOrder(60, Money(99), Side.BUY),
        LimitOrder(40, Money(98), Side.BUY),
    ]
    for order in buy_orders:
        market.place_order(order)

    assert len(market_data.trades) == 0
    assert market_data.bid_depth[Money(99)].total_volume == 60
    assert market_data.bid_depth[Money(98)].total_volume == 40

    # Place sell market order that should match against best bid
    market_order = MarketOrder(50, Side.SELL)
    market.place_order(market_order)

    assert len(market_data.trades) == 1
    assert market_data.trades[0].price == Money(99)
    assert market_data.trades[0].volume == 50
    assert market_data.bid_depth[Money(99)].total_volume == 10


def test_market_order_multiple_price_levels_buy(market_context: MarketContext) -> None:
    """
    Verify that a buy market order walks through multiple price levels when needed.
    """
    market, market_data = market_context

    # Place sell limit orders at different prices
    sell_orders = [
        LimitOrder(30, Money(100), Side.SELL),
        LimitOrder(40, Money(101), Side.SELL),
        LimitOrder(50, Money(102), Side.SELL),
    ]
    for order in sell_orders:
        market.place_order(order)

    # Place buy market order that consumes multiple levels
    market_order = MarketOrder(80, Side.BUY)
    market.place_order(market_order)

    assert len(market_data.trades) == 3
    assert market_data.trades[0].price == Money(100)
    assert market_data.trades[0].volume == 30
    assert market_data.trades[1].price == Money(101)
    assert market_data.trades[1].volume == 40
    assert market_data.trades[2].price == Money(102)
    assert market_data.trades[2].volume == 10

    assert Money(100) not in market_data.ask_depth
    assert Money(101) not in market_data.ask_depth
    assert market_data.ask_depth[Money(102)].total_volume == 40


def test_market_order_multiple_price_levels_sell(market_context: MarketContext) -> None:
    """
    Verify that a sell market order walks through multiple price levels when needed.
    """
    market, market_data = market_context

    # Place buy limit orders at different prices
    buy_orders = [
        LimitOrder(25, Money(100), Side.BUY),
        LimitOrder(35, Money(99), Side.BUY),
        LimitOrder(45, Money(98), Side.BUY),
    ]
    for order in buy_orders:
        market.place_order(order)

    # Place sell market order that consumes multiple levels
    market_order = MarketOrder(70, Side.SELL)
    market.place_order(market_order)

    assert len(market_data.trades) == 3
    assert market_data.trades[0].price == Money(100)
    assert market_data.trades[0].volume == 25
    assert market_data.trades[1].price == Money(99)
    assert market_data.trades[1].volume == 35
    assert market_data.trades[2].price == Money(98)
    assert market_data.trades[2].volume == 10

    assert Money(100) not in market_data.bid_depth
    assert Money(99) not in market_data.bid_depth
    assert market_data.bid_depth[Money(98)].total_volume == 35


def test_market_order_partial_fill_at_level(market_context: MarketContext) -> None:
    """
    Verify that a market order can partially fill a limit order at a price level.
    """
    market, market_data = market_context

    market.place_order(LimitOrder(100, Money(50), Side.SELL))
    market.place_order(MarketOrder(60, Side.BUY))

    assert len(market_data.trades) == 1
    assert market_data.trades[0].volume == 60
    assert market_data.ask_depth[Money(50)].total_volume == 40
    assert market_data.ask_depth[Money(50)].order_count == 1


def test_market_order_no_liquidity(market_context: MarketContext) -> None:
    """
    Verify behavior when a market order is placed with no opposing liquidity.
    This test may need adjustment based on your engine's handling of unfilled market orders.
    """
    market, market_data = market_context

    # Place a buy market order with no sell orders in the book
    market_order = MarketOrder(100, Side.BUY)
    market.place_order(market_order)

    # Depending on implementation, this might:
    # - Remain unfilled (volume = 100)
    # - Be rejected/cancelled
    # - Generate an exception
    # Adjust assertions based on your actual behavior
    assert len(market_data.trades) == 0


def test_market_order_exact_match(market_context: MarketContext) -> None:
    """
    Verify that a market order matching exactly one limit order's volume.
    """
    market, market_data = market_context

    sell_order = LimitOrder(75, Money(50), Side.SELL)
    market.place_order(sell_order)

    market_order = MarketOrder(75, Side.BUY)
    market.place_order(market_order)

    assert len(market_data.trades) == 1
    assert market_data.trades[0].volume == 75
    assert Money(50) not in market_data.ask_depth


def test_market_order_against_multiple_orders_same_price(
    market_context: MarketContext,
) -> None:
    """
    Verify that a market order executes against multiple limit orders at the same price level.
    """
    market, market_data = market_context

    # Place multiple sell orders at the same price
    sell_order1 = LimitOrder(30, Money(50), Side.SELL)
    sell_order2 = LimitOrder(40, Money(50), Side.SELL)
    sell_order3 = LimitOrder(50, Money(50), Side.SELL)
    market.place_order(sell_order1)
    market.place_order(sell_order2)
    market.place_order(sell_order3)

    assert market_data.ask_depth[Money(50)].total_volume == 120
    assert market_data.ask_depth[Money(50)].order_count == 3

    market_order = MarketOrder(100, Side.BUY)
    market.place_order(market_order)

    assert len(market_data.trades) == 3
    assert sum(trade.volume for trade in market_data.trades) == 100
    assert market_data.ask_depth[Money(50)].total_volume == 20
    assert market_data.ask_depth[Money(50)].order_count == 1


def test_market_order_updates_best_bid_ask(market_context: MarketContext) -> None:
    """
    Verify that executing a market order updates the best bid/ask appropriately.
    """
    market, market_data = market_context

    sell_order1 = LimitOrder(50, Money(100), Side.SELL)
    sell_order2 = LimitOrder(50, Money(101), Side.SELL)
    market.place_order(sell_order1)
    market.place_order(sell_order2)

    assert market_data.best_ask.price == Money(100)

    # Market order consumes entire first level
    market_order = MarketOrder(50, Side.BUY)
    market.place_order(market_order)

    # Best ask should now be the next level
    assert market_data.best_ask.price == Money(101)


@pytest.mark.parametrize(
    "market_volume, limit_volumes, expected_trades",
    [
        (100, [100], 1),  # Exact match
        (150, [100, 60], 2),  # Two levels, partial second
        (200, [80, 80, 80], 3),  # Three levels, partial third
        (50, [100], 1),  # Partial fill of one order
    ],
)
def test_market_order_parametrized(
    market_context: MarketContext,
    market_volume: int,
    limit_volumes: list[int],
    expected_trades: int,
) -> None:
    """
    Parametrized test for various market order execution scenarios.
    """
    market, market_data = market_context

    # Place sell limit orders
    for i, volume in enumerate(limit_volumes):
        sell_order = LimitOrder(volume, Money(100 + i), Side.SELL)
        market.place_order(sell_order)

    market_order = MarketOrder(market_volume, Side.BUY)
    market.place_order(market_order)

    assert len(market_data.trades) == expected_trades
    assert sum(trade.volume for trade in market_data.trades) <= market_volume
