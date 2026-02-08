from decimal import Decimal
from itertools import accumulate

import pytest

from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from market_engine.events.event_bus import EventBus
from market_engine.events.event_types import BBOUpdated, VolumeUpdated
from market_engine.models.money import Money
from market_engine.models.trade import Trade
from market_engine.models.trade_signal import TradeSignal
from utils.order import LimitOrder, MarketOrder
from utils.side import Side

type MarketContext = tuple[OrderBook, MarketData]


# ==============================
# HELPER FUNCTIONS
# ==============================
def build_cum_sums(trades: list[Trade]) -> list[Decimal]:
    values = [trade.price.amount for trade in trades]
    return [*accumulate(values)]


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
    buy_order = LimitOrder(100, Money(50), Side.BUY, 0, 0)
    sell_order = LimitOrder(100, Money(50), Side.SELL, 0, 1)

    market.place_order(buy_order)
    assert market_data.bid_depth[Money(50)].total_volume == 100
    assert market_data.bid_depth[Money(50)].order_count == 1

    market._cancel_order(buy_order.id)
    # Publish events onto EventBus
    market._event_bus.publish(
        BBOUpdated(market._get_best_bid_view(), market._get_best_ask_view())
    )
    market._event_bus.publish(
        VolumeUpdated(market._bid_depth.to_view(), market._ask_depth.to_view())
    )
    assert Money(50) not in market_data.bid_depth

    market.place_order(sell_order)
    assert market_data.ask_depth[Money(50)].total_volume == 100
    assert market_data.ask_depth[Money(50)].order_count == 1

    market._cancel_order(sell_order.id)
    # Publish events onto EventBus
    market._event_bus.publish(
        BBOUpdated(market._get_best_bid_view(), market._get_best_ask_view())
    )
    market._event_bus.publish(
        VolumeUpdated(market._bid_depth.to_view(), market._ask_depth.to_view())
    )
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

    orders = [LimitOrder(100, Money(50), side, 0, i) for i in range(3)]
    for order in orders:
        market.place_order(order)

    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 300
    assert depth[Money(50)].order_count == 3

    market._cancel_order(orders[1].id)
    # Publish events onto EventBus
    market._event_bus.publish(
        BBOUpdated(market._get_best_bid_view(), market._get_best_ask_view())
    )
    market._event_bus.publish(
        VolumeUpdated(market._bid_depth.to_view(), market._ask_depth.to_view())
    )
    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 200
    assert depth[Money(50)].order_count == 2

    market._cancel_order(orders[0].id)
    # Publish events onto EventBus
    market._event_bus.publish(
        BBOUpdated(market._get_best_bid_view(), market._get_best_ask_view())
    )
    market._event_bus.publish(
        VolumeUpdated(market._bid_depth.to_view(), market._ask_depth.to_view())
    )
    depth = getattr(market_data, depth_attr)
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 100
    assert depth[Money(50)].order_count == 1

    market._cancel_order(orders[2].id)
    # Publish events onto EventBus
    market._event_bus.publish(
        BBOUpdated(market._get_best_bid_view(), market._get_best_ask_view())
    )
    market._event_bus.publish(
        VolumeUpdated(market._bid_depth.to_view(), market._ask_depth.to_view())
    )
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

    order = LimitOrder(100, Money(price), side, 0, 0)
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
    assert len(market_data._trades) == 0

    order1 = LimitOrder(100, Money(50), Side.BUY, 0, 0)
    market.place_order(order1)
    assert len(market_data._trades) == 0

    order2 = LimitOrder(100, Money(50), Side.SELL, 0, 1)
    market.place_order(order2)
    assert len(market_data._trades) == 1

    trade = market_data._trades[0]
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

    order1 = LimitOrder(100, Money(50), Side.BUY, 0, 0)
    market.place_order(order1)
    assert market_data.best_bid == order1.to_view()
    assert market_data.best_ask is None

    order2 = LimitOrder(100, Money(51), Side.BUY, 0, 1)
    market.place_order(order2)
    assert market_data.best_bid == order2.to_view()
    assert market_data.best_ask is None

    order3 = LimitOrder(100, Money(49), Side.BUY, 0, 2)
    market.place_order(order3)
    assert market_data.best_bid == order2.to_view()
    assert market_data.best_ask is None


def test_best_asks_limit_orders(market_context: MarketContext) -> None:
    """
    Verify that the best ask is updated when a new sell limit order is placed.
    """
    market, market_data = market_context
    assert market_data.best_bid is None
    assert market_data.best_ask is None

    order1 = LimitOrder(100, Money(50), Side.SELL, 0, 0)
    market.place_order(order1)
    assert market_data.best_ask == order1.to_view()
    assert market_data.best_bid is None

    order2 = LimitOrder(100, Money(49), Side.SELL, 0, 1)
    market.place_order(order2)
    assert market_data.best_ask == order2.to_view()
    assert market_data.best_bid is None

    order3 = LimitOrder(100, Money(51), Side.SELL, 0, 2)
    market.place_order(order3)
    assert market_data.best_ask == order2.to_view()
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
        LimitOrder(50, Money(100), Side.SELL, 0, 0),
        LimitOrder(30, Money(101), Side.SELL, 0, 1),
    ]
    for order in sell_orders:
        market.place_order(order)

    assert len(market_data._trades) == 0
    assert market_data.ask_depth[Money(100)].total_volume == 50
    assert market_data.ask_depth[Money(101)].total_volume == 30

    # Place buy market order that should match against best ask
    market_order = MarketOrder(40, Side.BUY, 0, 2)
    market.place_order(market_order)

    assert len(market_data._trades) == 1
    assert market_data._trades[0].price == Money(100)
    assert market_data._trades[0].volume == 40
    assert market_data.ask_depth[Money(100)].total_volume == 10


def test_market_order_immediate_execution_sell(market_context: MarketContext) -> None:
    """
    Verify that a sell market order executes immediately against existing buy limit orders.
    """
    market, market_data = market_context

    # Place buy limit orders at different prices
    buy_orders = [
        LimitOrder(60, Money(99), Side.BUY, 0, 0),
        LimitOrder(40, Money(98), Side.BUY, 0, 1),
    ]
    for order in buy_orders:
        market.place_order(order)

    assert len(market_data._trades) == 0
    assert market_data.bid_depth[Money(99)].total_volume == 60
    assert market_data.bid_depth[Money(98)].total_volume == 40

    # Place sell market order that should match against best bid
    market_order = MarketOrder(50, Side.SELL, 0, 2)
    market.place_order(market_order)

    assert len(market_data._trades) == 1
    assert market_data._trades[0].price == Money(99)
    assert market_data._trades[0].volume == 50
    assert market_data.bid_depth[Money(99)].total_volume == 10


def test_market_order_multiple_price_levels_buy(market_context: MarketContext) -> None:
    """
    Verify that a buy market order walks through multiple price levels when needed.
    """
    market, market_data = market_context

    # Place sell limit orders at different prices
    sell_orders = [
        LimitOrder(30, Money(100), Side.SELL, 0, 0),
        LimitOrder(40, Money(101), Side.SELL, 0, 1),
        LimitOrder(50, Money(102), Side.SELL, 0, 2),
    ]
    for order in sell_orders:
        market.place_order(order)

    # Place buy market order that consumes multiple levels
    market_order = MarketOrder(80, Side.BUY, 0, 3)
    market.place_order(market_order)

    assert len(market_data._trades) == 3
    assert market_data._trades[0].price == Money(100)
    assert market_data._trades[0].volume == 30
    assert market_data._trades[1].price == Money(101)
    assert market_data._trades[1].volume == 40
    assert market_data._trades[2].price == Money(102)
    assert market_data._trades[2].volume == 10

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
        LimitOrder(25, Money(100), Side.BUY, 0, 0),
        LimitOrder(35, Money(99), Side.BUY, 0, 1),
        LimitOrder(45, Money(98), Side.BUY, 0, 2),
    ]
    for order in buy_orders:
        market.place_order(order)

    # Place sell market order that consumes multiple levels
    market_order = MarketOrder(70, Side.SELL, 0, 3)
    market.place_order(market_order)

    assert len(market_data._trades) == 3
    assert market_data._trades[0].price == Money(100)
    assert market_data._trades[0].volume == 25
    assert market_data._trades[1].price == Money(99)
    assert market_data._trades[1].volume == 35
    assert market_data._trades[2].price == Money(98)
    assert market_data._trades[2].volume == 10

    assert Money(100) not in market_data.bid_depth
    assert Money(99) not in market_data.bid_depth
    assert market_data.bid_depth[Money(98)].total_volume == 35


def test_market_order_partial_fill_at_level(market_context: MarketContext) -> None:
    """
    Verify that a market order can partially fill a limit order at a price level.
    """
    market, market_data = market_context

    market.place_order(LimitOrder(100, Money(50), Side.SELL, 0, 0))
    market.place_order(MarketOrder(60, Side.BUY, 0, 1))

    assert len(market_data._trades) == 1
    assert market_data._trades[0].volume == 60
    assert market_data.ask_depth[Money(50)].total_volume == 40
    assert market_data.ask_depth[Money(50)].order_count == 1


def test_market_order_no_liquidity(market_context: MarketContext) -> None:
    """
    Verify behavior when a market order is placed with no opposing liquidity.
    This test may need adjustment based on your engine's handling of unfilled market orders.
    """
    market, market_data = market_context

    # Place a buy market order with no sell orders in the book
    market_order = MarketOrder(100, Side.BUY, 0, 0)
    market.place_order(market_order)

    # Depending on implementation, this might:
    # - Remain unfilled (volume = 100)
    # - Be rejected/cancelled
    # - Generate an exception
    # Adjust assertions based on your actual behavior
    assert len(market_data._trades) == 0


def test_market_order_exact_match(market_context: MarketContext) -> None:
    """
    Verify that a market order matching exactly one limit order's volume.
    """
    market, market_data = market_context

    sell_order = LimitOrder(75, Money(50), Side.SELL, 0, 0)
    market.place_order(sell_order)

    market_order = MarketOrder(75, Side.BUY, 0, 1)
    market.place_order(market_order)

    assert len(market_data._trades) == 1
    assert market_data._trades[0].volume == 75
    assert Money(50) not in market_data.ask_depth


def test_market_order_against_multiple_orders_same_price(
    market_context: MarketContext,
) -> None:
    """
    Verify that a market order executes against multiple limit orders at the same price level.
    """
    market, market_data = market_context

    # Place multiple sell orders at the same price
    sell_order1 = LimitOrder(30, Money(50), Side.SELL, 0, 0)
    sell_order2 = LimitOrder(40, Money(50), Side.SELL, 0, 1)
    sell_order3 = LimitOrder(50, Money(50), Side.SELL, 0, 2)
    market.place_order(sell_order1)
    market.place_order(sell_order2)
    market.place_order(sell_order3)

    assert market_data.ask_depth[Money(50)].total_volume == 120
    assert market_data.ask_depth[Money(50)].order_count == 3

    market_order = MarketOrder(100, Side.BUY, 0, 3)
    market.place_order(market_order)

    assert len(market_data._trades) == 3
    assert sum(trade.volume for trade in market_data._trades) == 100
    assert market_data.ask_depth[Money(50)].total_volume == 20
    assert market_data.ask_depth[Money(50)].order_count == 1


def test_market_order_updates_best_bid_ask(market_context: MarketContext) -> None:
    """
    Verify that executing a market order updates the best bid/ask appropriately.
    """
    market, market_data = market_context

    sell_order1 = LimitOrder(50, Money(100), Side.SELL, 0, 0)
    sell_order2 = LimitOrder(50, Money(101), Side.SELL, 0, 1)
    market.place_order(sell_order1)
    market.place_order(sell_order2)

    assert market_data.best_ask.price == Money(100)

    # Market order consumes entire first level
    market_order = MarketOrder(50, Side.BUY, 0, 2)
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
        sell_order = LimitOrder(volume, Money(100 + i), Side.SELL, 0, 0)
        market.place_order(sell_order)

    market_order = MarketOrder(market_volume, Side.BUY, 0, 1)
    market.place_order(market_order)

    assert len(market_data._trades) == expected_trades
    assert sum(trade.volume for trade in market_data._trades) <= market_volume


# ==============================
# MOVING AVERAGE OSCILLATORS
# ==============================
def test_mao_invalid_window_lengths(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator raises ValueError for invalid window lengths.
    """
    _, market_data = market_context

    with pytest.raises(ValueError):
        market_data.moving_average_oscillator(short=-10, long=10)

    with pytest.raises(ValueError):
        market_data.moving_average_oscillator(short=0, long=10)

    with pytest.raises(ValueError):
        market_data.moving_average_oscillator(short=10, long=-10)

    with pytest.raises(ValueError):
        market_data.moving_average_oscillator(short=10, long=0)

    with pytest.raises(ValueError):
        market_data.moving_average_oscillator(short=0, long=0)

    with pytest.raises(ValueError):
        market_data.moving_average_oscillator(short=-10, long=-10)


def test_mao_not_enough_historical_prices(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator returns NONE when there is insufficient
    price history to compute either of the averages.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]

    market_data._trades = []
    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE

    # fmt: off
    market_data._trades = [
        Trade(0, Money(100.0), *dummy), Trade(0, Money(101.0), *dummy),
        Trade(0, Money(102.0), *dummy), Trade(0, Money(103.0), *dummy)
    ]
    market_data._cum_sums = [Decimal(0)] + build_cum_sums(market_data._trades)
    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE
    # fmt: on

    # fmt: off
    market_data._trades = [
        (Trade(0, Money(100.0), *dummy)), (Trade(0, Money(101.0), *dummy)),
        (Trade(0, Money(102.0), *dummy)), (Trade(0, Money(103.0), *dummy)),
        (Trade(0, Money(104.0), *dummy)),
    ]
    market_data._cum_sums = [Decimal(0)] + build_cum_sums(market_data._trades)
    # fmt: on

    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE

    # fmt: off
    market_data._trades = [
        (Trade(0, Money(100.0), *dummy)), (Trade(0, Money(101.0), *dummy)),
        (Trade(0, Money(102.0), *dummy)), (Trade(0, Money(103.0), *dummy)),
        (Trade(0, Money(104.0), *dummy)), (Trade(0, Money(105.0), *dummy))
    ]
    market_data._cum_sums = [Decimal(0)] + build_cum_sums(market_data._trades)
    # fmt: on

    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE

    # fmt: off
    market_data._trades = [
        (Trade(0, Money(100.0), *dummy)), (Trade(0, Money(101.0), *dummy)),
        (Trade(0, Money(102.0), *dummy)), (Trade(0, Money(103.0), *dummy)),
        (Trade(0, Money(104.0), *dummy)), (Trade(0, Money(105.0), *dummy)),
        (Trade(0, Money(106.0), *dummy)), (Trade(0, Money(107.0), *dummy)),
        (Trade(0, Money(108.0), *dummy))
    ]
    market_data._cum_sums = [Decimal(0)] + build_cum_sums(market_data._trades)
    # fmt: on

    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE


@pytest.mark.parametrize("fast, slow", [(i, i * 2) for i in range(1, 6)])
def test_mao_uptrend(market_context: MarketContext, fast: int, slow: int) -> None:
    """
    Verify that moving_average_oscillator emits only NONE signals during a
    sustained upward trend, avoiding premature BUY signals.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    upward_trend = [
        (Trade(0, Money(42.15), *dummy)), (Trade(0, Money(42.35), *dummy)), 
        (Trade(0, Money(42.68), *dummy)), (Trade(0, Money(42.93), *dummy)), 
        (Trade(0, Money(43.22), *dummy)), (Trade(0, Money(43.61), *dummy)), 
        (Trade(0, Money(44.02), *dummy)), (Trade(0, Money(44.35), *dummy)), 
        (Trade(0, Money(44.75), *dummy)), (Trade(0, Money(45.22), *dummy))
    ]
    uptrend_cum_sums = build_cum_sums(upward_trend)
    # fmt: on
    trading_signals = []

    for i in range(len(upward_trend)):
        market_data._trades.append(upward_trend[i])
        market_data._cum_sums.append(uptrend_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(fast, slow))

    assert trading_signals == [TradeSignal.NONE for i in range(10)]


@pytest.mark.parametrize("fast, slow", [(i, i * 2) for i in range(1, 6)])
def test_mao_downtrend(market_context: MarketContext, fast: int, slow: int) -> None:
    """
    Verify that moving_average_oscillator emits only NONE signals during a
    sustained downward trend, avoiding premature SELL signals.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    downward_trend = [
        (Trade(0, Money(58.92), *dummy)), (Trade(0, Money(58.65), *dummy)), 
        (Trade(0, Money(58.35), *dummy)), (Trade(0, Money(58.05), *dummy)), 
        (Trade(0, Money(57.75), *dummy)), (Trade(0, Money(57.52), *dummy)),
        (Trade(0, Money(57.28), *dummy)), (Trade(0, Money(56.98), *dummy)), 
        (Trade(0, Money(56.72), *dummy)), (Trade(0, Money(56.48), *dummy))
    ]
    downtrend_cum_sums = build_cum_sums(downward_trend)
    # fmt: on
    trading_signals = []

    for i in range(len(downward_trend)):
        market_data._trades.append(downward_trend[i])
        market_data._cum_sums.append(downtrend_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(fast, slow))

    assert trading_signals == [TradeSignal.NONE for i in range(10)]


def test_mao_bull_trap(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator detects a bull trap by issuing a SELL
    signal after a failed upward breakout.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    bull_trap = [
        (Trade(0, Money(49.20), *dummy)), (Trade(0, Money(49.82), *dummy)), 
        (Trade(0, Money(50.48), *dummy)), (Trade(0, Money(51.22), *dummy)), 
        (Trade(0, Money(52.10), *dummy)), (Trade(0, Money(52.45), *dummy)),
        (Trade(0, Money(51.85), *dummy)), (Trade(0, Money(50.98), *dummy)), 
        (Trade(0, Money(50.15), *dummy)), (Trade(0, Money(49.25), *dummy))
    ]
    bull_trap_cum_sums = build_cum_sums(bull_trap)
    expected_result = [
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, 
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.SELL, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.NONE
    ]
    # fmt: on
    trading_signals = []

    for i in range(len(bull_trap)):
        market_data._trades.append(bull_trap[i])
        market_data._cum_sums.append(bull_trap_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(1, 2))

    assert trading_signals == expected_result


@pytest.mark.parametrize("fast, slow", [(i, i * 2) for i in range(2, 6)])
def test_mao_choppy(market_context: MarketContext, fast: int, slow: int) -> None:
    """
    Verify that moving_average_oscillator suppresses signals in choppy market
    conditions when using longer window lengths.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    choppy = [
        (Trade(0, Money(88.45), *dummy)), (Trade(0, Money(89.50), *dummy)),
        (Trade(0, Money(87.85), *dummy)), (Trade(0, Money(90.15), *dummy)),
        (Trade(0, Money(88.35), *dummy)), (Trade(0, Money(90.45), *dummy)),
        (Trade(0, Money(89.05), *dummy)), (Trade(0, Money(91.25), *dummy)),
        (Trade(0, Money(89.75), *dummy)), (Trade(0, Money(92.05), *dummy))
    ]
    choppy_cum_sums = build_cum_sums(choppy)
    # fmt: on
    trading_signals = []

    for i in range(len(choppy)):
        market_data._trades.append(choppy[i])
        market_data._cum_sums.append(choppy_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(fast, slow))

    assert trading_signals == [TradeSignal.NONE for i in range(10)]


def test_mao_choppy_short_windows(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator produces frequent BUY and SELL signals
    in choppy markets when using very short window lengths.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    choppy = [
        (Trade(0, Money(88.45), *dummy)), (Trade(0, Money(89.50), *dummy)), 
        (Trade(0, Money(87.85), *dummy)), (Trade(0, Money(90.15), *dummy)), 
        (Trade(0, Money(88.35), *dummy)), (Trade(0, Money(90.45), *dummy)),
        (Trade(0, Money(89.05), *dummy)), (Trade(0, Money(91.25), *dummy)), 
        (Trade(0, Money(89.75), *dummy)), (Trade(0, Money(92.05), *dummy))
    ]
    choppy_cum_sums = build_cum_sums(choppy)
    expected_results = [
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.SELL, TradeSignal.BUY, 
        TradeSignal.SELL, TradeSignal.BUY, TradeSignal.SELL, TradeSignal.BUY, 
        TradeSignal.SELL, TradeSignal.BUY 
    ]
    # fmt: on
    trading_signals = []

    for i in range(len(choppy)):
        market_data._trades.append(choppy[i])
        market_data._cum_sums.append(choppy_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(1, 2))

    assert trading_signals == expected_results


def test_mao_v_recovery(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator issues a BUY signal during a sharp
    V-shaped recovery after a sustained decline.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    v_recovery = [
        (Trade(0, Money(55.80), *dummy)), (Trade(0, Money(54.68), *dummy)), 
        (Trade(0, Money(53.42), *dummy)), (Trade(0, Money(52.15), *dummy)), 
        (Trade(0, Money(51.78), *dummy)), (Trade(0, Money(52.88), *dummy)),
        (Trade(0, Money(54.68), *dummy)), (Trade(0, Money(56.78), *dummy)), 
        (Trade(0, Money(59.85), *dummy)), (Trade(0, Money(62.38), *dummy))
    ]
    v_recovery_cum_sums = build_cum_sums(v_recovery)
    expected_result = [
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, 
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.BUY, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.NONE
    ]
    # fmt: on
    trading_signals = []

    for i in range(len(v_recovery)):
        market_data._trades.append(v_recovery[i])
        market_data._cum_sums.append(v_recovery_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(2, 5))

    assert trading_signals == expected_result


def test_mao_sideways(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator produces mostly NONE signals in a
    sideways market, with occasional BUY and SELL signals from minor crossovers.
    """
    _, market_data = market_context
    dummy = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]
    # fmt: off
    sideways = [
        (Trade(0, Money(76.45), *dummy)), (Trade(0, Money(76.52), *dummy)),
        (Trade(0, Money(76.38), *dummy)), (Trade(0, Money(76.48), *dummy)),
        (Trade(0, Money(76.55), *dummy)), (Trade(0, Money(76.42), *dummy)),
        (Trade(0, Money(76.51), *dummy)), (Trade(0, Money(76.48), *dummy)),
        (Trade(0, Money(76.39), *dummy)), (Trade(0, Money(76.46), *dummy)),
        (Trade(0, Money(76.53), *dummy)), (Trade(0, Money(76.41), *dummy)),
        (Trade(0, Money(76.49), *dummy)), (Trade(0, Money(76.52), *dummy)),
        (Trade(0, Money(76.44), *dummy)), (Trade(0, Money(76.50), *dummy)),
        (Trade(0, Money(76.47), *dummy)), (Trade(0, Money(76.43), *dummy)),
        (Trade(0, Money(76.51), *dummy)), (Trade(0, Money(76.48), *dummy)),
        (Trade(0, Money(76.45), *dummy)), (Trade(0, Money(76.52), *dummy)),
        (Trade(0, Money(76.46), *dummy)), (Trade(0, Money(76.49), *dummy)),
        (Trade(0, Money(76.48), *dummy)), (Trade(0, Money(76.44), *dummy)),
        (Trade(0, Money(76.51), *dummy)), (Trade(0, Money(76.47), *dummy)),
        (Trade(0, Money(76.50), *dummy)), (Trade(0, Money(76.46), *dummy))
    ]
    sideways_cum_sums = build_cum_sums(sideways)
    expected_result = [
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.NONE, TradeSignal.BUY, TradeSignal.SELL,
        TradeSignal.BUY, TradeSignal.NONE, TradeSignal.NONE, TradeSignal.NONE,
        TradeSignal.NONE, TradeSignal.SELL, TradeSignal.NONE, TradeSignal.NONE,
        TradeSignal.BUY, TradeSignal.SELL
    ]
    # fmt: on

    trading_signals = []

    for i in range(len(sideways)):
        market_data._trades.append(sideways[i])
        market_data._cum_sums.append(sideways_cum_sums[i])
        market_data._mao_cache.clear()
        trading_signals.append(market_data.moving_average_oscillator(3, 17))

    assert trading_signals == expected_result
