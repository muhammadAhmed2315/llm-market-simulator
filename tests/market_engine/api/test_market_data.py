from dataclasses import replace
from decimal import Decimal
from itertools import accumulate

import pytest

from config import settings as _settings
from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from utils.events.event_bus import EventBus
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder
from utils.models.side import Side
from utils.models.trade import Trade
from utils.models.trade_signal import TradeSignal

type MarketContext = tuple[OrderBook, MarketData]


# ==============================
# HELPER FUNCTIONS
# ==============================
def build_cum_sums(trades: list[Trade]) -> list[Decimal]:
    values = [trade.price.amount for trade in trades]
    return [*accumulate(values)]


def start_new_tick(market_data: MarketData) -> None:
    """
    Clear MarketData's per-tick MAO caches, as MarketData._on_tick does at the start
    of every simulation tick. Without this, the first signal computed in a test is
    cached and returned for every later call, so the crossover logic never runs.
    """
    market_data._mao_window_cache.clear()
    market_data._mao_signal_cache.clear()


def mao_signals(
    market_data: MarketData, trades: list[Trade], short: int, long: int
) -> list[TradeSignal]:
    """Feed `trades` into MarketData one per tick and return the MAO signal after each."""
    signals = []
    for trade, cum_sum in zip(trades, build_cum_sums(trades)):
        market_data._trades.append(trade)
        market_data._cum_sums.append(cum_sum)
        start_new_tick(market_data)
        signals.append(market_data.moving_average_oscillator(short, long))
    return signals


# ==============================
# FIXTURES
# ==============================
@pytest.fixture
def market_context(monkeypatch: pytest.MonkeyPatch) -> MarketContext:
    """Creates a fresh OrderBook and MarketData instance for each test (limit orders only)."""
    # Depth publication is gated off by default for performance; enable it so
    # MarketData receives VolumeUpdated events on place_order, not just cancel_order.
    monkeypatch.setattr(
        "market_engine.api.order_book.settings",
        replace(_settings, PUBLISH_ORDER_BOOK_DEPTH=True),
    )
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
    bid_depth = dict(market_data.bid_depth)
    assert bid_depth[Money(50)].total_volume == 100
    assert bid_depth[Money(50)].order_count == 1

    market.cancel_order(buy_order.id)
    assert Money(50) not in dict(market_data.bid_depth)

    market.place_order(sell_order)
    ask_depth = dict(market_data.ask_depth)
    assert ask_depth[Money(50)].total_volume == 100
    assert ask_depth[Money(50)].order_count == 1

    market.cancel_order(sell_order.id)
    assert Money(50) not in dict(market_data.ask_depth)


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
    depth = dict(getattr(market_data, depth_attr))
    assert len(depth) == 0

    orders = [LimitOrder(100, Money(50), side, 0, i) for i in range(3)]
    for order in orders:
        market.place_order(order)

    depth = dict(getattr(market_data, depth_attr))
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 300
    assert depth[Money(50)].order_count == 3

    market.cancel_order(orders[1].id)
    depth = dict(getattr(market_data, depth_attr))
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 200
    assert depth[Money(50)].order_count == 2

    market.cancel_order(orders[0].id)
    depth = dict(getattr(market_data, depth_attr))
    assert len(depth) == 1
    assert depth[Money(50)].total_volume == 100
    assert depth[Money(50)].order_count == 1

    market.cancel_order(orders[2].id)
    depth = dict(getattr(market_data, depth_attr))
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

    depth = dict(getattr(market_data, depth_attr))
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
    ask_depth = dict(market_data.ask_depth)
    assert ask_depth[Money(100)].total_volume == 50
    assert ask_depth[Money(101)].total_volume == 30

    # Place buy market order that should match against best ask
    market_order = MarketOrder(40, Side.BUY, 0, 2)
    market.place_order(market_order)

    assert len(market_data._trades) == 1
    assert market_data._trades[0].price == Money(100)
    assert market_data._trades[0].volume == 40
    assert dict(market_data.ask_depth)[Money(100)].total_volume == 10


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
    bid_depth = dict(market_data.bid_depth)
    assert bid_depth[Money(99)].total_volume == 60
    assert bid_depth[Money(98)].total_volume == 40

    # Place sell market order that should match against best bid
    market_order = MarketOrder(50, Side.SELL, 0, 2)
    market.place_order(market_order)

    assert len(market_data._trades) == 1
    assert market_data._trades[0].price == Money(99)
    assert market_data._trades[0].volume == 50
    assert dict(market_data.bid_depth)[Money(99)].total_volume == 10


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

    ask_depth = dict(market_data.ask_depth)
    assert Money(100) not in ask_depth
    assert Money(101) not in ask_depth
    assert ask_depth[Money(102)].total_volume == 40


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

    bid_depth = dict(market_data.bid_depth)
    assert Money(100) not in bid_depth
    assert Money(99) not in bid_depth
    assert bid_depth[Money(98)].total_volume == 35


def test_market_order_partial_fill_at_level(market_context: MarketContext) -> None:
    """
    Verify that a market order can partially fill a limit order at a price level.
    """
    market, market_data = market_context

    market.place_order(LimitOrder(100, Money(50), Side.SELL, 0, 0))
    market.place_order(MarketOrder(60, Side.BUY, 0, 1))

    assert len(market_data._trades) == 1
    assert market_data._trades[0].volume == 60
    ask_depth = dict(market_data.ask_depth)
    assert ask_depth[Money(50)].total_volume == 40
    assert ask_depth[Money(50)].order_count == 1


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
    assert Money(50) not in dict(market_data.ask_depth)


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

    ask_depth = dict(market_data.ask_depth)
    assert ask_depth[Money(50)].total_volume == 120
    assert ask_depth[Money(50)].order_count == 3

    market_order = MarketOrder(100, Side.BUY, 0, 3)
    market.place_order(market_order)

    assert len(market_data._trades) == 3
    assert sum(trade.volume for trade in market_data._trades) == 100
    ask_depth = dict(market_data.ask_depth)
    assert ask_depth[Money(50)].total_volume == 20
    assert ask_depth[Money(50)].order_count == 1


@pytest.mark.parametrize(
    "resting_side, depth_name", [(Side.SELL, "ask_depth"), (Side.BUY, "bid_depth")]
)
def test_limit_order_taker_updates_depth(
    market_context: MarketContext, resting_side: Side, depth_name: str
) -> None:
    """
    Verify that a crossing limit order leaves the correct volume and order count at
    the level it trades against, when it fills one resting order completely and the
    next one partially.
    """
    market, market_data = market_context
    taker_side = Side.BUY if resting_side == Side.SELL else Side.SELL
    market.place_order(LimitOrder(5, Money(50), resting_side, 0, 0))
    market.place_order(LimitOrder(4, Money(50), resting_side, 0, 1))

    market.place_order(LimitOrder(7, Money(50), taker_side, 0, 2))

    depth = dict(getattr(market_data, depth_name))
    assert depth[Money(50)].total_volume == 2
    assert depth[Money(50)].order_count == 1


@pytest.mark.parametrize(
    "resting_side, depth_name", [(Side.SELL, "ask_depth"), (Side.BUY, "bid_depth")]
)
def test_limit_order_takers_clear_level_from_depth(
    market_context: MarketContext, resting_side: Side, depth_name: str
) -> None:
    """
    Verify that when crossing limit orders fill every resting order at a price, the
    level is removed from the depth map rather than left behind with zero volume.
    """
    market, market_data = market_context
    taker_side = Side.BUY if resting_side == Side.SELL else Side.SELL
    market.place_order(LimitOrder(1, Money(50), resting_side, 0, 0))
    market.place_order(LimitOrder(1, Money(50), resting_side, 0, 1))

    market.place_order(LimitOrder(1, Money(50), taker_side, 0, 2))
    market.place_order(LimitOrder(1, Money(50), taker_side, 0, 3))

    assert Money(50) not in dict(getattr(market_data, depth_name))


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
    start_new_tick(market_data)
    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE
    # fmt: on

    # fmt: off
    market_data._trades = [
        (Trade(0, Money(100.0), *dummy)), (Trade(0, Money(101.0), *dummy)),
        (Trade(0, Money(102.0), *dummy)), (Trade(0, Money(103.0), *dummy)),
        (Trade(0, Money(104.0), *dummy)),
    ]
    market_data._cum_sums = [Decimal(0)] + build_cum_sums(market_data._trades)
    start_new_tick(market_data)
    # fmt: on

    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE

    # fmt: off
    market_data._trades = [
        (Trade(0, Money(100.0), *dummy)), (Trade(0, Money(101.0), *dummy)),
        (Trade(0, Money(102.0), *dummy)), (Trade(0, Money(103.0), *dummy)),
        (Trade(0, Money(104.0), *dummy)), (Trade(0, Money(105.0), *dummy))
    ]
    market_data._cum_sums = [Decimal(0)] + build_cum_sums(market_data._trades)
    start_new_tick(market_data)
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
    start_new_tick(market_data)
    # fmt: on

    assert market_data.moving_average_oscillator(short=5, long=10) == TradeSignal.NONE


# The oscillator compares a short and a long moving average. Until the long window
# has filled, MarketData computes it from all the prices seen so far (see
# moving_average_oscillator), so crossovers can fire during this warm-up. Expected
# signals below include those warm-up crossovers.

DUMMY = [0, 0, 0, 0, 0, 0, Side.BUY, Side.SELL]


def trades_at(*prices: float) -> list[Trade]:
    return [Trade(0, Money(price), *DUMMY) for price in prices]


NONE, BUY, SELL = TradeSignal.NONE, TradeSignal.BUY, TradeSignal.SELL

UPTREND = trades_at(
    42.15, 42.35, 42.68, 42.93, 43.22, 43.61, 44.02, 44.35, 44.75, 45.22
)
DOWNTREND = trades_at(
    58.92, 58.65, 58.35, 58.05, 57.75, 57.52, 57.28, 56.98, 56.72, 56.48
)
CHOPPY = trades_at(
    88.45, 89.50, 87.85, 90.15, 88.35, 90.45, 89.05, 91.25, 89.75, 92.05
)


@pytest.mark.parametrize("fast, slow", [(i, i * 2) for i in range(1, 6)])
def test_mao_uptrend(market_context: MarketContext, fast: int, slow: int) -> None:
    """
    Verify that moving_average_oscillator emits only NONE signals during a
    sustained upward trend, as the short average stays above the long one.
    """
    _, market_data = market_context

    assert mao_signals(market_data, UPTREND, fast, slow) == [NONE] * 10


@pytest.mark.parametrize("fast, slow", [(i, i * 2) for i in range(1, 6)])
def test_mao_downtrend(market_context: MarketContext, fast: int, slow: int) -> None:
    """
    Verify that moving_average_oscillator emits only NONE signals during a
    sustained downward trend, avoiding premature SELL signals.
    """
    _, market_data = market_context

    assert mao_signals(market_data, DOWNTREND, fast, slow) == [NONE] * 10


def test_mao_bull_trap(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator detects a bull trap by issuing a SELL
    signal after a failed upward breakout.
    """
    _, market_data = market_context
    bull_trap = trades_at(
        49.20, 49.82, 50.48, 51.22, 52.10, 52.45, 51.85, 50.98, 50.15, 49.25
    )

    expected = [NONE, NONE, NONE, NONE, NONE, NONE, SELL, NONE, NONE, NONE]
    assert mao_signals(market_data, bull_trap, 1, 2) == expected


@pytest.mark.parametrize(
    "fast, slow, expected",
    [
        (2, 4, [NONE] * 10),
        # Warm-up: with only 5 prices the long window holds all of them, and the
        # short (3) and long (5) averages cross twice before the long window fills.
        (3, 6, [NONE, NONE, NONE, NONE, SELL, BUY, NONE, NONE, NONE, NONE]),
        (4, 8, [NONE] * 10),
        (5, 10, [NONE] * 10),
    ],
)
def test_mao_choppy(
    market_context: MarketContext, fast: int, slow: int, expected: list[TradeSignal]
) -> None:
    """
    Verify that moving_average_oscillator suppresses signals in choppy market
    conditions when using longer window lengths, apart from warm-up crossovers.
    """
    _, market_data = market_context

    assert mao_signals(market_data, CHOPPY, fast, slow) == expected


def test_mao_choppy_short_windows(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator produces frequent BUY and SELL signals
    in choppy markets when using very short window lengths.
    """
    _, market_data = market_context

    expected = [NONE, NONE, SELL, BUY, SELL, BUY, SELL, BUY, SELL, BUY]
    assert mao_signals(market_data, CHOPPY, 1, 2) == expected


def test_mao_v_recovery(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator issues a BUY signal during a sharp
    V-shaped recovery after a sustained decline.
    """
    _, market_data = market_context
    v_recovery = trades_at(
        55.80, 54.68, 53.42, 52.15, 51.78, 52.88, 54.68, 56.78, 59.85, 62.38
    )

    expected = [NONE, NONE, NONE, NONE, NONE, NONE, BUY, NONE, NONE, NONE]
    assert mao_signals(market_data, v_recovery, 2, 5) == expected


def test_mao_sideways(market_context: MarketContext) -> None:
    """
    Verify that moving_average_oscillator produces mostly NONE signals in a
    sideways market, with occasional BUY and SELL signals from minor crossovers.
    """
    _, market_data = market_context
    # fmt: off
    sideways = trades_at(
        76.45, 76.52, 76.38, 76.48, 76.55, 76.42, 76.51, 76.48, 76.39, 76.46,
        76.53, 76.41, 76.49, 76.52, 76.44, 76.50, 76.47, 76.43, 76.51, 76.48,
        76.45, 76.52, 76.46, 76.49, 76.48, 76.44, 76.51, 76.47, 76.50, 76.46,
    )
    expected = [
        # Ticks 0-16: warm-up (the 17-tick long window is not yet full)
        NONE, NONE, NONE, NONE, SELL, BUY, NONE, SELL, NONE, NONE,
        NONE, BUY, NONE, NONE, NONE, NONE, SELL,
        # Ticks 17-29: both windows full
        NONE, BUY, SELL, BUY, NONE, NONE, NONE, NONE, SELL, NONE, NONE, BUY, SELL,
    ]
    # fmt: on

    assert mao_signals(market_data, sideways, 3, 17) == expected
