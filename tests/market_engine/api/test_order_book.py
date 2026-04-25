from dataclasses import replace

import pytest

from config import settings as _settings
from market_engine.api.order_book import OrderBook
from utils.events.event_bus import EventBus
from utils.events.event_types import BBOUpdated, VolumeUpdated
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder
from utils.models.side import Side


# ==============================
# FIXTURES
# ==============================
@pytest.fixture
def market() -> OrderBook:
    """Creates a fresh OrderBook instance for each test."""
    event_bus = EventBus()
    return OrderBook(event_bus)


# ==============================
# LIMIT ORDER TESTS
# ==============================
@pytest.mark.parametrize(
    "order",
    [
        LimitOrder(100, Money(100), Side.BUY, 0, ""),
        LimitOrder(100, Money(100), Side.SELL, 0, ""),
    ],
)
def test_single_limit_order(market: OrderBook, order: LimitOrder) -> None:
    """
    Verify that placing a single limit order with no opposing liquidity produces no
    trades.
    """
    assert market.place_order(order) == []


@pytest.mark.parametrize(
    "first_side, second_side", [(Side.BUY, Side.SELL), (Side.SELL, Side.BUY)]
)
def test_zero_spread_limit_order_trades(
    market: OrderBook, first_side: Side, second_side: Side
) -> None:
    """
    Ensure that two opposing limit orders at the same price execute immediately,
    regardless of which side arrives first. The first order becomes the maker,
    the second becomes the taker.
    """
    orders = [
        LimitOrder(100, Money(50), first_side, 0, "A"),
        LimitOrder(100, Money(50), second_side, 0, "B"),
    ]

    trades = []
    for order in orders:
        trades += market.place_order(order)

    assert len(trades) == 1
    trade = trades[0]

    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == orders[0].id
    assert trade.taker_order_id == orders[1].id


def test_uncrossed_spread_limit_orders(market: OrderBook) -> None:
    """
    Verify that limit orders with a non-crossing spread do not trade.
    Buy at 50, sell at 55 should leave both orders resting in the book.
    """
    buy_order = LimitOrder(100, Money(50), Side.BUY, 0, "A")
    sell_order = LimitOrder(100, Money(55), Side.SELL, 0, "B")

    assert market.place_order(buy_order) == []
    assert market.place_order(sell_order) == []


def test_partial_fill_limit_orders(market: OrderBook) -> None:
    """
    Verify that a larger resting limit order is partially filled when matched
    against a smaller opposing limit order. The resting order should have
    remaining volume after execution.
    """
    resting_order = LimitOrder(150, Money(50), Side.BUY, 0, "A")
    incoming_order = LimitOrder(100, Money(50), Side.SELL, 0, "B")

    assert market.place_order(resting_order) == []
    trades = market.place_order(incoming_order)

    assert len(trades) == 1
    trade = trades[0]

    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == resting_order.id
    assert trade.taker_order_id == incoming_order.id


def test_time_priority_limit_orders(market: OrderBook) -> None:
    """
    Ensure FIFO time priority among limit orders at the same price level.
    When multiple orders exist at the same price, earlier orders should be
    matched first (price-time priority).
    """
    first_buy = LimitOrder(100, Money(50), Side.BUY, 0, "A")
    second_buy = LimitOrder(100, Money(50), Side.BUY, 0, "B")
    incoming_sell = LimitOrder(150, Money(50), Side.SELL, 0, "C")

    assert market.place_order(first_buy) == []
    assert market.place_order(second_buy) == []
    trades = market.place_order(incoming_sell)

    assert len(trades) == 2

    # First trade should match the first buy order (time priority)
    assert trades[0].price == Money(50)
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == first_buy.id
    assert trades[0].taker_order_id == incoming_sell.id

    # Second trade should match the second buy order
    assert trades[1].price == Money(50)
    assert trades[1].volume == 50
    assert trades[1].maker_order_id == second_buy.id
    assert trades[1].taker_order_id == incoming_sell.id


def test_price_priority_limit_orders(market: OrderBook) -> None:
    """
    Ensure that price priority is respected before time priority.
    Higher-priced buy orders should match before lower-priced ones,
    regardless of submission time.
    """
    lower_bid = LimitOrder(100, Money(49), Side.BUY, 0, "A")
    higher_bid = LimitOrder(100, Money(51), Side.BUY, 0, "B")
    incoming_sell = LimitOrder(100, Money(49), Side.SELL, 0, "C")

    assert market.place_order(lower_bid) == []
    assert market.place_order(higher_bid) == []
    trades = market.place_order(incoming_sell)

    assert len(trades) == 1
    trade = trades[0]

    # Should match the higher bid (price priority)
    assert trade.price == Money(51)
    assert trade.volume == 100
    assert trade.maker_order_id == higher_bid.id
    assert trade.taker_order_id == incoming_sell.id


def test_walking_the_book_limit_orders(market: OrderBook) -> None:
    """
    Verify that a large aggressive limit order walks the book, matching across
    multiple price levels in order of price priority, then time priority.
    """
    best_bid = LimitOrder(100, Money(50), Side.BUY, 0, "A")
    second_bid = LimitOrder(100, Money(49), Side.BUY, 0, "B")
    third_bid = LimitOrder(100, Money(48), Side.BUY, 0, "C")
    large_sell = LimitOrder(250, Money(48), Side.SELL, 0, "D")

    assert market.place_order(best_bid) == []
    assert market.place_order(second_bid) == []
    assert market.place_order(third_bid) == []

    trades = market.place_order(large_sell)
    assert len(trades) == 3

    # Should match best price first (50), then walk down
    assert trades[0].price == Money(50)
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == best_bid.id
    assert trades[0].taker_order_id == large_sell.id

    assert trades[1].price == Money(49)
    assert trades[1].volume == 100
    assert trades[1].maker_order_id == second_bid.id
    assert trades[1].taker_order_id == large_sell.id

    # Only partial fill at the third level (50 out of 100)
    assert trades[2].price == Money(48)
    assert trades[2].volume == 50
    assert trades[2].maker_order_id == third_bid.id
    assert trades[2].taker_order_id == large_sell.id


def test_aggressive_buy_limit_order_crosses_spread(market: OrderBook) -> None:
    """
    Verify that an aggressive buy limit order that crosses the spread executes
    at the resting sell order's price (maker price), not the taker's limit price.
    This demonstrates price improvement for the taker.
    """
    resting_sell = LimitOrder(100, Money(50), Side.SELL, 0, "A")
    aggressive_buy = LimitOrder(100, Money(52), Side.BUY, 0, "B")

    assert market.place_order(resting_sell) == []
    trades = market.place_order(aggressive_buy)

    assert len(trades) == 1
    trade = trades[0]

    # Execution at maker's price (50), not taker's limit (52)
    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == resting_sell.id
    assert trade.taker_order_id == aggressive_buy.id


def test_aggressive_sell_limit_order_crosses_spread(market: OrderBook) -> None:
    """
    Verify that an aggressive sell limit order that crosses the spread executes
    at the resting buy order's price. Symmetric test to the aggressive buy case.
    """
    resting_buy = LimitOrder(100, Money(55), Side.BUY, 0, "A")
    aggressive_sell = LimitOrder(100, Money(52), Side.SELL, 0, "B")

    assert market.place_order(resting_buy) == []
    trades = market.place_order(aggressive_sell)

    assert len(trades) == 1
    trade = trades[0]

    # Execution at maker's price (55), not taker's limit (52)
    assert trade.price == Money(55)
    assert trade.volume == 100
    assert trade.maker_order_id == resting_buy.id
    assert trade.taker_order_id == aggressive_sell.id


def test_multiple_price_levels_limit_orders(market: OrderBook) -> None:
    """
    Verify that a single limit order can match against multiple price levels
    until its volume is exhausted, leaving any remaining volume as a resting order.
    """
    first_ask = LimitOrder(50, Money(51), Side.SELL, 0, "A")
    second_ask = LimitOrder(50, Money(52), Side.SELL, 0, "B")
    third_ask = LimitOrder(50, Money(53), Side.SELL, 0, "C")
    large_buy = LimitOrder(120, Money(53), Side.BUY, 0, "D")

    assert market.place_order(first_ask) == []
    assert market.place_order(second_ask) == []
    assert market.place_order(third_ask) == []

    trades = market.place_order(large_buy)
    assert len(trades) == 3

    # Match best ask first (51)
    assert trades[0].price == Money(51)
    assert trades[0].volume == 50
    assert trades[0].maker_order_id == first_ask.id
    assert trades[0].taker_order_id == large_buy.id

    # Then second best (52)
    assert trades[1].price == Money(52)
    assert trades[1].volume == 50
    assert trades[1].maker_order_id == second_ask.id
    assert trades[1].taker_order_id == large_buy.id

    # Finally partial fill at third level (20 out of 50)
    assert trades[2].price == Money(53)
    assert trades[2].volume == 20
    assert trades[2].maker_order_id == third_ask.id
    assert trades[2].taker_order_id == large_buy.id


def test_limit_order_partial_fill_remainder_posted(market: OrderBook) -> None:
    """
    Verify that when a limit order is partially filled, the remaining volume
    is posted to the book as a resting order at the original limit price.
    """
    resting_sell = LimitOrder(50, Money(100), Side.SELL, 0, "A")
    large_buy = LimitOrder(200, Money(100), Side.BUY, 0, "B")

    assert market.place_order(resting_sell) == []
    trades = market.place_order(large_buy)

    # Should have one trade for the 50 units available
    assert len(trades) == 1
    assert trades[0].volume == 50

    # The remaining 150 units should now be the best bid
    # We can verify by placing a small sell order
    test_sell = LimitOrder(10, Money(100), Side.SELL, 0, "C")
    subsequent_trades = market.place_order(test_sell)

    assert len(subsequent_trades) == 1
    assert subsequent_trades[0].maker_order_id == large_buy.id
    assert subsequent_trades[0].volume == 10


# ==============================
# MARKET ORDER TESTS
# ==============================
@pytest.mark.parametrize(
    "order",
    [
        MarketOrder(100, Side.BUY, 0, "A"),
        MarketOrder(100, Side.SELL, 0, "B"),
    ],
)
def test_market_order_no_liquidity(market: OrderBook, order: MarketOrder) -> None:
    """
    Verify that a market order with no opposing liquidity produces no trades.
    Market orders require liquidity on the opposite side to execute.
    """
    assert market.place_order(order) == []


def test_full_fill_single_price(market: OrderBook) -> None:
    """
    Verify that a market order fills completely at a single price level when
    sufficient liquidity exists at that price.
    """
    limit_order = LimitOrder(50, Money(100), Side.SELL, 0, "A")
    market_order = MarketOrder(50, Side.BUY, 0, "B")

    assert market.place_order(limit_order) == []

    trades = market.place_order(market_order)
    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 50


def test_full_fill_multiple_orders_same_price(market: OrderBook) -> None:
    """
    Verify that a market order fills completely across multiple resting orders
    at the same price level, respecting time priority within the level.
    """
    first_sell = LimitOrder(30, Money(100), Side.SELL, 0, "A")
    second_sell = LimitOrder(20, Money(100), Side.SELL, 0, "B")
    market_buy = MarketOrder(50, Side.BUY, 0, "C")

    assert market.place_order(first_sell) == []
    assert market.place_order(second_sell) == []

    trades = market.place_order(market_buy)
    assert len(trades) == 2
    assert trades[0].price == Money(100)
    assert trades[0].volume == 30
    assert trades[0].maker_order_id == first_sell.id
    assert trades[1].price == Money(100)
    assert trades[1].volume == 20
    assert trades[1].maker_order_id == second_sell.id


def test_market_order_walk_through_two_levels(market: OrderBook) -> None:
    """
    Verify that a market order walks through two price levels to achieve a
    complete fill, consuming liquidity at each level in price priority order.
    """
    first_sell = LimitOrder(40, Money(100), Side.SELL, 0, "A")
    second_sell = LimitOrder(30, Money(101), Side.SELL, 0, "B")
    market_buy = MarketOrder(60, Side.BUY, 0, "C")

    assert market.place_order(first_sell) == []
    assert market.place_order(second_sell) == []

    trades = market.place_order(market_buy)
    assert len(trades) == 2
    assert trades[0].price == Money(100)
    assert trades[0].volume == 40
    assert trades[1].price == Money(101)
    assert trades[1].volume == 20

    # Verify total cost: 40*100 + 20*101 = 6020
    total_cost = sum(trade.price.amount * trade.volume for trade in trades)
    assert total_cost == 6020


def test_market_order_walk_through_four_levels(market: OrderBook) -> None:
    """
    Verify that a market order walks through four price levels, filling at
    each level according to available liquidity until the order is satisfied.
    """
    market.place_order(LimitOrder(10, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(20, Money(101), Side.SELL, 0, "B"))
    market.place_order(LimitOrder(30, Money(102), Side.SELL, 0, "C"))
    market.place_order(LimitOrder(40, Money(103), Side.SELL, 0, "D"))

    market_buy = MarketOrder(75, Side.BUY, 0, "E")
    trades = market.place_order(market_buy)

    assert len(trades) == 4
    assert trades[0].price == Money(100) and trades[0].volume == 10
    assert trades[1].price == Money(101) and trades[1].volume == 20
    assert trades[2].price == Money(102) and trades[2].volume == 30
    assert trades[3].price == Money(103) and trades[3].volume == 15

    total_cost = sum(trade.price.amount * trade.volume for trade in trades)
    assert total_cost == 7625


def test_market_order_partial_fill_insufficient_liquidity(market: OrderBook) -> None:
    """
    Verify that a market order partially fills when available liquidity is
    insufficient. The unfilled portion is cancelled, not posted to the book.
    """
    market.place_order(LimitOrder(50, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(30, Money(101), Side.SELL, 0, "B"))

    market_buy = MarketOrder(100, Side.BUY, 0, "C")
    trades = market.place_order(market_buy)

    assert len(trades) == 2
    total_filled = sum(trade.volume for trade in trades)
    assert total_filled == 80


def test_market_sell_into_bids(market: OrderBook) -> None:
    """
    Verify that a market sell order executes against bid orders, starting
    with the best (highest) bid and walking down through price levels.
    """
    market.place_order(LimitOrder(40, Money(99), Side.BUY, 0, "A"))
    market.place_order(LimitOrder(30, Money(98), Side.BUY, 0, "B"))

    market_sell = MarketOrder(50, Side.SELL, 0, "C")
    trades = market.place_order(market_sell)

    assert len(trades) == 2
    assert trades[0].price == Money(99) and trades[0].volume == 40
    assert trades[1].price == Money(98) and trades[1].volume == 10

    total_proceeds = sum(trade.price.amount * trade.volume for trade in trades)
    assert total_proceeds == 4940


def test_market_sell_walks_down_bid_levels(market: OrderBook) -> None:
    """
    Verify that a market sell order walks down through multiple bid levels,
    matching against progressively lower prices until fully filled.
    """
    market.place_order(LimitOrder(25, Money(100), Side.BUY, 0, "A"))
    market.place_order(LimitOrder(25, Money(99), Side.BUY, 0, "B"))
    market.place_order(LimitOrder(25, Money(98), Side.BUY, 0, "C"))
    market.place_order(LimitOrder(25, Money(97), Side.BUY, 0, "D"))

    market_sell = MarketOrder(80, Side.SELL, 0, "E")
    trades = market.place_order(market_sell)

    assert len(trades) == 4
    assert trades[0].price == Money(100) and trades[0].volume == 25
    assert trades[1].price == Money(99) and trades[1].volume == 25
    assert trades[2].price == Money(98) and trades[2].volume == 25
    assert trades[3].price == Money(97) and trades[3].volume == 5


def test_market_order_exact_liquidity_match(market: OrderBook) -> None:
    """
    Verify that a market order matching exactly the available liquidity fills
    completely, leaving the opposite side of the book empty.
    """
    market.place_order(LimitOrder(100, Money(100), Side.SELL, 0, "A"))

    market_buy = MarketOrder(100, Side.BUY, 0, "B")
    trades = market.place_order(market_buy)

    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 100


def test_market_order_tiny_quantity(market: OrderBook) -> None:
    """
    Verify that a very small market order executes correctly against large
    resting liquidity, consuming only the required minimal quantity.
    """
    market.place_order(LimitOrder(1000, Money(100), Side.SELL, 0, "A"))

    market_buy = MarketOrder(1, Side.BUY, 0, "B")
    trades = market.place_order(market_buy)

    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 1


def test_market_order_clears_level_completely(market: OrderBook) -> None:
    """
    Verify that when a market order completely exhausts a price level, the
    best price immediately moves to the next available level, creating a gap.
    """
    market.place_order(LimitOrder(60, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(40, Money(105), Side.SELL, 0, "B"))

    market_buy = MarketOrder(60, Side.BUY, 0, "C")
    trades = market.place_order(market_buy)

    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 60

    # Verify best ask is now at 105
    next_order = MarketOrder(1, Side.BUY, 0, "D")
    next_trades = market.place_order(next_order)
    assert next_trades[0].price == Money(105)


def test_multiple_small_market_orders_sequential(market: OrderBook) -> None:
    """
    Verify that multiple sequential market orders execute correctly against
    a single large resting order, gradually consuming it over time.
    """
    market.place_order(LimitOrder(100, Money(100), Side.SELL, 0, "A"))

    trades1 = market.place_order(MarketOrder(30, Side.BUY, 0, "B"))
    assert len(trades1) == 1 and trades1[0].volume == 30

    trades2 = market.place_order(MarketOrder(30, Side.BUY, 0, "C"))
    assert len(trades2) == 1 and trades2[0].volume == 30

    trades3 = market.place_order(MarketOrder(30, Side.BUY, 0, "D"))
    assert len(trades3) == 1 and trades3[0].volume == 30

    # All should execute at price 100
    assert all(t.price == Money(100) for t in trades1 + trades2 + trades3)


def test_market_order_large_size_minimal_liquidity(market: OrderBook) -> None:
    """
    Verify that a large market order against minimal liquidity fills only
    the available quantity, with the unfilled remainder cancelled.
    """
    market.place_order(LimitOrder(5, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(5, Money(110), Side.SELL, 0, "B"))
    market.place_order(LimitOrder(5, Money(120), Side.SELL, 0, "C"))

    market_buy = MarketOrder(1000, Side.BUY, 0, "D")
    trades = market.place_order(market_buy)

    assert len(trades) == 3
    total_filled = sum(trade.volume for trade in trades)
    assert total_filled == 15


def test_market_orders_alternating_sides_with_spread(market: OrderBook) -> None:
    """
    Verify that market orders on alternating sides execute correctly when a
    spread exists. Each order matches against its opposite side's best price.
    """
    market.place_order(LimitOrder(50, Money(95), Side.BUY, 0, "A"))
    market.place_order(LimitOrder(50, Money(105), Side.SELL, 0, "B"))

    buy_trades = market.place_order(MarketOrder(20, Side.BUY, 0, "C"))
    assert len(buy_trades) == 1
    assert buy_trades[0].price == Money(105)
    assert buy_trades[0].volume == 20

    sell_trades = market.place_order(MarketOrder(20, Side.SELL, 0, "D"))
    assert len(sell_trades) == 1
    assert sell_trades[0].price == Money(95)
    assert sell_trades[0].volume == 20


# ==============================
# EVENT TESTS
# ==============================
@pytest.mark.parametrize(
    "publish_depth, expected_events",
    [(False, [BBOUpdated]), (True, [BBOUpdated, VolumeUpdated])],
)
def test_cancel_order_respects_depth_publishing_flag(
    monkeypatch: pytest.MonkeyPatch, publish_depth: bool, expected_events: list
) -> None:
    """
    Verify that cancelling an order publishes VolumeUpdated only when
    PUBLISH_ORDER_BOOK_DEPTH is on, the same as place_order does.
    """
    monkeypatch.setattr(
        "market_engine.api.order_book.settings",
        replace(_settings, PUBLISH_ORDER_BOOK_DEPTH=publish_depth),
    )
    event_bus = EventBus()
    market = OrderBook(event_bus)
    order = LimitOrder(5, Money(50), Side.BUY, 0, "A")
    market.place_order(order)

    published = []
    for event_type in (BBOUpdated, VolumeUpdated):
        event_bus.subscribe(event_type, lambda event: published.append(type(event)))
    market.cancel_order(order.id)

    assert published == expected_events


# ==============================
# DISPLAY TESTS
# ==============================
def test_str_lists_resting_orders(market: OrderBook) -> None:
    """
    Verify that printing a non-empty book shows each resting order's size, price and
    ID on the correct side.
    """
    bid = LimitOrder(3, Money(49), Side.BUY, 0, 1)
    ask = LimitOrder(2, Money(51), Side.SELL, 0, 2)
    market.place_order(bid)
    market.place_order(ask)

    text = str(market)

    assert f"3 @ $49.00 ({bid.id})" in text
    assert f"2 @ $51.00 ({ask.id})" in text


def test_str_empty_book(market: OrderBook) -> None:
    """Verify that printing an empty book shows the headers without raising."""
    text = str(market)

    assert "Buy Orders" in text
    assert "Sell Orders" in text
