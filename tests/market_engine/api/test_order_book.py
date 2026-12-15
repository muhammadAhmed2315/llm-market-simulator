from dataclasses import replace

import pytest

from config import settings as _settings
from market_engine.api.order_book import OrderBook
from utils.events.event_bus import EventBus
from utils.events.event_types import BBAUpdated, VolumeUpdated
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder
from utils.models.side import Side


@pytest.fixture
def market() -> OrderBook:
    event_bus = EventBus()
    return OrderBook(event_bus)


@pytest.mark.parametrize(
    "order",
    [
        LimitOrder(100, Money(100), Side.BUY, 0, ""),
        LimitOrder(100, Money(100), Side.SELL, 0, ""),
    ],
)
def test_single_limit_order(market: OrderBook, order: LimitOrder) -> None:
    assert market.place_order(order) == []


@pytest.mark.parametrize(
    "first_side, second_side", [(Side.BUY, Side.SELL), (Side.SELL, Side.BUY)]
)
def test_zero_spread_limit_order_trades(
    market: OrderBook, first_side: Side, second_side: Side
) -> None:
    """Opposing limit orders at the same price execute immediately, with the earlier order as maker."""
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
    buy_order = LimitOrder(100, Money(50), Side.BUY, 0, "A")
    sell_order = LimitOrder(100, Money(55), Side.SELL, 0, "B")

    assert market.place_order(buy_order) == []
    assert market.place_order(sell_order) == []


def test_partial_fill_limit_orders(market: OrderBook) -> None:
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
    first_buy = LimitOrder(100, Money(50), Side.BUY, 0, "A")
    second_buy = LimitOrder(100, Money(50), Side.BUY, 0, "B")
    incoming_sell = LimitOrder(150, Money(50), Side.SELL, 0, "C")

    assert market.place_order(first_buy) == []
    assert market.place_order(second_buy) == []
    trades = market.place_order(incoming_sell)

    assert len(trades) == 2

    assert trades[0].price == Money(50)
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == first_buy.id
    assert trades[0].taker_order_id == incoming_sell.id

    assert trades[1].price == Money(50)
    assert trades[1].volume == 50
    assert trades[1].maker_order_id == second_buy.id
    assert trades[1].taker_order_id == incoming_sell.id


def test_price_priority_limit_orders(market: OrderBook) -> None:
    lower_bid = LimitOrder(100, Money(49), Side.BUY, 0, "A")
    higher_bid = LimitOrder(100, Money(51), Side.BUY, 0, "B")
    incoming_sell = LimitOrder(100, Money(49), Side.SELL, 0, "C")

    assert market.place_order(lower_bid) == []
    assert market.place_order(higher_bid) == []
    trades = market.place_order(incoming_sell)

    assert len(trades) == 1
    trade = trades[0]

    assert trade.price == Money(51)
    assert trade.volume == 100
    assert trade.maker_order_id == higher_bid.id
    assert trade.taker_order_id == incoming_sell.id


def test_walking_the_book_limit_orders(market: OrderBook) -> None:
    best_bid = LimitOrder(100, Money(50), Side.BUY, 0, "A")
    second_bid = LimitOrder(100, Money(49), Side.BUY, 0, "B")
    third_bid = LimitOrder(100, Money(48), Side.BUY, 0, "C")
    large_sell = LimitOrder(250, Money(48), Side.SELL, 0, "D")

    assert market.place_order(best_bid) == []
    assert market.place_order(second_bid) == []
    assert market.place_order(third_bid) == []

    trades = market.place_order(large_sell)
    assert len(trades) == 3

    assert trades[0].price == Money(50)
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == best_bid.id
    assert trades[0].taker_order_id == large_sell.id

    assert trades[1].price == Money(49)
    assert trades[1].volume == 100
    assert trades[1].maker_order_id == second_bid.id
    assert trades[1].taker_order_id == large_sell.id

    assert trades[2].price == Money(48)
    assert trades[2].volume == 50
    assert trades[2].maker_order_id == third_bid.id
    assert trades[2].taker_order_id == large_sell.id


def test_aggressive_buy_limit_order_crosses_spread(market: OrderBook) -> None:
    """A crossing buy limit order executes at the resting ask price, not the taker's limit."""
    resting_sell = LimitOrder(100, Money(50), Side.SELL, 0, "A")
    aggressive_buy = LimitOrder(100, Money(52), Side.BUY, 0, "B")

    assert market.place_order(resting_sell) == []
    trades = market.place_order(aggressive_buy)

    assert len(trades) == 1
    trade = trades[0]

    assert trade.price == Money(50)
    assert trade.volume == 100
    assert trade.maker_order_id == resting_sell.id
    assert trade.taker_order_id == aggressive_buy.id


def test_aggressive_sell_limit_order_crosses_spread(market: OrderBook) -> None:
    """A crossing sell limit order executes at the resting bid price, not the taker's limit."""
    resting_buy = LimitOrder(100, Money(55), Side.BUY, 0, "A")
    aggressive_sell = LimitOrder(100, Money(52), Side.SELL, 0, "B")

    assert market.place_order(resting_buy) == []
    trades = market.place_order(aggressive_sell)

    assert len(trades) == 1
    trade = trades[0]

    assert trade.price == Money(55)
    assert trade.volume == 100
    assert trade.maker_order_id == resting_buy.id
    assert trade.taker_order_id == aggressive_sell.id


def test_multiple_price_levels_limit_orders(market: OrderBook) -> None:
    first_ask = LimitOrder(50, Money(51), Side.SELL, 0, "A")
    second_ask = LimitOrder(50, Money(52), Side.SELL, 0, "B")
    third_ask = LimitOrder(50, Money(53), Side.SELL, 0, "C")
    large_buy = LimitOrder(120, Money(53), Side.BUY, 0, "D")

    assert market.place_order(first_ask) == []
    assert market.place_order(second_ask) == []
    assert market.place_order(third_ask) == []

    trades = market.place_order(large_buy)
    assert len(trades) == 3

    assert trades[0].price == Money(51)
    assert trades[0].volume == 50
    assert trades[0].maker_order_id == first_ask.id
    assert trades[0].taker_order_id == large_buy.id

    assert trades[1].price == Money(52)
    assert trades[1].volume == 50
    assert trades[1].maker_order_id == second_ask.id
    assert trades[1].taker_order_id == large_buy.id

    assert trades[2].price == Money(53)
    assert trades[2].volume == 20
    assert trades[2].maker_order_id == third_ask.id
    assert trades[2].taker_order_id == large_buy.id


def test_limit_order_partial_fill_remainder_posted(market: OrderBook) -> None:
    resting_sell = LimitOrder(50, Money(100), Side.SELL, 0, "A")
    large_buy = LimitOrder(200, Money(100), Side.BUY, 0, "B")

    assert market.place_order(resting_sell) == []
    trades = market.place_order(large_buy)

    assert len(trades) == 1
    assert trades[0].volume == 50

    test_sell = LimitOrder(10, Money(100), Side.SELL, 0, "C")
    subsequent_trades = market.place_order(test_sell)

    assert len(subsequent_trades) == 1
    assert subsequent_trades[0].maker_order_id == large_buy.id
    assert subsequent_trades[0].volume == 10


@pytest.mark.parametrize(
    "order",
    [
        MarketOrder(100, Side.BUY, 0, "A"),
        MarketOrder(100, Side.SELL, 0, "B"),
    ],
)
def test_market_order_no_liquidity(market: OrderBook, order: MarketOrder) -> None:
    assert market.place_order(order) == []


def test_full_fill_single_price(market: OrderBook) -> None:
    limit_order = LimitOrder(50, Money(100), Side.SELL, 0, "A")
    market_order = MarketOrder(50, Side.BUY, 0, "B")

    assert market.place_order(limit_order) == []

    trades = market.place_order(market_order)
    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 50


def test_full_fill_multiple_orders_same_price(market: OrderBook) -> None:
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

    total_cost = sum(trade.price.amount * trade.volume for trade in trades)
    assert total_cost == 6020


def test_market_order_walk_through_four_levels(market: OrderBook) -> None:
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
    """Unfilled remainder of a market order is cancelled rather than posted to the book."""
    market.place_order(LimitOrder(50, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(30, Money(101), Side.SELL, 0, "B"))

    market_buy = MarketOrder(100, Side.BUY, 0, "C")
    trades = market.place_order(market_buy)

    assert len(trades) == 2
    total_filled = sum(trade.volume for trade in trades)
    assert total_filled == 80


def test_market_sell_into_bids(market: OrderBook) -> None:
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
    market.place_order(LimitOrder(100, Money(100), Side.SELL, 0, "A"))

    market_buy = MarketOrder(100, Side.BUY, 0, "B")
    trades = market.place_order(market_buy)

    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 100


def test_market_order_tiny_quantity(market: OrderBook) -> None:
    market.place_order(LimitOrder(1000, Money(100), Side.SELL, 0, "A"))

    market_buy = MarketOrder(1, Side.BUY, 0, "B")
    trades = market.place_order(market_buy)

    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 1


def test_market_order_clears_level_completely(market: OrderBook) -> None:
    market.place_order(LimitOrder(60, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(40, Money(105), Side.SELL, 0, "B"))

    market_buy = MarketOrder(60, Side.BUY, 0, "C")
    trades = market.place_order(market_buy)

    assert len(trades) == 1
    assert trades[0].price == Money(100)
    assert trades[0].volume == 60

    next_order = MarketOrder(1, Side.BUY, 0, "D")
    next_trades = market.place_order(next_order)
    assert next_trades[0].price == Money(105)


def test_multiple_small_market_orders_sequential(market: OrderBook) -> None:
    market.place_order(LimitOrder(100, Money(100), Side.SELL, 0, "A"))

    trades1 = market.place_order(MarketOrder(30, Side.BUY, 0, "B"))
    assert len(trades1) == 1 and trades1[0].volume == 30

    trades2 = market.place_order(MarketOrder(30, Side.BUY, 0, "C"))
    assert len(trades2) == 1 and trades2[0].volume == 30

    trades3 = market.place_order(MarketOrder(30, Side.BUY, 0, "D"))
    assert len(trades3) == 1 and trades3[0].volume == 30

    assert all(t.price == Money(100) for t in trades1 + trades2 + trades3)


def test_market_order_large_size_minimal_liquidity(market: OrderBook) -> None:
    market.place_order(LimitOrder(5, Money(100), Side.SELL, 0, "A"))
    market.place_order(LimitOrder(5, Money(110), Side.SELL, 0, "B"))
    market.place_order(LimitOrder(5, Money(120), Side.SELL, 0, "C"))

    market_buy = MarketOrder(1000, Side.BUY, 0, "D")
    trades = market.place_order(market_buy)

    assert len(trades) == 3
    total_filled = sum(trade.volume for trade in trades)
    assert total_filled == 15


def test_market_orders_alternating_sides_with_spread(market: OrderBook) -> None:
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


@pytest.mark.parametrize(
    "publish_depth, expected_events",
    [(False, [BBAUpdated]), (True, [BBAUpdated, VolumeUpdated])],
)
def test_cancel_order_respects_depth_publishing_flag(
    monkeypatch: pytest.MonkeyPatch, publish_depth: bool, expected_events: list
) -> None:
    """Cancelling an order publishes VolumeUpdated only when PUBLISH_ORDER_BOOK_DEPTH is enabled."""
    monkeypatch.setattr(
        "market_engine.api.order_book.settings",
        replace(_settings, PUBLISH_ORDER_BOOK_DEPTH=publish_depth),
    )
    event_bus = EventBus()
    market = OrderBook(event_bus)
    order = LimitOrder(5, Money(50), Side.BUY, 0, "A")
    market.place_order(order)

    published = []
    for event_type in (BBAUpdated, VolumeUpdated):
        event_bus.subscribe(event_type, lambda event: published.append(type(event)))
    market.cancel_order(order.id)

    assert published == expected_events


def test_str_lists_resting_orders(market: OrderBook) -> None:
    bid = LimitOrder(3, Money(49), Side.BUY, 0, 1)
    ask = LimitOrder(2, Money(51), Side.SELL, 0, 2)
    market.place_order(bid)
    market.place_order(ask)

    text = str(market)

    assert f"3 @ $49.00 ({bid.id})" in text
    assert f"2 @ $51.00 ({ask.id})" in text


def test_str_empty_book(market: OrderBook) -> None:
    text = str(market)

    assert "Buy Orders" in text
    assert "Sell Orders" in text


@pytest.mark.parametrize(
    "resting_side, incoming_side, resting_price, incoming_price",
    [
        (Side.SELL, Side.BUY, Money(50), Money(55)),
        (Side.BUY, Side.SELL, Money(55), Money(50)),
    ],
)
def test_self_trade_limit_order_cancels_newest_and_keeps_resting(
    market: OrderBook,
    resting_side: Side,
    incoming_side: Side,
    resting_price: Money,
    incoming_price: Money,
) -> None:
    """Cancel Newest: a crossing limit order produces no trade, does not rest, and leaves the resting order intact."""
    resting = LimitOrder(100, resting_price, resting_side, 0, 1)
    incoming = LimitOrder(150, incoming_price, incoming_side, 0, 1)

    assert market.place_order(resting) == []
    assert market.place_order(incoming) == []

    # Incoming order was cancelled rather than posted to the book
    assert market.place_order(MarketOrder(150, resting_side, 0, 2)) == []

    # Original resting order remains completely intact and matchable by another agent
    trades = market.place_order(MarketOrder(150, incoming_side, 0, 2))
    assert len(trades) == 1
    assert trades[0].price == resting_price
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == resting.id
    assert trades[0].maker_agent_id == 1
    assert trades[0].taker_agent_id == 2


def test_self_trade_market_order_cancels_newest_and_keeps_resting(
    market: OrderBook,
) -> None:
    resting = LimitOrder(100, Money(50), Side.SELL, 0, 1)
    incoming = MarketOrder(100, Side.BUY, 0, 1)

    assert market.place_order(resting) == []
    assert market.place_order(incoming) == []

    trades = market.place_order(MarketOrder(100, Side.BUY, 0, 2))
    assert len(trades) == 1
    assert trades[0].price == Money(50)
    assert trades[0].volume == 100
    assert trades[0].maker_order_id == resting.id


def test_self_trade_after_partial_fill_stops_without_skipping(
    market: OrderBook,
) -> None:
    """Matching stops at the agent's own level without skipping to deeper levels or posting the remainder."""
    level1_other = LimitOrder(40, Money(50), Side.SELL, 0, 2)
    level2_own = LimitOrder(50, Money(51), Side.SELL, 0, 1)
    level3_other = LimitOrder(60, Money(52), Side.SELL, 0, 3)
    market.place_order(level1_other)
    market.place_order(level2_own)
    market.place_order(level3_other)

    trades = market.place_order(LimitOrder(150, Money(52), Side.BUY, 0, 1))
    assert len(trades) == 1
    assert trades[0].price == Money(50)
    assert trades[0].volume == 40
    assert trades[0].maker_order_id == level1_other.id

    # Remaining 110 was cancelled rather than posted as a bid
    assert market.place_order(MarketOrder(200, Side.SELL, 0, 4)) == []

    # Both level 2 (own) and level 3 (other) remain intact on the ask book
    followup = market.place_order(MarketOrder(200, Side.BUY, 0, 4))
    assert len(followup) == 2
    assert followup[0].maker_order_id == level2_own.id and followup[0].volume == 50
    assert followup[1].maker_order_id == level3_other.id and followup[1].volume == 60


def test_same_agent_uncrossed_limit_orders_do_not_trigger_self_trade(
    market: OrderBook,
) -> None:
    resting_ask = LimitOrder(50, Money(55), Side.SELL, 0, 1)
    resting_bid = LimitOrder(60, Money(50), Side.BUY, 0, 1)

    assert market.place_order(resting_ask) == []
    assert market.place_order(resting_bid) == []

    ask_fills = market.place_order(MarketOrder(100, Side.BUY, 0, 2))
    assert len(ask_fills) == 1
    assert ask_fills[0].maker_order_id == resting_ask.id
    assert ask_fills[0].volume == 50

    bid_fills = market.place_order(MarketOrder(100, Side.SELL, 0, 2))
    assert len(bid_fills) == 1
    assert bid_fills[0].maker_order_id == resting_bid.id
    assert bid_fills[0].volume == 60


def test_incoming_order_fully_filled_before_own_resting_order_succeeds(
    market: OrderBook,
) -> None:
    other_ask = LimitOrder(50, Money(50), Side.SELL, 0, 2)
    own_ask = LimitOrder(50, Money(51), Side.SELL, 0, 1)
    market.place_order(other_ask)
    market.place_order(own_ask)

    trades = market.place_order(LimitOrder(50, Money(51), Side.BUY, 0, 1))
    assert len(trades) == 1
    assert trades[0].maker_order_id == other_ask.id
    assert trades[0].price == Money(50)
    assert trades[0].volume == 50

    assert market.place_order(MarketOrder(50, Side.SELL, 0, 3)) == []
    followup = market.place_order(MarketOrder(50, Side.BUY, 0, 3))
    assert len(followup) == 1
    assert followup[0].maker_order_id == own_ask.id
    assert followup[0].volume == 50
