import logging

import matplotlib.pyplot as plt

from logging_config import setup_logging
from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from market_engine.events.event_bus import EventBus
from market_engine.models.money import Money
from market_engine.models.order import LimitOrder, MarketOrder
from market_engine.models.side import Side
from market_engine.models.trade import Trade
from utils.clock import Clock, ClockView


def plot_values(values: list[Trade]) -> None:
    plt.plot([v.price.amount for v in values])
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Line Graph of Values")
    plt.show()


def simulate_market(market: OrderBook) -> None:
    # Simulate realistic market activity - 100 orders
    # Initial order book setup with spread around 100

    # Opening orders - establishing the book
    market.place_order(LimitOrder(50, Money(98.50), Side.BUY, 0))
    market.place_order(LimitOrder(75, Money(99.25), Side.BUY, 0))
    market.place_order(LimitOrder(100, Money(99.75), Side.BUY, 0))
    market.place_order(LimitOrder(80, Money(100.25), Side.SELL, 0))
    market.place_order(LimitOrder(60, Money(100.75), Side.SELL, 0))
    market.place_order(LimitOrder(90, Money(101.50), Side.SELL, 0))

    # More buyers enter
    market.place_order(LimitOrder(45, Money(99.50), Side.BUY, 1))
    market.place_order(LimitOrder(30, Money(97.80), Side.BUY, 1))
    market.place_order(LimitOrder(55, Money(100.00), Side.BUY, 1))

    # Market order hits the offers
    market.place_order(MarketOrder(50, Side.BUY, 2))  # 10

    # Sellers respond
    market.place_order(LimitOrder(40, Money(101.20), Side.SELL, 3))
    market.place_order(LimitOrder(70, Money(102.00), Side.SELL, 3))
    market.place_order(LimitOrder(35, Money(102.75), Side.SELL, 3))

    # More buying pressure
    market.place_order(LimitOrder(65, Money(100.50), Side.BUY, 4))
    market.place_order(MarketOrder(30, Side.BUY, 4))
    market.place_order(LimitOrder(85, Money(100.10), Side.BUY, 4))

    # Balanced activity
    market.place_order(LimitOrder(25, Money(99.90), Side.BUY, 5))
    market.place_order(LimitOrder(40, Money(102.50), Side.SELL, 5))
    market.place_order(LimitOrder(50, Money(98.75), Side.BUY, 5))
    market.place_order(LimitOrder(30, Money(103.25), Side.SELL, 5))  # 20

    # Larger seller enters
    market.place_order(LimitOrder(150, Money(101.80), Side.SELL, 6))
    market.place_order(LimitOrder(45, Money(100.60), Side.BUY, 6))

    # Quick trades
    market.place_order(MarketOrder(40, Side.BUY, 7))
    market.place_order(MarketOrder(35, Side.SELL, 7))

    # Buyers at lower levels
    market.place_order(LimitOrder(60, Money(96.50), Side.BUY, 8))
    market.place_order(LimitOrder(70, Money(97.25), Side.BUY, 8))
    market.place_order(LimitOrder(55, Money(99.15), Side.BUY, 8))

    # Aggressive seller
    market.place_order(MarketOrder(80, Side.SELL, 9))
    market.place_order(LimitOrder(90, Money(100.90), Side.SELL, 9))
    market.place_order(LimitOrder(40, Money(100.05), Side.SELL, 9))  # 30

    # Price drifting up - buyers lifting offers
    market.place_order(LimitOrder(75, Money(101.25), Side.BUY, 10))
    market.place_order(MarketOrder(60, Side.BUY, 10))
    market.place_order(LimitOrder(50, Money(101.95), Side.BUY, 10))

    # Sellers fade the rally
    market.place_order(LimitOrder(85, Money(102.80), Side.SELL, 11))
    market.place_order(LimitOrder(100, Money(103.50), Side.SELL, 11))
    market.place_order(LimitOrder(45, Money(104.10), Side.SELL, 11))

    # Mixed flow
    market.place_order(LimitOrder(35, Money(101.60), Side.BUY, 12))
    market.place_order(LimitOrder(55, Money(102.30), Side.SELL, 12))
    market.place_order(MarketOrder(25, Side.BUY, 12))
    market.place_order(LimitOrder(40, Money(100.85), Side.BUY, 12))  # 40

    # Consolidation around 102
    market.place_order(LimitOrder(60, Money(101.40), Side.BUY, 13))
    market.place_order(LimitOrder(50, Money(102.15), Side.BUY, 13))
    market.place_order(LimitOrder(45, Money(102.85), Side.SELL, 13))
    market.place_order(LimitOrder(70, Money(103.75), Side.SELL, 13))

    # Small orders
    market.place_order(LimitOrder(20, Money(102.05), Side.BUY, 14))
    market.place_order(LimitOrder(15, Money(101.70), Side.BUY, 14))
    market.place_order(LimitOrder(25, Money(103.20), Side.SELL, 14))
    market.place_order(LimitOrder(18, Money(103.90), Side.SELL, 14))

    # Sudden buying interest
    market.place_order(MarketOrder(90, Side.BUY, 15))
    market.place_order(MarketOrder(70, Side.BUY, 15))  # 50

    # Price moved up, sellers provide liquidity
    market.place_order(LimitOrder(80, Money(104.25), Side.SELL, 16))
    market.place_order(LimitOrder(95, Money(105.00), Side.SELL, 16))
    market.place_order(LimitOrder(60, Money(105.80), Side.SELL, 16))

    # Buyers pause, lower bids
    market.place_order(LimitOrder(50, Money(102.60), Side.BUY, 17))
    market.place_order(LimitOrder(65, Money(103.35), Side.BUY, 17))
    market.place_order(LimitOrder(40, Money(101.90), Side.BUY, 17))

    # Market orders on both sides
    market.place_order(MarketOrder(45, Side.SELL, 18))
    market.place_order(MarketOrder(30, Side.BUY, 18))

    # Tight market forming around 103-104
    market.place_order(LimitOrder(75, Money(103.45), Side.BUY, 19))
    market.place_order(LimitOrder(70, Money(103.95), Side.SELL, 19))  # 60

    # Wave of sellers
    market.place_order(LimitOrder(85, Money(103.10), Side.SELL, 20))
    market.place_order(LimitOrder(90, Money(102.55), Side.SELL, 20))
    market.place_order(MarketOrder(55, Side.SELL, 20))

    # Buyers defend
    market.place_order(LimitOrder(100, Money(101.75), Side.BUY, 21))
    market.place_order(LimitOrder(80, Money(102.40), Side.BUY, 21))
    market.place_order(MarketOrder(40, Side.BUY, 21))

    # Choppy action
    market.place_order(LimitOrder(30, Money(103.60), Side.SELL, 22))
    market.place_order(LimitOrder(45, Money(102.80), Side.BUY, 22))
    market.place_order(MarketOrder(20, Side.SELL, 22))
    market.place_order(LimitOrder(55, Money(101.95), Side.BUY, 22))  # 70

    # Large buyer enters
    market.place_order(LimitOrder(150, Money(103.50), Side.BUY, 23))
    market.place_order(MarketOrder(100, Side.BUY, 23))

    # Price running up
    market.place_order(LimitOrder(60, Money(105.15), Side.SELL, 24))
    market.place_order(LimitOrder(75, Money(106.00), Side.SELL, 24))
    market.place_order(LimitOrder(50, Money(106.75), Side.SELL, 24))

    # Profit taking
    market.place_order(MarketOrder(80, Side.SELL, 25))
    market.place_order(MarketOrder(65, Side.SELL, 25))

    # Support comes in
    market.place_order(LimitOrder(70, Money(104.40), Side.BUY, 26))
    market.place_order(LimitOrder(85, Money(103.70), Side.BUY, 26))
    market.place_order(LimitOrder(40, Money(105.25), Side.BUY, 26))  # 80

    # Ranging market
    market.place_order(LimitOrder(50, Money(104.55), Side.BUY, 27))
    market.place_order(LimitOrder(45, Money(105.10), Side.SELL, 27))
    market.place_order(LimitOrder(35, Money(103.85), Side.BUY, 27))
    market.place_order(LimitOrder(40, Money(106.20), Side.SELL, 27))

    # Late session activity
    market.place_order(MarketOrder(50, Side.BUY, 28))
    market.place_order(LimitOrder(60, Money(105.60), Side.BUY, 28))
    market.place_order(MarketOrder(35, Side.SELL, 28))

    # Final orders
    market.place_order(LimitOrder(55, Money(104.90), Side.BUY, 29))
    market.place_order(LimitOrder(65, Money(105.50), Side.SELL, 29))
    market.place_order(LimitOrder(48, Money(103.95), Side.BUY, 29))  # 90

    market.place_order(LimitOrder(52, Money(106.10), Side.SELL, 30))
    market.place_order(MarketOrder(25, Side.BUY, 30))
    market.place_order(LimitOrder(70, Money(104.75), Side.BUY, 30))
    market.place_order(LimitOrder(75, Money(105.35), Side.SELL, 30))

    # Closing activity
    market.place_order(LimitOrder(80, Money(103.80), Side.BUY, 31))
    market.place_order(LimitOrder(60, Money(104.65), Side.BUY, 31))
    market.place_order(LimitOrder(55, Money(106.50), Side.SELL, 31))
    market.place_order(LimitOrder(45, Money(107.25), Side.SELL, 31))
    market.place_order(MarketOrder(30, Side.BUY, 31))
    market.place_order(LimitOrder(50, Money(105.45), Side.BUY, 31))  # 100


def main():
    setup_logging(level=logging.CRITICAL)
    logging.getLogger(__name__).info("Simulation starting")

    clock = Clock()
    clock_view = clock.get_clock_view()

    event_bus = EventBus()
    market = OrderBook(event_bus, clock_view)
    market_api = MarketData(event_bus, clock_view)

    simulate_market(market)
    # print(f"Trades: {len(market_api.trades)}, Prices: {len(market_api.prices)}")
    # plot_values(market_api.trades)

    last_trade = market_api.trades[-1]
    print(last_trade.maker_order_id)
    print(last_trade.taker_order_id)

    market_api.moving_average_oscillator(slow=2, fast=1)


if __name__ == "__main__":
    main()
