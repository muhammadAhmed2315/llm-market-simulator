import logging

from logging_config import setup_logging
from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from market_engine.events.event_bus import EventBus
from market_engine.models.money import Money
from market_engine.models.order import Order
from market_engine.models.OrderType import OrderType
from market_engine.models.Side import Side


def main():
    setup_logging(level=logging.INFO)
    logging.getLogger(__name__).info("Simulation starting")

    event_bus = EventBus()
    market = OrderBook(event_bus)
    market_api = MarketData(event_bus)

    market.place_order(Order(100, Money(100), Side.BUY, OrderType.LIMIT))
    market.place_order(Order(150, Money(100), Side.SELL, OrderType.LIMIT))

    print(market_api.trades)
    print(market_api.best_bid)
    print(market_api.best_ask)
    print(market_api.bid_depth)
    print(market_api.ask_depth)


if __name__ == "__main__":
    main()
