import logging
from logging_config import setup_logging
from classes.OrderBook import OrderBook
from classes.EventBus import EventBus
from classes.MarketData import MarketData
from classes.Order import Order
from classes.Money import Money
from classes.Side import Side


def main():
    setup_logging(level=logging.INFO)
    logging.getLogger(__name__).info("Simulation starting")

    event_bus = EventBus()
    market = OrderBook(event_bus)
    market_api = MarketData(event_bus)

    market.place_order(Order(100, Money(100), Side.BUY))
    market.place_order(Order(150, Money(100), Side.SELL))

    print(market_api.trades)
    print(market_api.best_bid)
    print(market_api.best_ask)
    print(market_api.bid_volume)
    print(market_api.ask_volume)


if __name__ == "__main__":
    main()
