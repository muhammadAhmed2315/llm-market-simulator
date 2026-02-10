from typing import NamedTuple

from market_engine.models.money import Money


class PriceTick(NamedTuple):
    timestamp: int
    price: Money


class SimulationStats:
    def __init__(self):
        self.closing_prices: list[PriceTick] = []

    def record_closing_price(self, timestamp: int, price: Money) -> None:
        self.closing_prices.append(PriceTick(timestamp, price))
