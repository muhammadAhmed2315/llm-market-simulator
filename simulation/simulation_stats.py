from collections import defaultdict
from typing import NamedTuple

from utils.models.money import Money


class PriceTick(NamedTuple):
    timestamp: int
    price: Money


class SimulationStats:
    def __init__(self):
        self.closing_prices: list[PriceTick] = []
        self.technical_agents_activity: dict[int, int] = defaultdict(int)

    def record_closing_price(self, timestamp: int, price: Money) -> None:
        self.closing_prices.append(PriceTick(timestamp, price))

    def record_technical_agents_activity(self, timestamp: int) -> None:
        self.technical_agents_activity[timestamp] += 1
