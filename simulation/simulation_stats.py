from dataclasses import dataclass

from market_engine.models.money import Money


@dataclass(slots=True)
class PriceTick:
    timestamp: int
    price: Money


@dataclass(slots=True)
class OHLCTick:
    timestamp: int
    open: Money
    high: Money
    low: Money
    close: Money


class SimulationStats:
    def __init__(self):
        self.closing_prices: list[PriceTick] = []
        self.ohlc_prices: list[OHLCTick] = []

    def record_closing_price(self, timestamp: int, price: Money) -> None:
        self.closing_prices.append(PriceTick(timestamp, price))

    def record_ohlc_price(
        self, timestamp: int, open: Money, high: Money, low: Money, close: Money
    ) -> None:
        self.ohlc_prices.append(OHLCTick(timestamp, open, high, low, close))
