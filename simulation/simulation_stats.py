from collections import defaultdict
from typing import NamedTuple

from utils.models.money import Money


class PriceTick(NamedTuple):
    timestamp: int
    price: Money


class SimulationStats:
    def __init__(self):
        self.closing_prices: list[PriceTick] = []

        # <timestep, number of technical agents active>
        self.technical_agent_activity: dict[int, int] = defaultdict(int)
        # <timestep, number of orders placed (trading volume)>
        self.trading_volume: dict[int, int] = defaultdict(int)

        # <(short, long), [timesteps  fired]>
        self.mao_buy_signals: dict[tuple[int, int], list[int]] = defaultdict(list)
        # <(short, long), [timesteps  fired]>
        self.mao_sell_signals: dict[tuple[int, int], list[int]] = defaultdict(list)

    def record_closing_price(self, timestamp: int, price: Money) -> None:
        self.closing_prices.append(PriceTick(timestamp, price))

    def record_technical_agent_activity(self, timestamp: int) -> None:
        self.technical_agent_activity[timestamp] += 1

    def record_mao_buy_signals(self, short: int, long: int, timestamp: int) -> None:
        self.mao_buy_signals[(short, long)].append(timestamp)

    def record_mao_sell_signals(self, short: int, long: int, timestamp: int) -> None:
        self.mao_sell_signals[(short, long)].append(timestamp)

    def record_trading_volume(self, timestamp: int, volume: int) -> None:
        self.trading_volume[timestamp] += volume
