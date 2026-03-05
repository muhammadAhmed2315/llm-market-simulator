from collections import defaultdict
from typing import NamedTuple

from utils.models.money import Money


class PriceTick(NamedTuple):
    timestamp: int
    price: Money


class SimulationStats:
    def __init__(self):
        self.closing_prices: list[PriceTick] = []
        # <timestamp, number of buy orders placed by technical agents>
        self.technical_agents_buy_activity: dict[int, int] = defaultdict(int)
        # <timestamp, number of sell orders placed by technical agents>
        self.technical_agents_sell_activity: dict[int, int] = defaultdict(int)
        # <timestamp, [bid side volume, ask side volume]>
        self.order_book_depth: dict[int, tuple[int, int]] = {}
        # list of [timestep, best ask - best bid]
        self.bid_ask_spread: list[tuple[int, Money]] = []
        # <(short, long), [timesteps  fired]>
        self.mao_buy_signals: dict[tuple[int, int], list[int]] = {}
        # <(short, long), [timesteps  fired]>
        self.mao_sell_signals: dict[tuple[int, int], list[int]] = {}

    def record_closing_price(self, timestamp: int, price: Money) -> None:
        self.closing_prices.append(PriceTick(timestamp, price))

    def record_technical_agents_buy_activity(self, timestamp: int) -> None:
        self.technical_agents_buy_activity[timestamp] += 1

    def record_technical_agents_sell_activity(self, timestamp: int) -> None:
        self.technical_agents_sell_activity[timestamp] += 1

    def record_order_book_depth(
        self, timestamp: int, bid_side: int, ask_side: int
    ) -> None:
        self.order_book_depth[timestamp] = [bid_side, ask_side]

    def record_bid_ask_spread(self, timestamp: int, spread: Money) -> None:
        self.bid_ask_spread.append((timestamp, spread))

    def record_mao_buy_signals(self, short: int, long: int, timestamp: int) -> None:
        if (short, long) not in self.mao_buy_signals:
            self.mao_buy_signals[(short, long)] = [timestamp]
        else:
            self.mao_buy_signals[(short, long)].append(timestamp)

    def record_mao_sell_signals(self, short: int, long: int, timestamp: int) -> None:
        if (short, long) not in self.mao_sell_signals:
            self.mao_sell_signals[(short, long)] = [timestamp]
        else:
            self.mao_sell_signals[(short, long)].append(timestamp)
