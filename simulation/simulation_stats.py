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

        # <disposition_name, {"BUY": int, "SELL": int, "HOLD": int}>
        self.decision_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"BUY": 0, "SELL": 0, "HOLD": 0}
        )

        # <disposition_name, {"BUY": [timesteps], "SELL": [timesteps]}>
        self.value_agent_activity: dict[str, dict[str, list[int]]] = defaultdict(
            lambda: {"BUY": [], "SELL": []}
        )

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

    def record_decision(self, disposition: str, action: str) -> None:
        self.decision_counts[disposition][action] += 1

    def record_value_agent_activity(
        self, disposition: str, action: str, timestamp: int
    ) -> None:
        if action in ("BUY", "SELL"):
            self.value_agent_activity[disposition][action].append(timestamp)

    def print_decision_summary(self) -> None:
        print("\n" + "=" * 60)
        print("DECISION SUMMARY BY DISPOSITION")
        print("=" * 60)
        for disposition, counts in sorted(self.decision_counts.items()):
            total = sum(counts.values())
            buy_pct = counts["BUY"] / total * 100 if total else 0
            sell_pct = counts["SELL"] / total * 100 if total else 0
            hold_pct = counts["HOLD"] / total * 100 if total else 0
            print(
                f"{disposition:20s}  "
                f"BUY={counts['BUY']:4d} ({buy_pct:5.1f}%)  "
                f"SELL={counts['SELL']:4d} ({sell_pct:5.1f}%)  "
                f"HOLD={counts['HOLD']:4d} ({hold_pct:5.1f}%)  "
                f"Total={total}"
            )
        print("=" * 60)
