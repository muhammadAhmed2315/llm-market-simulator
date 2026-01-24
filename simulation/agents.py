import random
import uuid
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Callable, override

from market_engine.models.money import Money
from market_engine.models.trading_signal import TradingSignal


class AgentBase(ABC):
    def __init__(self):
        self.cash = Money(0)
        self.portfolio = {}
        self.id = str(uuid.uuid4())

    @abstractmethod
    def decide(self, **kwargs) -> TradingSignal:
        pass


class TechnicalAgent(AgentBase):
    def __init__(
        self,
        short_window: Callable[..., int],
        long_window: Callable[..., int],
        profit_taking_threshold: Callable[..., Decimal],
        signal_delay: Callable[..., int],
    ):
        super().__init__()
        self.short_window = short_window()
        self.long_window = long_window()
        self.profit_taking_threshold = profit_taking_threshold()
        self.signal_delay = signal_delay()
        self.last_signal_price: Money | None = None

    @override
    def decide(self) -> TradingSignal:
        return TradingSignal.BUY


def main():
    def short_window_generator() -> int:
        return 2000

    def long_window_generator() -> int:
        return 4000

    def profit_taking_threshold_generator(min: Decimal, max: Decimal) -> Decimal:
        return Decimal("0.01")

    def signal_delay_generator(min_val: int, max_val: int) -> int:
        return random.randint(min_val, max_val)

    agent = TechnicalAgent(
        short_window_generator,
        long_window_generator,
        lambda: profit_taking_threshold_generator(Decimal("0.005"), Decimal("0.02")),
        lambda: signal_delay_generator(0, 50),
    )

    print(agent.short_window)
    print(agent.long_window)
    print(agent.profit_taking_threshold)
    print(agent.signal_delay)
    print(agent.cash)
    print(agent.portfolio)


main()
