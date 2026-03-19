from abc import ABC, abstractmethod
from itertools import count

from market_engine.api.market_data import MarketData
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import OrderBase

_agent_ids = count()


class Agent(ABC):
    __slots__ = ("cash", "portfolio", "id")

    def __init__(self, cash: int = 0):
        self.cash = Money(cash)
        self.portfolio: int = 0
        self.id = next(_agent_ids)

    @abstractmethod
    def decide(
        self, market_data: MarketData, news: NewsEvent | None
    ) -> OrderBase | None:
        pass

    def __str__(self):
        return f"Agent(id={self.id}, cash={self.cash}, portfolio={self.portfolio})"
