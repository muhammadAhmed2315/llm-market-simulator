from abc import ABC, abstractmethod
from itertools import count
from typing import TYPE_CHECKING

from market_engine.api.market_data import MarketData
from market_engine.models.money import Money
from simulation.order_request import OrderRequest

if TYPE_CHECKING:
    from simulation.simulation import NewsEvent

_agent_ids = count()


class Agent(ABC):
    __slots__ = ("cash", "portfolio", "id")

    def __init__(self):
        self.cash = Money(0)
        self.portfolio: int = 0
        self.id = next(_agent_ids)

    @abstractmethod
    def decide(self, market_data: MarketData, news: "NewsEvent | None") -> OrderRequest:
        pass

    def __str__(self):
        return f"Agent(id={self.id}, cash={self.cash}, portfolio={self.portfolio})"
