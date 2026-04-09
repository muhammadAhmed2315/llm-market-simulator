from abc import ABC, abstractmethod
from itertools import count
from typing import TYPE_CHECKING

from market_engine.api.market_data import MarketData
from simulation.news_event import NewsEvent
from utils.models.money import Money
from utils.models.order import OrderBase

if TYPE_CHECKING:
    from simulation.simulation_stats import SimulationStats

_agent_ids = count()


class Agent(ABC):
    __slots__ = ("cash", "portfolio", "id")

    def __init__(self, cash: int = 0):
        self.cash = Money(cash)
        self.portfolio: int = 0
        self.id = next(_agent_ids)

    @abstractmethod
    def decide(
        self,
        market_data: MarketData,
        news: NewsEvent | None,
        stats: "SimulationStats",
    ) -> OrderBase | None:
        pass

    def __str__(self):
        return f"Agent(id={self.id}, cash={self.cash}, portfolio={self.portfolio})"
