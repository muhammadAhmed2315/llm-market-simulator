import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from market_engine.api.market_data import MarketData
from market_engine.models.money import Money
from market_engine.models.trade_signal import TradeSignal
from simulation.order_request import OrderRequest

if TYPE_CHECKING:
    from simulation.simulation import NewsEvent


@dataclass
class MaoExecutionState:
    pending: bool = False
    execution_time: int = -1
    order_type: TradeSignal = TradeSignal.NONE


class Agent(ABC):
    def __init__(self):
        self.cash = Money(0)
        self.portfolio = {}
        self.id = str(uuid.uuid4())

    @abstractmethod
    def decide(self, market_data: MarketData, news: "NewsEvent | None") -> OrderRequest:
        pass
