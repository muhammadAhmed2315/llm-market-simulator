from types import SimpleNamespace

import pytest

import simulation.agents.technical_agent as technical_agent_module
from simulation.agents.technical_agent import TechnicalAgent
from simulation.simulation_stats import SimulationStats
from utils.models.money import Money
from utils.models.order import MarketOrder
from utils.models.side import Side
from utils.models.trade_signal import TradeSignal

DELAY = 3


class FakeMarket:
    """The parts of MarketData a TechnicalAgent reads, set directly by each test."""

    def __init__(self):
        self.now = 0
        self.current_price = Money(20)
        self.signal = TradeSignal.NONE
        self.my_trade_prices: list[Money] = []

    def moving_average_oscillator(self, short: int, long: int) -> TradeSignal:
        return self.signal

    def get_personal_trades(self, agent_id: int) -> list[SimpleNamespace]:
        return [SimpleNamespace(price=p) for p in self.my_trade_prices]


@pytest.fixture
def agent(monkeypatch) -> TechnicalAgent:
    # Fix the random reaction delay so the order's timing is predictable
    monkeypatch.setattr(technical_agent_module.random, "randint", lambda a, b: DELAY)
    return TechnicalAgent(short_window=5, long_window=10, gamma=0.01, max_t_wait=50)


def step(agent: TechnicalAgent, market: FakeMarket, stats: SimulationStats, tick: int):
    market.now = tick
    order = agent.decide(market, None, stats)
    market.signal = TradeSignal.NONE  # a crossover signal lasts one tick
    return order


@pytest.mark.parametrize("signal, side", [(TradeSignal.BUY, Side.BUY), (TradeSignal.SELL, Side.SELL)])
def test_signal_schedules_a_delayed_market_order(agent, signal, side) -> None:
    """
    Verify that an MAO signal doesn't trade immediately: the agent abstains until the
    sampled delay has passed, then sends one market order on the signal's side.
    """
    market, stats = FakeMarket(), SimulationStats()
    market.signal = signal

    orders = [step(agent, market, stats, tick) for tick in range(10, 10 + DELAY + 2)]

    assert orders[:DELAY] == [None] * DELAY
    assert isinstance(orders[DELAY], MarketOrder)
    assert orders[DELAY].side == side
    assert orders[DELAY].timestamp == 10 + DELAY
    assert orders[DELAY + 1] is None  # the scheduled order is sent only once


def test_profit_taking_sells_once_price_rises_more_than_gamma(agent) -> None:
    """
    Verify that after its delayed buy fills, the agent sells as soon as the price is
    more than gamma (1%) above its buy price, and not before.
    """
    market, stats = FakeMarket(), SimulationStats()
    market.signal = TradeSignal.BUY
    for tick in range(0, DELAY + 1):
        step(agent, market, stats, tick)
    market.my_trade_prices = [Money(20)]  # the buy filled at $20.00

    market.current_price = Money("20.20")  # exactly +1%: not more than gamma
    assert step(agent, market, stats, DELAY + 1) is None

    market.current_price = Money("20.21")
    order = step(agent, market, stats, DELAY + 2)
    assert isinstance(order, MarketOrder) and order.side == Side.SELL

    market.current_price = Money(30)
    assert step(agent, market, stats, DELAY + 3) is None  # profit taken once only


def test_no_profit_taking_after_a_sell(agent) -> None:
    market, stats = FakeMarket(), SimulationStats()
    market.signal = TradeSignal.SELL
    for tick in range(0, DELAY + 1):
        step(agent, market, stats, tick)
    market.my_trade_prices = [Money(20)]
    market.current_price = Money(30)

    assert step(agent, market, stats, DELAY + 1) is None


def test_every_tick_is_recorded_as_a_decision(agent) -> None:
    """Verify that technical agents record exactly one decision per tick."""
    market, stats = FakeMarket(), SimulationStats()
    market.signal = TradeSignal.BUY

    for tick in range(10):
        step(agent, market, stats, tick)

    counts = stats.decision_counts["TechnicalAgent"]
    assert counts["MARKET_BUY"] == 1
    assert counts["ABSTAIN"] == 9
