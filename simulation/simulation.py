"""
The simulation loop: coordinates the agents, order book, news and statistics.

Each tick, every agent decides from the market state at the start of the tick (so no
agent sees another agent's order from the same tick). The submitted orders are then
shuffled and executed one at a time against the order book, and the closing price is
recorded. Simulation.run lists the exact steps.
"""

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from config import settings
from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from simulation.agents.agent import Agent
from simulation.agents.fundamental_agent import FundamentalAgent
from simulation.agents.llm_fundamental_agent import LLMFundamentalAgent
from simulation.agents.technical_agent import TechnicalAgent
from simulation.news_event import NewsEvent
from simulation.simulation_stats import SimulationStats
from utils.events.event_bus import EventBus
from utils.events.event_types import AgentAdded, TimestepTick, TradeExecuted
from utils.models.money import Money
from utils.models.order import LimitOrder, OrderBase
from utils.models.side import Side
from utils.models.trade_signal import TradeSignal


@dataclass
class NewsConfig:
    """
    Generators for exogenous news events.

    Attributes:
        event_generator: Returns the signed impact value of a news shock.
        timing_generator: Returns the number of ticks until the next shock.
    """

    event_generator: Callable[..., float]
    timing_generator: Callable[..., int]


class Simulation:
    """
    Coordinates the full market simulation.

    Manages time progression, agents, order book execution, news events, and market
    data updates.
    """

    def __init__(self, decision_workers: int = 4) -> None:
        self.clock: int = 0
        self.decision_workers = decision_workers
        self.event_bus = EventBus()
        self.order_book = OrderBook(self.event_bus)
        self.market_data = MarketData(self.event_bus)
        self.agents: dict[int, Agent] = {}
        self.news: NewsConfig | None = None
        self.stats = SimulationStats()

        self.event_bus.subscribe(TradeExecuted, self._on_trade)

    def add_agent(self, agent: Agent) -> None:
        """Add an agent to the simulation and notify MarketData for technical agents."""
        if isinstance(agent, TechnicalAgent):
            self.event_bus.publish(AgentAdded(agent))

        self.agents[agent.id] = agent

    def configure_news(self, config: NewsConfig) -> None:
        """Attach a `NewsConfig` specifying how news shock times and magnitudes are generated."""
        self.news = config

    def run(self, steps: int, verbose: bool = True) -> None:
        """
        Execute the simulation for a fixed number of timesteps.

        If LLM-backed agents are present, their decide() calls run in a thread pool,
        since they spend most of their time waiting on network I/O. One pool is
        created for the whole run and always shut down afterwards, even if the run
        crashes. Without LLM agents, decide() runs sequentially: threads would add
        nothing, and their scheduling would make the order of random.* draws across
        agents non-deterministic, breaking seed-based reproducibility.
        """
        has_llm_agents = any(
            isinstance(a, LLMFundamentalAgent) for a in self.agents.values()
        )
        executor = (
            ThreadPoolExecutor(max_workers=self.decision_workers)
            if has_llm_agents
            else None
        )
        try:
            self._run_steps(steps, executor, verbose=verbose)
        finally:
            if executor is not None:
                executor.shutdown()

    def _run_steps(
        self,
        steps: int,
        executor: ThreadPoolExecutor | None,
        verbose: bool = True,
    ) -> None:
        """
        The main loop of run(). `executor` is the thread pool for decide() calls, or
        None to call decide() sequentially.
        """
        shuffled_agents = list(self.agents.values())
        random.shuffle(shuffled_agents)

        order_queue: list[OrderBase] = []

        # Unique (short, long) MAO windows in use across the technical agent population
        mao_windows: list[tuple[int, int]] = sorted(
            {
                (a._short_window, a._long_window)
                for a in self.agents.values()
                if isinstance(a, TechnicalAgent)
            }
        )

        if self.news is not None:
            news_events = self._generate_news_events(steps)
            news_pointer = 0

        self._initialise_order_book()

        # Main simulation loop. Each tick:
        #   1. Pull the news event scheduled for this tick (if any).
        #   2. Compute and record this tick's MAO crossover signals.
        #   3. Run every agent's decide() and collect the resulting orders: in a
        #      thread pool when LLM agents are present (their decide() waits on
        #      network calls), otherwise sequentially.
        #   4. Shuffle the order queue so submission order doesn't leak agent-iteration
        #      order into the book.
        #   5. Execute orders one at a time against the book (first cancelling a
        #      fundamental agent's previous resting order), record the closing price,
        #      and advance the clock.
        for i in range(steps):
            if verbose and i % 500 == 0:
                print(f"*** {i}/{steps} ***")

            news = None
            if self.news is not None:
                if (
                    news_pointer < len(news_events)
                    and news_events[news_pointer].time == i
                ):
                    news = news_events[news_pointer]
                    news_pointer += 1

            # Compute and record this tick's MAO signals before any agent decides. The
            # result is cached for the tick, so technical agents read the cached value
            # instead of computing it themselves; in threaded LLM runs that means no
            # two threads ever update the oscillator's previous value at the same time.
            for short, long in mao_windows:
                mao_signal = self.market_data.moving_average_oscillator(
                    short=short, long=long
                )
                if mao_signal == TradeSignal.BUY:
                    self.stats.record_mao_buy_signals(
                        short=short, long=long, timestamp=self.clock
                    )
                elif mao_signal == TradeSignal.SELL:
                    self.stats.record_mao_sell_signals(
                        short=short, long=long, timestamp=self.clock
                    )

            # Call every agent's decide(), in the thread pool if there is one.
            # executor.map returns the results in agent order (not completion order),
            # and list() waits for all of them and re-raises any agent's exception.
            def decide(agent: Agent) -> OrderBase | None:
                return agent.decide(self.market_data, news, self.stats)

            if executor is not None:
                order_requests = list(executor.map(decide, shuffled_agents))
            else:
                order_requests = [decide(agent) for agent in shuffled_agents]
            order_queue.extend(r for r in order_requests if r is not None)

            random.shuffle(order_queue)

            for order in order_queue:
                owner = self.agents[order.agent_id]

                # Invariant: a FundamentalAgent / LLMFundamentalAgent has at most one
                # open resting order at a time. Cancel any prior resting order before
                # placing the new one so a stale quote can't sit alongside the new one.
                if isinstance(owner, (FundamentalAgent, LLMFundamentalAgent)):
                    if owner._resting_order_id is not None:
                        self.order_book.cancel_order(owner._resting_order_id)
                        owner._resting_order_id = None
                else:
                    self.stats.record_technical_agent_activity(self.clock)

                fills = self.order_book.place_order(order=order)
                self.stats.record_trading_volume(
                    timestamp=self.clock, volume=sum(t.volume for t in fills)
                )

                if isinstance(order, LimitOrder) and order.size > 0:
                    owner._resting_order_id = order.id

            self.stats.record_closing_price(
                timestamp=i, price=self.market_data.current_price
            )

            order_queue.clear()
            self.clock += 1

            self.event_bus.publish(TimestepTick(step=self.clock))

        if verbose:
            self.stats.print_decision_summary()
            print("Done")

    def _initialise_order_book(self) -> None:
        offset = settings.INITIAL_ORDER_BOOK_SPREAD

        fundamental_agents = [
            agent
            for agent in self.agents.values()
            if isinstance(agent, (FundamentalAgent, LLMFundamentalAgent))
        ]
        mid_price = sum(agent.p_f for agent in fundamental_agents) / len(
            fundamental_agents
        )

        for agent in fundamental_agents:
            if agent.p_f > mid_price:
                order = LimitOrder(
                    size=1,
                    price=mid_price - Money(random.uniform(0, offset)),
                    side=Side.BUY,
                    timestamp=0,
                    agent_id=agent.id,
                )
            else:
                order = LimitOrder(
                    size=1,
                    price=mid_price + Money(random.uniform(0, offset)),
                    side=Side.SELL,
                    timestamp=0,
                    agent_id=agent.id,
                )
            self.order_book.place_order(order)
            if order.size > 0:
                agent._resting_order_id = order.id

    def _generate_news_times(self, steps: int) -> list[int]:
        """Return the tick indices in `[0, steps)` at which news events occur."""
        curr_time = 0
        news_times = []

        while curr_time < steps:
            diff = self.news.timing_generator()
            curr_time += diff
            if curr_time < steps:
                news_times.append(curr_time)

        return news_times

    def _generate_news_events(self, steps: int) -> list[NewsEvent]:
        """Generate the scheduled `NewsEvent` instances for a run of `steps` ticks."""
        news_times = self._generate_news_times(steps)
        res = []
        for news_time in news_times:
            value = self.news.event_generator()
            res.append(NewsEvent(news_time, value))
        return res

    def _on_trade(self, event: TradeExecuted) -> None:
        trade = event.trade
        if trade.maker_side == Side.BUY:
            buyer = self.agents[trade.maker_agent_id]
            seller = self.agents[trade.taker_agent_id]
        else:
            buyer = self.agents[trade.taker_agent_id]
            seller = self.agents[trade.maker_agent_id]

        buyer.portfolio += trade.volume
        seller.portfolio -= trade.volume

        trade_value = trade.price * trade.volume
        buyer.cash -= trade_value
        seller.cash += trade_value
