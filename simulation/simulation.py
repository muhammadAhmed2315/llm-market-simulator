# High-level loop:
# 1. Increment time step t -> t + 1
# 2. Generate news (possibly) and update all fundamental agents' p_f
# 3. Determine which agents are active this step
# 4. Iterate over those agents (in a random order)
#    - Agent observes the current order book and last price
#    - Agent decides
#    - Agent submits the order
#    - Immediately process it in the order book
# 5. End timestep, record closing price, returns, etc.
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    Configuration class for news generation.

    Attributes
    ----------
    event_generator : Callable[..., float]
        Function that generates the numeric value/impact of a news event.
    timing_generator : Callable[..., int]
        Function that returns the number of timesteps until the next event.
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

        # Subscribe to relevant market events to keep state in sync
        self.event_bus.subscribe(TradeExecuted, self._on_trade)

    # ================
    # == PUBLIC API ==
    # ================
    def add_agent(self, agent: Agent) -> None:
        """Add a single agent instance to the simulation."""
        if isinstance(agent, TechnicalAgent):
            # Emit an event to the MarketData and OrderBook classes
            self.event_bus.publish(AgentAdded(agent))

        self.agents[agent.id] = agent

    def configure_news(self, config: NewsConfig) -> None:
        """
        Attach a news configuration to the simulation.

        Parameters
        ----------
        config : NewsConfig
            Specifies how event times and values are generated.
        """
        self.news = config

    def run(self, steps: int) -> None:
        """
        Execute the simulation for a fixed number of timesteps.
        """
        # Shuffle list of agents
        shuffled_agents = list(self.agents.values())
        random.shuffle(shuffled_agents)

        # If no LLM-backed agents are present, run decide() sequentially. The thread
        # pool only helps when decide() blocks on network I/O (LLM calls); for the
        # rule-based agents it adds GIL-bound thread scheduling that makes the order
        # of random.* draws across agents non-deterministic, breaking seed-based
        # reproducibility.
        has_llm_agents = any(
            isinstance(a, LLMFundamentalAgent) for a in self.agents.values()
        )

        # Create empty order queue (.append and .popleft)
        # TODO: Maybe make this a dataclass
        order_queue: list[OrderBase] = []

        # Unique (short, long) MAO windows in use across the technical agent population
        mao_windows: list[tuple[int, int]] = sorted(
            {
                (a._short_window, a._long_window)
                for a in self.agents.values()
                if isinstance(a, TechnicalAgent)
            }
        )

        # Generate news events
        if self.news is not None:
            news_events = self._generate_news_events(steps)
            news_pointer = 0

        self._initialise_order_book()

        # Main simulation loop. Each tick:
        #   1. Pull the news event scheduled for this tick (if any).
        #   2. Run every agent's decide() in parallel via a ThreadPoolExecutor and
        #      collect the resulting orders.
        #   3. Shuffle the order queue so submission order doesn't leak agent-iteration
        #      order into the book.
        #   4. Execute orders sequentially against the book; record the closing price
        #      and advance the clock.
        for i in range(steps):
            if i % 500 == 0:
                print(f"*** {i}/{steps} ***")

            # Get the news event
            news = None
            if self.news is not None:
                if (
                    news_pointer < len(news_events)
                    and news_events[news_pointer].time == i
                ):
                    news = news_events[news_pointer]
                    news_pointer += 1

            # Iterate over each agent and call `decide()`. Use the thread pool only
            # when LLM-backed agents are present (decide() blocks on network I/O);
            # otherwise run sequentially to preserve seed-based reproducibility.
            if has_llm_agents:
                with ThreadPoolExecutor(max_workers=self.decision_workers) as executor:
                    futures = {
                        executor.submit(
                            agent.decide, self.market_data, news, self.stats
                        ): agent
                        for agent in shuffled_agents
                    }
                    for future in as_completed(futures):
                        agent = futures[future]
                        order_request = future.result()

                        if order_request is not None:
                            order_queue.append(order_request)
            else:
                for agent in shuffled_agents:
                    order_request = agent.decide(self.market_data, news, self.stats)
                    if order_request is not None:
                        order_queue.append(order_request)

            # Shuffle the order queue
            random.shuffle(order_queue)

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

            # TODO: Consider using a queue instead (though orders are shuffled); maybe
            #       could just replace with a stack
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

                # self.stats.record_trading_volume(
                #     timestamp=self.clock, volume=sum([t.volume for t in fills])
                # )

                if isinstance(order, LimitOrder) and order.size > 0:
                    owner._resting_order_id = order.id

            self.stats.record_closing_price(
                timestamp=i, price=self.market_data.current_price
            )

            if self.clock % 100 == 0:
                # bid side
                bid_side_volume = 0
                for key in self.order_book._bid_depth._volume_map:
                    bid_side_volume += self.order_book._bid_depth.get_volume(key)

                # ask side
                ask_side_volume = 0
                for key in self.order_book._ask_depth._volume_map:
                    ask_side_volume += self.order_book._ask_depth.get_volume(key)

            order_queue.clear()

            # if i > 0 and i % 50 == 0:
            # print(f"Rate limit pause at tick {i}...")
            # time.sleep(30)

            self.clock += 1

            # Publish an event to let MarketData know that the simulation has moved to
            # the next timestep
            self.event_bus.publish(TimestepTick(step=self.clock))

        self.stats.print_decision_summary()
        print("Done")

    # =================
    # == PRIVATE API ==
    # =================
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
        """
        Given a simulation running for `steps` steps, this function returns a list of
        timestamps at which news events will occur.
        """
        curr_time = 0
        news_times = []

        while curr_time < steps:
            diff = self.news.timing_generator()
            curr_time += diff
            if curr_time < steps:
                news_times.append(curr_time)

        return news_times

    def _generate_news_events(self, steps: int) -> list[NewsEvent]:
        """
        Given a simulation running for `steps` steps, this function returns a list of
        `NewsEvent` objects, returning the timestamp and impact value of each news
        event.
        """
        news_times = self._generate_news_times(steps)
        res = []
        for time in news_times:
            value = self.news.event_generator()
            res.append(NewsEvent(time, value))
        return res

    # ====================
    # == EVENT HANDLERS ==
    # ====================
    def _on_trade(self, event: TradeExecuted) -> None:
        # print("Executing trade...")

        trade = event.trade
        if trade.maker_side == Side.BUY:
            buyer = self.agents[trade.maker_agent_id]
            seller = self.agents[trade.taker_agent_id]
        else:
            buyer = self.agents[trade.taker_agent_id]
            seller = self.agents[trade.maker_agent_id]

        # Update buyer + seller's portfolios
        buyer.portfolio += trade.volume
        seller.portfolio -= trade.volume

        # Update buyer + seller's cash reserves
        trade_value = trade.price * trade.volume
        buyer.cash -= trade_value
        seller.cash += trade_value
