# High-level loop:
# 1. Increment time step t → t + 1
# 2. Generate news (possibly) and update all fundamental agents' p_f
# 3. Determine which agents are active this step
# 4. Iterate over those agents (in a random order)
#    - Agent observes the current order book and last price
#    - Agent decides
#    - Agent submits the order
#    - Immediately process it in the order book
# 5. End timestep, record closing price, returns, etc.
import math
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np

from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from market_engine.events.event_bus import EventBus
from simulation.agents.agent import Agent
from utils.clock import Clock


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


@dataclass
class NewsEvent:
    """
    Represents a single news occurrence.

    Attributes
    ----------
    time : int
        Simulation timestep at which the news occurs.
    value : float
        Magnitude or signal of the event.
    """

    time: int
    value: float


class Simulation:
    """
    Coordinates the full market simulation.

    Manages time progression, agents, order book execution, news events, and market
    data updates.
    """

    def __init__(self) -> None:
        self.clock = Clock()
        self.event_bus = EventBus()
        self.order_book = OrderBook(self.event_bus, self.clock.get_clock_view())
        self.market_data = MarketData(self.event_bus, self.clock.get_clock_view())
        self.agents: list[Agent] = []
        self.news: NewsConfig | None = None

    # ================
    # == PUBLIC API ==
    # ================
    def add_agent(self, agent: Agent) -> None:
        """Add a single agent instance to the simulation."""
        self.agents.append(agent)

    def add_population(
        self, quantity: int, agent_class: type[Agent], agent_kwargs: dict
    ) -> None:
        """
        # TODO: Is this really even necessary?
        Create and add multiple agents of the same class.

        Args:
            quantity: Number of agents to create.
            agent_class: Agent subclass to instantiate.
            agent_kwargs: Constructor arguments for each agent.
                Callable values are evaluated per agent to allow for randomized or
                dynamic parameters.
        """
        for _ in range(quantity):
            resolved_kwargs = {}

            for k, v in agent_kwargs.items():
                if callable(v):
                    resolved_kwargs[k] = v()
                else:
                    resolved_kwargs[k] = v

            self.agents.append(agent_class(**resolved_kwargs))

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
        news_events = self._generate_news_events(steps)

    # =================
    # == PRIVATE API ==
    # =================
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


def main():
    # rng = np.random.default_rng(seed=42)
    # random.seed(42)

    simulation = Simulation()
    foo = lambda: random.gauss(mu=0, sigma=math.sqrt(0.1))
    bar = lambda: np.random.poisson(lam=10)

    news_config = NewsConfig(event_generator=foo, timing_generator=bar)
    simulation.configure_news(news_config)

    simulation.run(100)


if __name__ == "__main__":
    main()
