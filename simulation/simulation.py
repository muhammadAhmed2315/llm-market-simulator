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
from market_engine.api.market_data import MarketData
from market_engine.api.order_book import OrderBook
from market_engine.events.event_bus import EventBus
from simulation.agents import Agent
from utils.clock import Clock
import random


class Simulation:
    """
    Coordinates the full market simulation.

    Manages time progression, agents, order book execution, news events, and market
    data updates.
    """

    class NewsProcess:
        """
        Gaussian-based process for generating random news event values.
        """

        def __init__(self, mean: float, std_dev: float) -> None:
            self._mean = mean
            self._std_dev = std_dev

        def generate_event(self) -> float:
            """
            Generate a single random event sampled from the configured Gaussian
            distribution.
            """
            return random.gauss(self._mean, self._std_dev)

    def __init__(self) -> None:
        self.clock = Clock()
        self.event_bus = EventBus()
        self.order_book = OrderBook(self.event_bus, self.clock.get_clock_view())
        self.market_data = MarketData(self.event_bus, self.clock.get_clock_view())
        self.agents: list[Agent] = []
        self.news_process = None

    def add_agent(self, agent: Agent) -> None:
        """Add a single agent instance to the simulation."""
        self.agents.append(agent)

    def add_population(
        self, quantity: int, agent_class: type[Agent], agent_kwargs: dict
    ) -> None:
        """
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
