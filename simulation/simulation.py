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
from utils.clock import Clock


class Simulation:
    def __init__(self) -> None:
        # TODO: Implement a NewsProcess class
        self.clock = Clock()
        self.event_bus = EventBus()
        self.order_book = OrderBook(self.event_bus, self.clock.get_clock_view())
        self.market_data = MarketData(self.event_bus, self.clock.get_clock_view())
        self.agents = []
        self.news_process = None
