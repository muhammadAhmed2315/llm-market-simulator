# import csv
# import math
# import random

# import numpy as np

# from simulation.agents.fundamental_agent import FundamentalAgent
# from simulation.agents.technical_agent import TechnicalAgent
# from simulation.simulation import NewsConfig, Simulation


# def main():
#     # Initialise the simulation
#     simulation = Simulation()

#     # Configure news
#     foo = lambda: random.gauss(mu=0, sigma=math.sqrt(0.1))
#     bar = lambda: np.random.poisson(lam=50)  # TODO: Figure out how this works (f_news)
#     news_config = NewsConfig(event_generator=foo, timing_generator=bar)
#     simulation.configure_news(news_config)

#     # Add fundamental agents
#     simulation.add_population(
#         quantity=1000,
#         agent_class=FundamentalAgent,
#         agent_kwargs={
#             "p_active": 0.15,
#             "intial_p_f": lambda: random.uniform(20.0, 25.0),
#             "sigma_delta_p_f": 0.2,
#             "x_opinion": lambda: random.uniform(0.01, 0.1),
#             "x_market": lambda: random.uniform(0.005, 0.25),
#             "lambda_limit": 3,
#         },
#     )

#     # Add technical agents
#     simulation.add_population(
#         quantity=750,
#         agent_class=TechnicalAgent,
#         agent_kwargs={
#             "short_window": 2000,
#             "long_window": 4000,
#             "gamma": 0.01,
#             "t_wait": lambda: random.randint(0, 50),
#         },
#     )

#     simulation.add_population(
#         quantity=750,
#         agent_class=TechnicalAgent,
#         agent_kwargs={
#             "short_window": 1000,
#             "long_window": 2000,
#             "gamma": 0.01,
#             "t_wait": lambda: random.randint(0, 50),
#         },
#     )

#     simulation.run(100000)
#     print(simulation.stats.closing_prices)

#     with open("closing_prices.csv", "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(["tick", "closing_price"])
#         for tick, price in enumerate(simulation.stats.closing_prices):
#             writer.writerow([tick, price])


# if __name__ == "__main__":
#     main()


import csv
import math
import random
import time
from decimal import Decimal

import numpy as np

from config import settings
from simulation.agents.fundamental_agent import FundamentalAgent
from simulation.agents.technical_agent import TechnicalAgent
from simulation.simulation import NewsConfig, Simulation


def main() -> float:
    # Initialise the simulation
    simulation = Simulation()

    # Configure news
    sigma_news_sqrt = math.sqrt(settings.SIGMA_NEWS)
    foo = lambda: random.gauss(mu=settings.MU_NEWS, sigma=sigma_news_sqrt)
    bar = lambda: np.random.poisson(
        lam=settings.LAMBDA_NEWS
    )  # TODO: Figure out how this works (f_news)
    news_config = NewsConfig(event_generator=foo, timing_generator=bar)
    simulation.configure_news(news_config)

    # Add fundamental agents
    simulation.add_population(
        quantity=100,
        agent_class=FundamentalAgent,
        agent_kwargs={
            "p_active": Decimal(0.15),
            "intial_p_f": lambda: Decimal(random.uniform(20.0, 25.0)),
            "sigma_delta_p_f": Decimal(0.2),
            "x_opinion": lambda: Decimal(random.uniform(0.01, 0.1)),
            "x_market": lambda: Decimal(random.uniform(0.005, 0.25)),
            "lambda_limit": 3,
        },
    )

    # Add technical agents
    simulation.add_population(
        quantity=75,
        agent_class=TechnicalAgent,
        agent_kwargs={
            "short_window": 200,
            "long_window": 400,
            "gamma": 0.01,
            "t_wait": lambda: random.randint(0, 50),
        },
    )

    simulation.add_population(
        quantity=75,
        agent_class=TechnicalAgent,
        agent_kwargs={
            "short_window": 100,
            "long_window": 200,
            "gamma": 0.01,
            "t_wait": lambda: random.randint(0, 50),
        },
    )

    start = time.perf_counter()
    simulation.run(10_000)
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")

    with open("statistics/results/closing_prices.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "closing_price"])
        for foo in simulation.stats.closing_prices:
            writer.writerow([foo.timestamp, foo.price])

    with open("statistics/results/ohlc_prices.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "open", "high", "low", "close"])
        for foo in simulation.stats.ohlc_prices:
            writer.writerow([foo.timestamp, foo.open, foo.high, foo.low, foo.close])


if __name__ == "__main__":
    main()
