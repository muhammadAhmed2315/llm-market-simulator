import csv
import os
import random
import sys
import time
from decimal import Decimal
from multiprocessing import Pool

import numpy as np

from config import settings
from llms.LLMClient import LLMClient
from simulation.agents.fundamental_agent import FundamentalAgent
from simulation.agents.llm_based.disposition import Disposition
from simulation.agents.llm_based.value_agent import ValueAgent
from simulation.agents.technical_agent import TechnicalAgent
from simulation.simulation import NewsConfig, Simulation


def main(batch: dict) -> None:
    # Re-seed RNGs so forked processes get independent random sequences
    random.seed()
    np.random.seed()

    # Initialise the simulation
    simulation = Simulation()

    # Configure news
    foo = lambda: random.gauss(mu=settings.MU_NEWS, sigma=settings.SIGMA_NEWS)
    bar = lambda: np.random.poisson(
        lam=settings.LAMBDA_NEWS
    )  # TODO: Figure out how this works (f_news)
    news_config = NewsConfig(event_generator=foo, timing_generator=bar)
    simulation.configure_news(news_config)

    # Add fundamental agents
    simulation.add_population(
        quantity=40,
        agent_class=FundamentalAgent,
        agent_kwargs={
            "p_active": Decimal(0.15),
            "initial_p_f": lambda: Decimal(random.uniform(20.0, 25.0)),
            "sigma_delta_p_f": 0.2,
            "x_opinion": lambda: Decimal(random.uniform(0.01, 0.1)),
            "x_market": lambda: Decimal(random.uniform(0.005, 0.25)),
            "lambda_limit": 3,
        },
    )

    # Add technical agents
    n_per_group = batch["quantity"] // 2
    for window in batch["windows"]:
        simulation.add_population(
            quantity=n_per_group,
            agent_class=TechnicalAgent,
            agent_kwargs={
                "short_window": window["short"],
                "long_window": window["long"],
                "gamma": 0.01,
                "max_t_wait": 50,
            },
        )

    start = time.perf_counter()
    simulation.run(100_000)
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")

    base_dir = f"statistics/{batch['quantity']}"

    with open(f"{base_dir}/{batch['index']}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "closing_price"])
        for value in simulation.stats.closing_prices:
            writer.writerow([value.timestamp, value.price])

    # with open(
    #     f"{base_dir}/{batch['index']}_technical_agent_activity.csv", "w", newline=""
    # ) as f:
    #     writer = csv.writer(f)
    #     writer.writerow(["tick", "count"])
    #     for tick, count in simulation.stats.technical_agent_activity.items():
    #         writer.writerow([tick, count])

    # with open(f"{base_dir}/{batch['index']}_mao_buy_signals.csv", "w", newline="") as f:
    #     writer = csv.writer(f)
    #     writer.writerow(["short_window", "long_window", "tick"])
    #     for (short, long), timestamps in simulation.stats.mao_buy_signals.items():
    #         for ts in timestamps:
    #             writer.writerow([short, long, ts])

    # with open(
    #     f"{base_dir}/{batch['index']}_mao_sell_signals.csv", "w", newline=""
    # ) as f:
    #     writer = csv.writer(f)
    #     writer.writerow(["short_window", "long_window", "tick"])
    #     for (short, long), timestamps in simulation.stats.mao_sell_signals.items():
    #         for ts in timestamps:
    #             writer.writerow([short, long, ts])

    # with open(f"{base_dir}/{batch['index']}_trading_volume.csv", "w", newline="") as f:
    #     writer = csv.writer(f)
    #     writer.writerow(["tick", "volume"])
    #     for tick, volume in simulation.stats.trading_volume.items():
    #         writer.writerow([tick, volume])


def func_parent(batch) -> None:
    filepath = f"statistics/{batch['quantity']}/{batch['index']}.csv"
    if os.path.exists(filepath):
        print(
            f"Skipping group_size={batch['quantity']}, iteration {batch['index']}/50 (already exists)"
        )
        return
    print(f"Running group_size={batch['quantity']}, iteration {batch['index']}/50")
    while True:
        try:
            main(batch)
            break
        except Exception as e:
            print(
                f"Run crashed (group_size={batch['quantity']}, iteration {batch['index']}/50): {e}. Retrying..."
            )
            import traceback

            traceback.print_exc()


TEMP_BATCHES = [
    {
        "quantity": 60,
        "windows": [
            {"short": 2_000, "long": 4_000},
            {"short": 1_000, "long": 2_000},
        ],
    },
]

BATCHES = []

for batch in TEMP_BATCHES:
    for i in range(1):
        BATCHES.append({**batch, "index": i})


# if __name__ == "__main__":
#     total = len(BATCHES)
#     completed = 0
#     num_workers = 8
#     print(f"Starting simulations with {num_workers} workers")
#     with Pool(processes=num_workers) as pool:
#         for _ in pool.imap_unordered(func_parent, BATCHES):
#             completed += 1
#             pct = completed / total * 100
#             bar_len = 40
#             filled = int(bar_len * completed // total)
#             bar = "█" * filled + "░" * (bar_len - filled)
#             sys.stdout.write(f"\r|{bar}| {pct:5.1f}%  ({completed}/{total} batches)")
#             sys.stdout.flush()
#     print()


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    # Initialise the simulation
    simulation = Simulation()

    for i in range(10):
        agent = ValueAgent(
            llm_client=simulation.llm_client, disposition=Disposition.VALUE_INVESTOR
        )
        agent.portfolio = 50
        simulation.add_agent(agent)

    for i in range(5):
        agent = ValueAgent(
            llm_client=simulation.llm_client, disposition=Disposition.CONTRARIAN
        )
        agent.portfolio = 50
        simulation.add_agent(agent)

    for i in range(5):
        agent = ValueAgent(
            llm_client=simulation.llm_client, disposition=Disposition.AGGRESSIVE
        )
        agent.portfolio = 50
        simulation.add_agent(agent)

    # for disp in Disposition:
    #     for _ in range(2):
    #         agent = ValueAgent(llm_client=simulation.llm_client, disposition=disp)
    #         agent.portfolio = 50
    #         simulation.add_agent(agent)

    start = time.perf_counter()
    try:
        simulation.run(1_000)
    except KeyboardInterrupt:
        print("\nSimulation interrupted. Saving collected data...")
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")

    base_dir = f"statistics"

    with open(f"{base_dir}/results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "closing_price"])
        for value in simulation.stats.closing_prices:
            writer.writerow([value.timestamp, value.price])

    print(
        f"Saved {len(simulation.stats.closing_prices)} closing prices to {base_dir}/results.csv"
    )
