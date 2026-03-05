import csv
import os
import random
import sys
import time
from decimal import Decimal
from multiprocessing import Pool

import numpy as np

from config import settings
from simulation.agents.fundamental_agent import FundamentalAgent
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
        quantity=1000,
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

    with open(
        f"{base_dir}/{batch['index']}_technical_buy_activity.csv", "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "buy_count"])
        for timestamp, count in sorted(
            simulation.stats.technical_agents_buy_activity.items()
        ):
            writer.writerow([timestamp, count])

    with open(
        f"{base_dir}/{batch['index']}_technical_sell_activity.csv", "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "sell_count"])
        for timestamp, count in sorted(
            simulation.stats.technical_agents_sell_activity.items()
        ):
            writer.writerow([timestamp, count])

    with open(
        f"{base_dir}/{batch['index']}_order_book_depth.csv", "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "bid_volume", "ask_volume"])
        for timestamp, (bid, ask) in sorted(simulation.stats.order_book_depth.items()):
            writer.writerow([timestamp, bid, ask])

    with open(f"{base_dir}/{batch['index']}_bid_ask_spread.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "spread"])
        for timestamp, spread in simulation.stats.bid_ask_spread:
            writer.writerow([timestamp, spread])

    with open(f"{base_dir}/{batch['index']}_mao_buy_signals.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["short_window", "long_window", "tick"])
        for (short, long), timestamps in simulation.stats.mao_buy_signals.items():
            for ts in timestamps:
                writer.writerow([short, long, ts])

    with open(
        f"{base_dir}/{batch['index']}_mao_sell_signals.csv", "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["short_window", "long_window", "tick"])
        for (short, long), timestamps in simulation.stats.mao_sell_signals.items():
            for ts in timestamps:
                writer.writerow([short, long, ts])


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
    # {
    #     "quantity": 300,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 400,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 500,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 600,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 700,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 800,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 900,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 1000,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 1100,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    # {
    #     "quantity": 1200,
    #     "windows": [
    #         {"short": 2_000, "long": 4_000},
    #         {"short": 1_000, "long": 2_000},
    #     ],
    # },
    {
        "quantity": 1300,
        "windows": [
            {"short": 2_000, "long": 4_000},
            {"short": 1_000, "long": 2_000},
        ],
    },
    {
        "quantity": 1400,
        "windows": [
            {"short": 2_000, "long": 4_000},
            {"short": 1_000, "long": 2_000},
        ],
    },
    {
        "quantity": 1500,
        "windows": [
            {"short": 2_000, "long": 4_000},
            {"short": 1_000, "long": 2_000},
        ],
    },
    {
        "quantity": 1600,
        "windows": [
            {"short": 2_000, "long": 4_000},
            {"short": 1_000, "long": 2_000},
        ],
    },
    {
        "quantity": 1700,
        "windows": [
            {"short": 2_000, "long": 4_000},
            {"short": 1_000, "long": 2_000},
        ],
    },
]

BATCHES = []

for batch in TEMP_BATCHES:
    for i in range(10):
        BATCHES.append({**batch, "index": i})

for batch in TEMP_BATCHES:
    for i in range(10, 20):
        BATCHES.append({**batch, "index": i})

for batch in TEMP_BATCHES:
    for i in range(20, 30):
        BATCHES.append({**batch, "index": i})

for batch in TEMP_BATCHES:
    for i in range(30, 40):
        BATCHES.append({**batch, "index": i})

for batch in TEMP_BATCHES:
    for i in range(40, 50):
        BATCHES.append({**batch, "index": i})


if __name__ == "__main__":
    total = len(BATCHES)
    completed = 0
    num_workers = 10
    print(f"Starting simulations with {num_workers} workers")
    with Pool(processes=num_workers) as pool:
        for _ in pool.imap_unordered(func_parent, BATCHES):
            completed += 1
            pct = completed / total * 100
            bar_len = 40
            filled = int(bar_len * completed // total)
            bar = "█" * filled + "░" * (bar_len - filled)
            sys.stdout.write(f"\r|{bar}| {pct:5.1f}%  ({completed}/{total} batches)")
            sys.stdout.flush()
    print()
