import csv
import json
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
from simulation.agents.llm_fundamental_agent import LLMFundamentalAgent
from simulation.agents.technical_agent import TechnicalAgent
from simulation.simulation import NewsConfig, Simulation


def main(batch: dict) -> None:
    # Re-seed RNGs so forked processes get independent random sequences
    random.seed(42 + batch["index"])
    np.random.seed(42 + batch["index"])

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
    for _ in range(batch["n_fundamental"]):
        simulation.add_agent(
            FundamentalAgent(
                p_active=Decimal(0.15),
                initial_p_f=Decimal(random.uniform(20.0, 25.0)),
                sigma_delta_p_f=0.2,
                x_opinion=Decimal(random.uniform(0.01, 0.1)),
                x_market=Decimal(random.uniform(0.005, 0.25)),
                lambda_limit=3,
            )
        )

    # Add LLM fundamental agents
    for _ in range(batch["n_llm_fundamental"]):
        simulation.add_agent(
            LLMFundamentalAgent(
                p_active=Decimal(0.15),
                initial_p_f=Decimal(random.uniform(20.0, 25.0)),
                sigma_delta_p_f=0.2,
                x_opinion=Decimal(random.uniform(0.01, 0.1)),
                x_market=Decimal(random.uniform(0.005, 0.25)),
                lambda_limit=3,
                llm_client=LLMClient(),
            )
        )

    # Add technical agents
    n_per_group = batch["n_technical"] // len(batch["technical_windows"])
    for window in batch["technical_windows"]:
        for _ in range(n_per_group):
            simulation.add_agent(
                TechnicalAgent(
                    short_window=window["short"],
                    long_window=window["long"],
                    gamma=0.01,
                    max_t_wait=50,
                )
            )

    start = time.perf_counter()
    simulation.run(batch["n_ticks"])
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")

    base_dir = f"statistics/{batch['n_technical']}"
    os.makedirs(base_dir, exist_ok=True)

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
    filepath = f"statistics/{batch['n_technical']}/{batch['index']}.csv"
    if os.path.exists(filepath):
        print(
            f"Skipping group_size={batch['n_technical']}, iteration {batch['index']}/{batch['n_runs']} (already exists)"
        )
        return
    print(
        f"Running group_size={batch['n_technical']}, iteration {batch['index']}/{batch['n_runs']}"
    )
    while True:
        try:
            main(batch)
            break
        except Exception as e:
            print(
                f"Run crashed (group_size={batch['n_technical']}, iteration {batch['index']}/{batch['n_runs']}): {e}. Retrying..."
            )
            import traceback

            traceback.print_exc()


BATCHES = [
    {
        "n_runs": 1,
        "n_ticks": 1_000,
        "n_fundamental": 0,
        "n_llm_fundamental": 100,
        "n_technical": 150,
        "technical_windows": [
            {"short": 200, "long": 400},
            {"short": 100, "long": 200},
        ],
    },
]


if __name__ == "__main__":
    expanded = [
        {**batch, "index": i} for batch in BATCHES for i in range(batch["n_runs"])
    ]
    total = len(expanded)
    completed = 0
    num_workers = 1
    print(f"Starting simulations with {num_workers} workers")
    with Pool(processes=num_workers) as pool:
        for _ in pool.imap_unordered(func_parent, expanded):
            completed += 1
            pct = completed / total * 100
            bar_len = 40
            filled = int(bar_len * completed // total)
            bar = "█" * filled + "░" * (bar_len - filled)
            sys.stdout.write(f"\r|{bar}| {pct:5.1f}%  ({completed}/{total} batches)")
            sys.stdout.flush()
    print()

    for batch in BATCHES:
        config_path = f"statistics/{batch['n_technical']}/config.json"
        with open(config_path, "w") as f:
            json.dump({k: v for k, v in batch.items() if k != "index"}, f, indent=2)
