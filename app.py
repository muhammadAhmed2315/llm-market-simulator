import csv
import json
import logging
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from decimal import Decimal
from multiprocessing import Pool

import numpy as np

from config import settings
from llms.GeminiLLMClient import GeminiLLMClient
from llms.OllamaLLMClient import OllamaLLMClient
from llms.UnslothLoRALLMClient import UnslothLoRALLMClient

LLM_CLIENTS = {
    "gemini": GeminiLLMClient,
    "ollama": OllamaLLMClient,
    "unsloth_lora": UnslothLoRALLMClient,
}
from simulation.agents.fundamental_agent import FundamentalAgent
from simulation.agents.llm_fundamental_agent import LLMFundamentalAgent
from simulation.agents.llm_prompts import PROMPT_VARIANTS, get_prompt_variant
from simulation.agents.technical_agent import TechnicalAgent
from simulation.simulation import NewsConfig, Simulation
from simulation.simulation_stats import (
    DECISION_ACTIONS,
    parse_decision_counts_markdown,
    render_decision_counts_markdown,
)


def build_simulation(batch: dict) -> Simulation:
    """Seed the RNGs and build the simulation (agents and news) described by `batch`."""
    # Re-seed RNGs so forked processes get independent random sequences
    random.seed(42 + batch["index"])
    np.random.seed(42 + batch["index"])

    # Initialise the simulation
    simulation = Simulation(decision_workers=batch.get("decision_workers", 4))

    # Configure news: each shock's size is drawn from N(MU_NEWS, SIGMA_NEWS), and the
    # gap between shocks (in ticks) from a Poisson distribution with mean LAMBDA_NEWS.
    news_config = NewsConfig(
        event_generator=lambda: random.gauss(
            mu=settings.MU_NEWS, sigma=settings.SIGMA_NEWS
        ),
        timing_generator=lambda: np.random.poisson(lam=settings.LAMBDA_NEWS),
    )
    simulation.configure_news(news_config)

    # Add fundamental agents
    for _ in range(batch["n_fundamental"]):
        simulation.add_agent(
            FundamentalAgent(
                p_active=Decimal("0.15"),
                initial_p_f=Decimal(random.uniform(20.0, 25.0)),
                sigma_delta_p_f=0.2,
                x_opinion=Decimal(random.uniform(0.01, 0.1)),
                x_market=Decimal(random.uniform(0.005, 0.25)),
                lambda_limit=3,
            )
        )

    # Add LLM fundamental agents
    llm_client_cls = LLM_CLIENTS[batch.get("llm_client_type", "ollama")]
    llm_model = batch.get("llm_model")
    for _ in range(batch["n_llm_fundamental"]):
        client_kwargs = {"model": llm_model} if llm_model is not None else {}
        simulation.add_agent(
            LLMFundamentalAgent(
                p_active=Decimal("0.15"),
                initial_p_f=Decimal(random.uniform(20.0, 25.0)),
                sigma_delta_p_f=0.2,
                x_opinion=Decimal(random.uniform(0.01, 0.1)),
                x_market=Decimal(random.uniform(0.005, 0.25)),
                lambda_limit=3,
                llm_client=llm_client_cls(**client_kwargs),
                prompt_variant=batch["prompt_variant"],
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

    return simulation


def validate_batch(batch: dict) -> None:
    """
    Reject a batch with LLM agents but no valid `prompt_variant`, before any run starts.
    There is deliberately no default: the variant decides which experiment a run
    belongs to, so it must be recorded in the batch (and therefore in config.json).
    """
    if batch["n_llm_fundamental"] == 0:
        return
    if "prompt_variant" not in batch:
        raise ValueError(
            "Batch has LLM agents but no 'prompt_variant'. Set it to one of: "
            f"{sorted(PROMPT_VARIANTS)}"
        )
    get_prompt_variant(batch["prompt_variant"])  # raises ValueError if unknown


def main(batch: dict) -> None:
    simulation = build_simulation(batch)

    start = time.perf_counter()
    simulation.run(batch["n_ticks"])
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")

    base_dir = batch.get("base_dir", f"results/scratch/{batch['n_technical']}")
    os.makedirs(base_dir, exist_ok=True)

    with open(f"{base_dir}/{batch['index']}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "closing_price"])
        for value in simulation.stats.closing_prices:
            writer.writerow([value.timestamp, value.price])

    activity_path = f"{base_dir}/{batch['index']}_technical_agent_activity.csv"
    with open(activity_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "n_active"])
        for tick in sorted(simulation.stats.technical_agent_activity):
            writer.writerow([tick, simulation.stats.technical_agent_activity[tick]])

    # Every tick is written, including ticks with no trades (volume 0)
    volume_path = f"{base_dir}/{batch['index']}_trading_volume.csv"
    with open(volume_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "volume"])
        for tick in range(batch["n_ticks"]):
            writer.writerow([tick, simulation.stats.trading_volume.get(tick, 0)])

    # LLM calls with no usable answer (also counted as ABSTAIN in the decisions table)
    if batch["n_llm_fundamental"] > 0:
        failures_path = f"{base_dir}/{batch['index']}_llm_failures.csv"
        with open(failures_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tick", "failures"])
            for tick in range(batch["n_ticks"]):
                writer.writerow([tick, simulation.stats.llm_failures.get(tick, 0)])

    buy_path = f"{base_dir}/{batch['index']}_mao_buy_signals.csv"
    with open(buy_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "short", "long"])
        for (short, long), ticks in simulation.stats.mao_buy_signals.items():
            for tick in ticks:
                writer.writerow([tick, short, long])

    sell_path = f"{base_dir}/{batch['index']}_mao_sell_signals.csv"
    with open(sell_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "short", "long"])
        for (short, long), ticks in simulation.stats.mao_sell_signals.items():
            for tick in ticks:
                writer.writerow([tick, short, long])

    # Per-run decision summary (markdown)
    decisions_md_title = (
        f"Run {batch['index']} decisions "
        f"(n_technical={batch['n_technical']}, "
        f"n_fundamental={batch['n_fundamental']}, "
        f"n_llm_fundamental={batch['n_llm_fundamental']}, "
        f"n_ticks={batch['n_ticks']})"
    )
    with open(f"{base_dir}/{batch['index']}_decisions.md", "w") as f:
        f.write(simulation.stats.decision_summary_markdown(title=decisions_md_title))


# A crashed run (e.g. the LLM server dropped out) is restarted from scratch, up to this
# many attempts in total. After that it is abandoned so the remaining runs can carry on;
# the batch summary then reports it as missing.
MAX_RUN_ATTEMPTS = 3


def run_with_retries(batch: dict) -> None:
    base_dir = batch.get("base_dir", f"results/scratch/{batch['n_technical']}")
    csv_path = f"{base_dir}/{batch['index']}.csv"
    decisions_md_path = f"{base_dir}/{batch['index']}_decisions.md"
    run_label = (
        f"group_size={batch['n_technical']}, iteration {batch['index']}/{batch['n_runs']}"
    )
    if os.path.exists(csv_path) and os.path.exists(decisions_md_path):
        print(f"Skipping {run_label} (already exists)")
        return
    print(f"Running {run_label}")
    for attempt in range(1, MAX_RUN_ATTEMPTS + 1):
        try:
            main(batch)
            return
        except Exception as e:
            print(f"Run crashed ({run_label}, attempt {attempt}/{MAX_RUN_ATTEMPTS}): {e}")
            traceback.print_exc()
    print(f"Giving up on {run_label} after {MAX_RUN_ATTEMPTS} attempts")


# What `python app.py` runs. Each dict is one batch of `n_runs` simulations; its
# settings are saved next to the results as config.json, so past experiments can be
# re-run by copying their config.json back in here.
#
# The default is a quick rule-based run (no LLM, so no Ollama, GPU or API key needed):
# the Phase 3 ABM-only baseline population, run for 5,000 ticks.
#
# For LLM runs, set "n_llm_fundamental" > 0 and add:
#   "llm_client_type": "ollama" | "gemini" | "unsloth_lora",
#   "llm_model": "<model name>",
#   "prompt_variant": one of simulation/agents/llm_prompts.py's PROMPT_VARIANTS
#                     (required: there is no default).
BATCHES = [
    {
        "n_runs": 2,
        "n_ticks": 5_000,
        "n_fundamental": 100,
        "n_llm_fundamental": 0,
        "n_technical": 150,
        "technical_windows": [
            {"short": 200, "long": 400},
            {"short": 100, "long": 200},
        ],
        "base_dir": "results/scratch/quick_run",
    },
]


if __name__ == "__main__":
    # Library code logs problems (e.g. LLM retries) through `logging`; show warnings
    # and above with a timestamp. Progress messages are plain prints.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for batch in BATCHES:
        validate_batch(batch)

    expanded = [
        {**batch, "index": i} for batch in BATCHES for i in range(batch["n_runs"])
    ]
    total = len(expanded)
    completed = 0
    num_workers = 1
    print(f"Starting simulations with {num_workers} workers")
    try:
        with Pool(processes=num_workers) as pool:
            for _ in pool.imap_unordered(run_with_retries, expanded):
                completed += 1
                pct = completed / total * 100
                bar_len = 40
                filled = int(bar_len * completed // total)
                bar = "█" * filled + "░" * (bar_len - filled)
                sys.stdout.write(
                    f"\r|{bar}| {pct:5.1f}%  ({completed}/{total} batches)"
                )
                sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting cleanly.")
        sys.exit(130)
    print()

    for batch in BATCHES:
        base_dir = batch.get("base_dir", f"results/scratch/{batch['n_technical']}")
        config_path = f"{base_dir}/config.json"
        with open(config_path, "w") as f:
            json.dump({k: v for k, v in batch.items() if k != "index"}, f, indent=2)

        # Aggregate per-run decision markdown files into a single batch summary.
        aggregated: dict[str, dict[str, int]] = defaultdict(
            lambda: {a: 0 for a in DECISION_ACTIONS}
        )
        runs_found = 0
        for i in range(batch["n_runs"]):
            run_md = f"{base_dir}/{i}_decisions.md"
            if not os.path.exists(run_md):
                print(f"Warning: {run_md} missing; skipping in aggregation")
                continue
            runs_found += 1
            run_counts = parse_decision_counts_markdown(run_md)
            for agent_class, bucket in run_counts.items():
                for action, count in bucket.items():
                    aggregated[agent_class][action] += count

        aggregated_title = (
            f"Aggregated decisions across {runs_found}/{batch['n_runs']} runs "
            f"(n_technical={batch['n_technical']}, "
            f"n_fundamental={batch['n_fundamental']}, "
            f"n_llm_fundamental={batch['n_llm_fundamental']}, "
            f"n_ticks={batch['n_ticks']})"
        )
        aggregated_md = render_decision_counts_markdown(
            dict(aggregated), title=aggregated_title
        )
        with open(f"{base_dir}/decisions_aggregated.md", "w") as f:
            f.write(aggregated_md)
