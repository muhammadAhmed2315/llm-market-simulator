import argparse
import csv
import json
import logging
import os
import random
import shutil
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
    base_seed = batch.get("seed", 42)
    random.seed(base_seed + batch["index"])
    np.random.seed(base_seed + batch["index"])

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
    Validate that any batch containing LLM agents specifies a known `prompt_variant`.

    There is deliberately no default: the variant determines which experiment a
    run belongs to, so it must be explicit in the batch and saved `config.json`.
    """
    if batch["n_llm_fundamental"] == 0:
        return
    if "prompt_variant" not in batch:
        raise ValueError(
            "Batch has LLM agents but no 'prompt_variant'. Set it to one of: "
            f"{sorted(PROMPT_VARIANTS)}"
        )
    get_prompt_variant(batch["prompt_variant"])


def main(batch: dict) -> None:
    simulation = build_simulation(batch)
    base_dir = batch.get("base_dir", f"results/scratch/{batch['n_technical']}")
    verbose = not is_quick_run_dir(base_dir)

    start = time.perf_counter()
    simulation.run(batch["n_ticks"], verbose=verbose)
    end = time.perf_counter()
    if verbose:
        print(f"Took {end - start:.6f} seconds")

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
    run_label = f"run {batch['index'] + 1}/{batch['n_runs']}"
    verbose = not is_quick_run_dir(base_dir)
    if os.path.exists(csv_path) and os.path.exists(decisions_md_path):
        if verbose:
            print(f"Skipping {run_label} (already exists)", flush=True)
        return
    print(f"Running simulation {batch['index'] + 1} of {batch['n_runs']}...", flush=True)
    for attempt in range(1, MAX_RUN_ATTEMPTS + 1):
        try:
            main(batch)
            return
        except Exception as e:
            print(f"Run crashed ({run_label}, attempt {attempt}/{MAX_RUN_ATTEMPTS}): {e}")
            traceback.print_exc()
    print(f"Giving up on {run_label} after {MAX_RUN_ATTEMPTS} attempts")


QUICK_RUN_DIR = "results/scratch/quick_run"


def is_quick_run_dir(base_dir: str) -> bool:
    """Return True if `base_dir` points to the default quick-run scratch directory."""
    return os.path.normpath(base_dir) == os.path.normpath(QUICK_RUN_DIR)


def prepare_batch_dir(batch: dict) -> None:
    """Clear the quick-run directory so the default run always executes fresh."""
    base_dir = batch.get("base_dir", f"results/scratch/{batch['n_technical']}")
    if is_quick_run_dir(base_dir) and os.path.exists(base_dir):
        shutil.rmtree(base_dir)


def _read_run_prices(csv_path: str) -> tuple[list[int], list[float], list[str]]:
    ticks: list[int] = []
    prices: list[float] = []
    raw_prices: list[str] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row["closing_price"].strip()
            if not raw:
                continue
            ticks.append(int(row["tick"]))
            prices.append(float(raw.lstrip("$")))
            raw_prices.append(raw)
    return ticks, prices, raw_prices


def _read_run_trades(volume_path: str) -> int:
    total = 0
    with open(volume_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += int(row["volume"])
    return total


def _read_signal_ticks(csv_path: str) -> list[int]:
    ticks: list[int] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row["tick"].strip()
            if raw:
                ticks.append(int(raw))
    return ticks


def save_price_chart(base_dir: str, n_runs: int, base_seed: int = 42) -> str | None:
    """Plot closing price per tick (one line per run) and save to `<base_dir>/price.png`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = False
    for i in range(n_runs):
        csv_path = f"{base_dir}/{i}.csv"
        if not os.path.exists(csv_path):
            continue
        ticks, prices, _ = _read_run_prices(csv_path)
        if not ticks:
            continue
        ax.plot(ticks, prices, label=f"Run {i + 1} (seed {base_seed + i})", linewidth=1.2)
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_xlabel("Tick")
    ax.set_ylabel("Closing price ($)")
    ax.set_title("Closing price per tick")
    ax.legend()
    fig.tight_layout()
    chart_path = f"{base_dir}/price.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def compute_log_returns(prices: list[float]) -> np.ndarray:
    """Compute tick-to-tick log returns from a sequence of closing prices."""
    arr = np.asarray(prices, dtype=float)
    if len(arr) < 2:
        return np.array([], dtype=float)
    return np.log(arr[1:] / arr[:-1])


def compute_excess_kurtosis(log_returns: np.ndarray) -> float | None:
    """Compute population excess kurtosis (matching analysis_scripts/phase2_figures.py)."""
    n = len(log_returns)
    if n < 2:
        return None
    mean = float(np.mean(log_returns))
    std = float(np.std(log_returns, ddof=0))
    if std == 0.0:
        return None
    kurtosis = float(np.sum(((log_returns - mean) / std) ** 4) / n)
    return kurtosis - 3.0


def save_returns_chart(base_dir: str, n_runs: int) -> str | None:
    """Plot pooled tick-to-tick log returns with a fitted normal curve to `<base_dir>/returns.png`."""
    all_returns: list[np.ndarray] = []
    for i in range(n_runs):
        csv_path = f"{base_dir}/{i}.csv"
        if not os.path.exists(csv_path):
            continue
        _, prices, _ = _read_run_prices(csv_path)
        returns = compute_log_returns(prices)
        if len(returns) > 0:
            all_returns.append(returns)

    if not all_returns:
        return None

    pooled = np.concatenate(all_returns)
    mu = float(np.mean(pooled))
    sigma = float(np.std(pooled, ddof=0))
    if sigma == 0.0:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts, _, _ = ax.hist(
        pooled,
        bins=80,
        density=True,
        alpha=0.65,
        color="steelblue",
        label="Log returns (pooled)",
    )
    ax.set_yscale("log")

    lo, hi = float(pooled.min()), float(pooled.max())
    x = np.linspace(lo, hi, 500)
    normal_pdf = (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )
    positive_counts = counts[counts > 0]
    y_floor = max(float(positive_counts.min()) * 0.5, 1e-2) if len(positive_counts) else 1e-2
    mask = normal_pdf >= y_floor
    ax.plot(x[mask], normal_pdf[mask], color="crimson", linewidth=1.6, label="Fitted normal")
    ax.set_ylim(bottom=y_floor)

    ax.set_xlabel("Tick-to-tick log return")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("Distribution of tick-to-tick log returns")
    ax.legend()
    fig.tight_layout()
    chart_path = f"{base_dir}/returns.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def save_price_mao_signals_charts(
    base_dir: str,
    n_runs: int,
    base_seed: int = 42,
    rolling_window: int = 50,
) -> list[str]:
    """
    Plot each run's rolling-mean closing price with MAO buy/sell signal markers
    to `<base_dir>/<i>_price_with_mao_signals.png` (matching
    `analysis_scripts/phase2_figures.py::plot_price_with_mao_signals`).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_paths: list[str] = []
    for i in range(n_runs):
        csv_path = f"{base_dir}/{i}.csv"
        if not os.path.exists(csv_path):
            continue
        ticks, prices, _ = _read_run_prices(csv_path)
        if not ticks:
            continue

        ticks_arr = np.asarray(ticks, dtype=float)
        prices_arr = np.asarray(prices, dtype=float)
        if len(prices_arr) >= rolling_window:
            rolling_avg = np.full(len(prices_arr), np.nan, dtype=float)
            cumsum = np.concatenate(([0.0], np.cumsum(prices_arr)))
            rolling_avg[rolling_window - 1 :] = (
                cumsum[rolling_window:] - cumsum[:-rolling_window]
            ) / rolling_window
            price_label = f"Price (MA-{rolling_window})"
        else:
            rolling_avg = prices_arr
            price_label = "Price"

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(
            ticks_arr,
            rolling_avg,
            color="darkred",
            linewidth=0.8,
            label=price_label,
        )

        buy_path = f"{base_dir}/{i}_mao_buy_signals.csv"
        if os.path.exists(buy_path):
            buy_ticks = np.asarray(_read_signal_ticks(buy_path), dtype=float)
            buy_prices = np.interp(buy_ticks, ticks_arr, rolling_avg)
            ax.scatter(
                buy_ticks,
                buy_prices,
                color="green",
                marker="^",
                s=30,
                alpha=0.7,
                zorder=4,
                label="MAO Buy Signal",
            )

        sell_path = f"{base_dir}/{i}_mao_sell_signals.csv"
        if os.path.exists(sell_path):
            sell_ticks = np.asarray(_read_signal_ticks(sell_path), dtype=float)
            sell_prices = np.interp(sell_ticks, ticks_arr, rolling_avg)
            ax.scatter(
                sell_ticks,
                sell_prices,
                color="red",
                marker="v",
                s=30,
                alpha=0.7,
                zorder=4,
                label="MAO Sell Signal",
            )

        ax.set_title(f"Price with MAO Signals — Run {i + 1} (seed {base_seed + i})")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Price ($)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("white")
        fig.set_facecolor("white")
        fig.tight_layout()

        chart_path = f"{base_dir}/{i}_price_with_mao_signals.png"
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)
        chart_paths.append(chart_path)

    return chart_paths


def format_batch_summary(
    batch: dict,
    base_dir: str,
    elapsed_seconds: float,
    chart_path: str | None,
    returns_chart_path: str | None = None,
    mao_chart_paths: list[str] | None = None,
) -> str:
    """Format a compact end-of-run summary (<= 8 lines for the default quick run)."""
    base_seed = batch.get("seed", 42)
    n_runs = batch["n_runs"]
    seeds = [str(base_seed + i) for i in range(n_runs)]
    seed_label = f"seed {seeds[0]}" if n_runs == 1 else f"seeds {', '.join(seeds)}"
    run_word = "run" if n_runs == 1 else "runs"

    lines = [
        "--- Run summary ---",
        (
            f"Agents: {batch['n_fundamental']} fundamental, "
            f"{batch['n_technical']} technical, {batch['n_llm_fundamental']} LLM | "
            f"{batch['n_ticks']:,} ticks x {n_runs} {run_word} ({seed_label})"
        ),
    ]

    kurtosis_parts: list[str] = []
    for i in range(n_runs):
        csv_path = f"{base_dir}/{i}.csv"
        vol_path = f"{base_dir}/{i}_trading_volume.csv"
        if not os.path.exists(csv_path):
            lines.append(f"Run {i + 1} (seed {base_seed + i}): missing")
            continue
        _, prices, raw_prices = _read_run_prices(csv_path)
        trades = _read_run_trades(vol_path) if os.path.exists(vol_path) else 0
        price_range = (
            f"{raw_prices[0]} -> {raw_prices[-1]}" if raw_prices else "n/a"
        )
        lines.append(
            f"Run {i + 1} (seed {base_seed + i}): {trades:,} trades, close {price_range}"
        )
        ek = compute_excess_kurtosis(compute_log_returns(prices))
        if ek is not None:
            kurtosis_parts.append(f"Run {i + 1} = {ek:.2f}")

    if kurtosis_parts:
        lines.append(f"Excess kurtosis: {', '.join(kurtosis_parts)}")
    lines.append(f"Elapsed: {elapsed_seconds:.1f}s")
    lines.append(f"Output: {base_dir.rstrip('/')}/")
    charts = [p for p in (chart_path, returns_chart_path) if p] + list(
        mao_chart_paths or []
    )
    if charts:
        label = "Chart: " if len(charts) == 1 else "Charts:"
        lines.append(f"{label} {', '.join(charts)}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the agent-based order-book market simulator. With no flags, runs the "
            "default quick rule-based simulation (2 runs x 15,000 ticks, no LLM required) "
            "and writes results and charts to results/scratch/quick_run/."
        )
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Number of independent simulation runs to execute (default: 2).",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Number of market ticks per simulation run (default: 15000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base random seed; run i uses seed + i (default: 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for running simulations (default: 1).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Directory to write output files into (default: results/scratch/quick_run).",
    )
    return parser


# What `python app.py` runs. Each dict is one batch of `n_runs` simulations; its
# settings are saved next to the results as config.json, so past experiments can be
# re-run by copying their config.json back in here.
#
# The default is a quick rule-based run (no LLM, so no Ollama, GPU or API key needed):
# the Phase 3 ABM-only baseline population, run for 15,000 ticks.
#
# For LLM runs, set "n_llm_fundamental" > 0 and add:
#   "llm_client_type": "ollama" | "gemini" | "unsloth_lora",
#   "llm_model": "<model name>",
#   "prompt_variant": one of simulation/agents/llm_prompts.py's PROMPT_VARIANTS
#                     (required: there is no default).
BATCHES = [
    {
        "n_runs": 2,
        "n_ticks": 15_000,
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
    args = build_arg_parser().parse_args()

    # Library code logs problems (e.g. LLM retries) through `logging`; show warnings
    # and above with a timestamp. Progress messages are plain prints.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    batches = [dict(batch) for batch in BATCHES]
    for batch in batches:
        if args.runs is not None:
            batch["n_runs"] = args.runs
        if args.ticks is not None:
            batch["n_ticks"] = args.ticks
        if args.seed is not None:
            batch["seed"] = args.seed
        if args.output is not None:
            batch["base_dir"] = args.output
        validate_batch(batch)
        prepare_batch_dir(batch)

    expanded = [
        {**batch, "index": i} for batch in batches for i in range(batch["n_runs"])
    ]
    total = len(expanded)
    sim_word = "simulation" if total == 1 else "simulations"
    num_workers = args.workers
    worker_word = "worker" if num_workers == 1 else "workers"
    print(
        f"Starting {total} {sim_word} with {num_workers} {worker_word}", flush=True
    )
    wall_start = time.perf_counter()
    try:
        with Pool(processes=num_workers) as pool:
            for _ in pool.imap_unordered(run_with_retries, expanded):
                pass
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting cleanly.")
        sys.exit(130)
    wall_elapsed = time.perf_counter() - wall_start

    for batch in batches:
        base_dir = batch.get("base_dir", f"results/scratch/{batch['n_technical']}")
        config_path = f"{base_dir}/config.json"
        with open(config_path, "w") as f:
            json.dump({k: v for k, v in batch.items() if k != "index"}, f, indent=2)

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

        chart_path = save_price_chart(
            base_dir, batch["n_runs"], base_seed=batch.get("seed", 42)
        )
        returns_chart_path = (
            save_returns_chart(base_dir, batch["n_runs"])
            if is_quick_run_dir(base_dir)
            else None
        )
        mao_chart_paths = (
            save_price_mao_signals_charts(
                base_dir, batch["n_runs"], base_seed=batch.get("seed", 42)
            )
            if is_quick_run_dir(base_dir)
            else []
        )
        print(
            format_batch_summary(
                batch,
                base_dir,
                wall_elapsed,
                chart_path,
                returns_chart_path,
                mao_chart_paths,
            )
        )
