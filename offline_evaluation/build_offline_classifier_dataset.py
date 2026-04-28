"""
Build the offline classifier dataset from rule-based fundamental-agent states.

The script runs one baseline-style simulation, logs each active fundamental
agent's classifier inputs (current_estimate, best_ask, best_bid, x_market and
the derived market_buy / market_sell thresholds) to `CONFIG.output`, writes the
run settings next to it as `<output name>.config.json`, and then creates a
balanced sample with `balanced_sample_size_per_action` random examples of each
of the five action labels. The committed datasets were built this way:
test_panel/raw.csv -> 500.csv (100 per action) and lora_training/raw_1_000.csv
-> val_1_000.csv (200 per action). The rule-based step-4 outcome is
treated as ground truth, so the resulting panel can be used for offline
prompt-variant evaluation and for the LoRA SFT pipeline without any further
order-book interaction.
"""

import argparse
import csv
import json
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

# Let the script run both as `python offline_evaluation/...` and from inside `offline_evaluation/`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from simulation.agents.fundamental_agent import FundamentalAgent
from simulation.agents.technical_agent import TechnicalAgent
from simulation.simulation import NewsConfig, Simulation

CORRECT_ACTIONS = [
    "MARKET_BUY",
    "LIMIT_BUY",
    "ABSTAIN",
    "LIMIT_SELL",
    "MARKET_SELL",
]

FIELDNAMES = [
    "run_id",
    "tick",
    "agent_id",
    "current_estimate",
    "best_ask",
    "best_bid",
    "x_market",
    "market_buy_threshold",
    "market_sell_threshold",
    "correct_action",
]


@dataclass(frozen=True)
class TechnicalWindow:
    """Moving-average window pair (short, long) for a group of technical agents."""

    short: int
    long: int


@dataclass(frozen=True)
class StateLoggingConfig:
    """
    Configuration for both stages of the dataset build.

    The first group of fields controls the simulation that produces the raw output CSV.
    The balanced-sample fields control the smaller balanced CSV created afterwards.
    Editing this object should be enough for normal dataset-build runs.
    """

    # Main run settings.
    run_id: int = 0
    seed_base: int = 42
    n_ticks: int = 1_000
    n_fundamental: int = 100
    n_technical: int = 150
    output: Path = (
        PROJECT_ROOT / "classifier_datasets" / "lora_training" / "raw_1_000.csv"
    )
    progress_every: int = 100

    # Fundamental-agent parameter bounds (matching the baseline experiment).
    fundamental_p_active: Decimal = Decimal("0.15")
    initial_p_f_min: float = 20.0
    initial_p_f_max: float = 25.0
    sigma_delta_p_f: float = 0.2
    x_opinion_min: float = 0.01
    x_opinion_max: float = 0.1
    x_market_min: float = 0.005
    x_market_max: float = 0.25
    lambda_limit: float = 3

    # Technical agents are included so the order book evolves as it does in Experiment 1.
    technical_windows: tuple[TechnicalWindow, ...] = (
        TechnicalWindow(short=200, long=400),
        TechnicalWindow(short=100, long=200),
    )
    technical_gamma: float = 0.01
    technical_max_t_wait: int = 50

    # Balanced sample drawn from the raw output (which is imbalanced across actions).
    balanced_sample_size_per_action: int = 200
    balanced_sample_output_name: str = "val_1_000.csv"
    balanced_sample_seed_offset: int = 10_000


CONFIG = StateLoggingConfig()


def write_config(config: StateLoggingConfig) -> Path:
    """
    Write `<output>.config.json` next to the raw output file and return its path.

    Called before the simulation starts so an interrupted run still records its settings.
    """

    def jsonable(value: object) -> str:
        """Serialise Decimals as strings (preserving precision) and repo Paths as relative."""
        if isinstance(value, Decimal):
            return str(value)
        if isinstance(value, Path):
            try:
                return str(value.relative_to(PROJECT_ROOT))
            except ValueError:
                return str(value)
        raise TypeError(f"Cannot write {type(value).__name__} to config.json")

    config_path = config.output.with_suffix(".config.json")
    with config_path.open("w") as f:
        json.dump(asdict(config), f, indent=2, default=jsonable)
        f.write("\n")
    return config_path


def create_balanced_sample_csv(config: StateLoggingConfig) -> Path:
    """
    Sample an equal number of rows per action from `config.output` into a shuffled CSV.

    Raises ValueError if any action has fewer than `balanced_sample_size_per_action` rows.
    """

    output_path = config.output.parent / config.balanced_sample_output_name
    rows_by_action = {action: [] for action in CORRECT_ACTIONS}

    with config.output.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{config.output} does not contain a CSV header")
        if "correct_action" not in reader.fieldnames:
            raise ValueError(
                f"{config.output} does not contain a correct_action column"
            )

        for row in reader:
            action = row["correct_action"]
            if action in rows_by_action:
                rows_by_action[action].append(row)

    rows_per_action = config.balanced_sample_size_per_action
    shortages = {
        action: len(rows)
        for action, rows in rows_by_action.items()
        if len(rows) < rows_per_action
    }
    if shortages:
        shortage_text = ", ".join(
            f"{action}={count}" for action, count in shortages.items()
        )
        raise ValueError(
            f"Cannot create {output_path}: need {rows_per_action} rows for each "
            f"action, but found {shortage_text}"
        )

    # Independent deterministic seed so sampling is reproducible without touching the simulation RNG.
    sampler = random.Random(
        config.seed_base + config.run_id + config.balanced_sample_seed_offset
    )
    balanced_rows = []
    for action in CORRECT_ACTIONS:
        balanced_rows.extend(sampler.sample(rows_by_action[action], rows_per_action))
    sampler.shuffle(balanced_rows)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(balanced_rows)

    return output_path


class StateCsvLogger:
    """
    Thread-safe CSV writer passed as `FundamentalAgent`'s state-logging hook.

    Flushes every row so progress can be monitored during long runs.
    """

    def __init__(self, path: Path, run_id: int, progress_every: int):
        """Open `path`, write the CSV header, and print progress every `progress_every` rows (0 disables)."""
        self.path = path
        self.run_id = run_id
        self.progress_every = progress_every
        self.rows_written = 0
        self._lock = threading.Lock()
        self._file = path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDNAMES)
        self._writer.writeheader()

    def close(self) -> None:
        self._file.close()

    def __call__(self, row: dict[str, str]) -> None:
        with self._lock:
            self._writer.writerow({"run_id": self.run_id, **row})
            self.rows_written += 1
            self._file.flush()
            if self.progress_every and self.rows_written % self.progress_every == 0:
                print(f"Logged {self.rows_written} classifier states...", flush=True)


def build_simulation(
    config: StateLoggingConfig,
    state_logger: StateCsvLogger,
) -> Simulation:
    """Seed RNGs and construct the simulation with `state_logger` attached to fundamental agents."""

    # Match the main simulator's convention: run_id shifts the base seed.
    random.seed(config.seed_base + config.run_id)
    np.random.seed(config.seed_base + config.run_id)

    simulation = Simulation()
    # News is sampled by the simulation up front, so seeding above fixes the timeline.
    simulation.configure_news(
        NewsConfig(
            event_generator=lambda: random.gauss(
                mu=settings.MU_NEWS, sigma=settings.SIGMA_NEWS
            ),
            timing_generator=lambda: np.random.poisson(lam=settings.LAMBDA_NEWS),
        )
    )

    for _ in range(config.n_fundamental):
        simulation.add_agent(
            FundamentalAgent(
                p_active=config.fundamental_p_active,
                initial_p_f=Decimal(
                    random.uniform(config.initial_p_f_min, config.initial_p_f_max)
                ),
                sigma_delta_p_f=config.sigma_delta_p_f,
                x_opinion=Decimal(
                    random.uniform(config.x_opinion_min, config.x_opinion_max)
                ),
                x_market=Decimal(
                    random.uniform(config.x_market_min, config.x_market_max)
                ),
                lambda_limit=config.lambda_limit,
                state_logger=state_logger,
            )
        )

    n_per_group = config.n_technical // len(config.technical_windows)
    for window in config.technical_windows:
        for _ in range(n_per_group):
            simulation.add_agent(
                TechnicalAgent(
                    short_window=window.short,
                    long_window=window.long,
                    gamma=config.technical_gamma,
                    max_t_wait=config.technical_max_t_wait,
                )
            )

    return simulation


def main(config: StateLoggingConfig = CONFIG, overwrite: bool = False) -> None:
    """
    Run the simulation, log fundamental-agent states, and write the balanced sample CSV.

    Refuses to overwrite existing output files unless `overwrite` is True.
    """

    outputs = [
        config.output,
        config.output.with_suffix(".config.json"),
        config.output.parent / config.balanced_sample_output_name,
    ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {', '.join(existing)}. Change CONFIG.output and "
            "CONFIG.balanced_sample_output_name, or pass --overwrite."
        )

    config.output.parent.mkdir(parents=True, exist_ok=True)
    config_path = write_config(config)

    expected_states = int(
        config.n_ticks * config.n_fundamental * config.fundamental_p_active
    )
    print(
        "Starting Experiment 1-style rule-based state logging "
        f"(ticks={config.n_ticks}, n_fundamental={config.n_fundamental}, "
        f"expected logged states~{expected_states})",
        flush=True,
    )

    logger = StateCsvLogger(
        config.output, run_id=config.run_id, progress_every=config.progress_every
    )
    try:
        simulation = build_simulation(
            config=config,
            state_logger=logger,
        )
        start = time.perf_counter()
        simulation.run(config.n_ticks)
        elapsed = time.perf_counter() - start
    finally:
        logger.close()

    balanced_sample_path = create_balanced_sample_csv(config)

    print(f"Wrote classifier states to {config.output}")
    print(f"Wrote balanced sample to {balanced_sample_path}")
    print(f"Wrote run config to {config_path}")
    print(f"Logged {logger.rows_written} classifier states")
    print(f"Took {elapsed:.6f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing output files instead of stopping",
    )
    main(overwrite=parser.parse_args().overwrite)
