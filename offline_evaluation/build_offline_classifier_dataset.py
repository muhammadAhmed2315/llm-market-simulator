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
from typing import Any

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
    """
    Moving-average window pair for one technical-agent group.

    Each pair maps to a group of technical agents with the same short and long
    MAO windows, matching the way the baseline experiments split the population.
    """

    short: int
    long: int


@dataclass(frozen=True)
class StateLoggingConfig:
    """
    Configuration for both stages of the dataset build.

    The first group of fields controls the simulation that produces raw.csv.
    The balanced-sample fields control the smaller 500.csv created afterwards.
    Editing this object should be enough for normal offline-evaluation runs.
    """

    # Main run settings.
    run_id: int = 0
    seed_base: int = 42
    n_ticks: int = 1_000
    n_fundamental: int = 100
    n_technical: int = 150
    output: Path = PROJECT_ROOT / "classifier_datasets" / "lora_training" / "raw_1_000.csv"
    progress_every: int = 100

    # Fundamental-agent parameter draws. These mirror the baseline experiment setup.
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

    # `raw.csv` is usually imbalanced, so this creates the handier evaluation set.
    balanced_sample_size_per_action: int = 200
    balanced_sample_output_name: str = "val_1_000.csv"
    balanced_sample_seed_offset: int = 10_000


CONFIG = StateLoggingConfig()


def config_to_dict(config: StateLoggingConfig) -> dict[str, Any]:
    """
    Convert the run config into a JSON-friendly dictionary.

    The dataclass contains a few values that JSON cannot encode directly, mainly
    Path and Decimal instances. This keeps config.json readable while preserving
    the exact settings used for the run.
    """

    def jsonable(value: Any) -> Any:
        """
        Recursively convert values that the stdlib JSON encoder does not handle.

        Decimal values are written as strings so their displayed precision is not
        changed by a float conversion. Paths are written as plain path strings.
        """

        # Keep config.json readable instead of dumping Python reprs.
        if isinstance(value, Decimal):
            return str(value)
        if isinstance(value, Path):
            # Relative to the repo root, so the config stays valid if the repo moves.
            try:
                return str(value.relative_to(PROJECT_ROOT))
            except ValueError:
                return str(value)
        if isinstance(value, dict):
            return {key: jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [jsonable(item) for item in value]
        return value

    return jsonable(asdict(config))


def write_config(config: StateLoggingConfig) -> Path:
    """
    Write `<raw output name>.config.json` next to the raw output file (e.g.
    raw_1_000.config.json), so several datasets can share one directory.

    This is called before the simulation starts, so even a crashed run still
    leaves behind the settings it was started with. The path to the written file
    is returned for the final status message.
    """

    config_path = config.output.with_suffix(".config.json")
    with config_path.open("w") as f:
        json.dump(config_to_dict(config), f, indent=2)
        f.write("\n")
    return config_path


def create_balanced_sample_csv(config: StateLoggingConfig) -> Path:
    """
    Create the balanced evaluation CSV from the completed raw-state file.

    The raw file is grouped by correct_action, then a fixed number of rows is
    sampled from each group and shuffled into one output file. If any action has
    too few rows, the function raises an error rather than writing a misleading
    partial 500.csv.
    """

    output_path = config.output.parent / config.balanced_sample_output_name
    rows_by_action = {action: [] for action in CORRECT_ACTIONS}

    # Bucket the full raw dataset by the rule-based action label.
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
        # A smaller file named 500.csv would be easy to miss, so fail loudly.
        raise ValueError(
            f"Cannot create {output_path}: need {rows_per_action} rows for each "
            f"action, but found {shortage_text}"
        )

    # Use a separate deterministic seed so the sample is stable but independent.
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
    Thread-safe CSV writer used by the fundamental-agent logging hook.

    FundamentalAgent calls this object whenever it has a classifier state to log.
    Writes are guarded by a lock in case decide() runs in worker threads (as it does
    when LLM agents are present), and the file is flushed regularly enough to watch
    long runs progress.
    """

    def __init__(self, path: Path, run_id: int, progress_every: int):
        """
        Open the target CSV and prepare it for state rows.

        The run_id is not supplied by the agent, so the logger stores it and adds
        it to every row. progress_every controls the lightweight progress print;
        set it to 0 in the config to keep the run quiet.
        """

        self.path = path
        self.run_id = run_id
        self.progress_every = progress_every
        self.rows_written = 0
        self._lock = threading.Lock()
        self._file = path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDNAMES)
        self._writer.writeheader()

    def close(self) -> None:
        """
        Close the underlying CSV file.

        main() calls this in a finally block so the raw file is closed before the
        balanced sample step tries to read it back in.
        """

        self._file.close()

    def __call__(self, row: dict[str, str]) -> None:
        """
        Append one classifier-state row from an active fundamental agent.

        The row already contains the tick, market state, thresholds, and label.
        This method adds run_id, writes the row, flushes it, and optionally emits
        a progress message.
        """

        with self._lock:
            # decide() may run in worker threads, so writes need a lock.
            self._writer.writerow({"run_id": self.run_id, **row})
            self.rows_written += 1
            self._file.flush()
            if self.progress_every and self.rows_written % self.progress_every == 0:
                print(f"Logged {self.rows_written} classifier states...", flush=True)


def build_simulation(
    config: StateLoggingConfig,
    state_logger: StateCsvLogger,
) -> Simulation:
    """
    Build the baseline-style simulation used to collect classifier states.

    The function seeds Python and NumPy, configures the same news process used by
    the simulator, adds fundamental agents with the logger attached, and adds the
    technical agents needed to keep the order book dynamics realistic. It returns
    the configured Simulation without running it.
    """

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

    # These are the agents whose classifier states are logged.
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

    # Split technical agents evenly across the moving-average window groups.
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
    Run the full offline dataset build.

    This creates the output directory, writes the run config, runs the simulation
    to produce the raw states file, closes the logger, builds the balanced sample,
    and prints a short summary of what was written.

    The committed datasets back the dissertation's results, so the build refuses
    to replace existing output files unless `overwrite` is True.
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
    # Write this before the run so a crashed run still leaves its settings behind.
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
        # `state_logger` is called from FundamentalAgent.decide().
        simulation = build_simulation(
            config=config,
            state_logger=logger,
        )
        start = time.perf_counter()
        simulation.run(config.n_ticks)
        elapsed = time.perf_counter() - start
    finally:
        logger.close()

    # Build the smaller balanced file once raw.csv is complete and closed.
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
