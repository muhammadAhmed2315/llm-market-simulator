"""
Re-evaluate Phase 3 (model, run) live/dead classifications under stricter gates.

The original liveness gate used in the Phase 3 write-up requires a minimum
number of active orders, market-order share, changed-tick fraction, and a cap
on the longest flat stretch. This script re-derives those four metrics from
saved per-run output (`*_decisions.md` and `<run>.csv` under
`results/phase3/live/experiment[1-4]/<model>/`) and tests each run against gates
1×, 1.5×, 2×, 3×, and 4× the original thresholds. No new simulations are run;
the goal is purely to check how robust the live/dead labelling is to the choice
of cutoff.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results" / "phase3" / "live"
OUT_DIR = RESULTS_ROOT

sys.path.insert(0, str(ROOT))

from simulation.simulation_stats import parse_decision_counts_markdown

GATES = {
    "1x": {
        "active_orders": 1000,
        "market_order_share": 0.02,
        "changed_ticks": 0.10,
        "max_flat_stretch": 250,
    },
    "1.5x": {
        "active_orders": 1500,
        "market_order_share": 0.03,
        "changed_ticks": 0.15,
        "max_flat_stretch": 167,
    },
    "2x": {
        "active_orders": 2000,
        "market_order_share": 0.04,
        "changed_ticks": 0.20,
        "max_flat_stretch": 125,
    },
    "3x": {
        "active_orders": 3000,
        "market_order_share": 0.06,
        "changed_ticks": 0.30,
        "max_flat_stretch": 83,
    },
    "4x": {
        "active_orders": 4000,
        "market_order_share": 0.08,
        "changed_ticks": 0.40,
        "max_flat_stretch": 63,
    },
}

MODEL_ORDER = [
    "abm-only",
    "gemini-3.1-flash-lite-preview",
    "gemma4:e2b",
    "gemma4:e4b",
    "phi4-mini:3.8b",
    "llama3.2:3b",
    "llama3.1:8b",
    "qwen2.5:7b",
    "qwen3:8b",
    "qwen3.5:4b",
    "qwen3.5:9b",
]


@dataclass(frozen=True)
class RunMetrics:
    experiment: str
    model: str
    run: int
    active_orders: int
    market_order_share: float
    changed_ticks: float
    max_flat_stretch: int


# Model folder name -> model name shown in the tables.
DISPLAY_NAMES = {
    "abm_only": "abm-only",
    "gemini_3_1_flash_lite_preview": "gemini-3.1-flash-lite-preview",
    "gemma4_e2b": "gemma4:e2b",
    "gemma4_e4b": "gemma4:e4b",
    "phi4_mini": "phi4-mini:3.8b",
    "llama3_2_3b": "llama3.2:3b",
    "llama3_1_8b": "llama3.1:8b",
    "qwen2_5_7b": "qwen2.5:7b",
    "qwen3_8b": "qwen3:8b",
    "qwen3_5_4b": "qwen3.5:4b",
    "qwen3_5_9b": "qwen3.5:9b",
}


def display_model_name(folder: str) -> str:
    return DISPLAY_NAMES.get(folder, folder)


def sort_key(row: dict[str, str]) -> tuple[int, int]:
    experiment = row["experiment"]
    model = row["model"]
    try:
        experiment_index = int(experiment.replace("Experiment ", ""))
    except ValueError:
        experiment_index = 99
    try:
        model_index = MODEL_ORDER.index(model)
    except ValueError:
        model_index = 99
    return experiment_index, model_index


def parse_prices(path: Path) -> list[float]:
    prices: list[float] = []
    last_price: float | None = None
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            price = row["closing_price"].strip().removeprefix("$")
            if not price:
                if last_price is not None:
                    prices.append(last_price)
                continue
            last_price = float(price)
            prices.append(last_price)
    return prices


def longest_flat_stretch(prices: list[float]) -> int:
    if not prices:
        return 0

    longest = 1
    current = 1
    for previous, price in zip(prices, prices[1:]):
        if price == previous:
            current += 1
        else:
            longest = max(longest, current)
            current = 1
    return max(longest, current)


def changed_tick_share(prices: list[float]) -> float:
    if len(prices) < 2:
        return 0.0
    changes = sum(1 for previous, price in zip(prices, prices[1:]) if price != previous)
    return changes / (len(prices) - 1)


def fundamental_row(counts: dict[str, dict[str, int]]) -> dict[str, int]:
    if "LLMFundamentalAgent" in counts:
        return counts["LLMFundamentalAgent"]
    if "FundamentalAgent" in counts:
        return counts["FundamentalAgent"]
    raise KeyError("No fundamental-agent decision row found")


def collect_run_metrics() -> list[RunMetrics]:
    rows: list[RunMetrics] = []

    for experiment_dir in sorted(RESULTS_ROOT.glob("experiment[1-4]")):
        if not experiment_dir.is_dir():
            continue
        experiment = experiment_dir.name.replace("experiment", "Experiment ")

        for model_dir in sorted(p for p in experiment_dir.iterdir() if p.is_dir()):
            model = display_model_name(model_dir.name)
            for decisions_path in sorted(model_dir.glob("*_decisions.md")):
                run = int(decisions_path.stem.split("_")[0])
                price_path = model_dir / f"{run}.csv"
                if not price_path.exists():
                    raise FileNotFoundError(price_path)

                counts = fundamental_row(parse_decision_counts_markdown(str(decisions_path)))
                active_orders = (
                    counts["MARKET_BUY"]
                    + counts["LIMIT_BUY"]
                    + counts["MARKET_SELL"]
                    + counts["LIMIT_SELL"]
                )
                market_orders = counts["MARKET_BUY"] + counts["MARKET_SELL"]
                market_order_share = market_orders / active_orders if active_orders else 0.0

                prices = parse_prices(price_path)
                rows.append(
                    RunMetrics(
                        experiment=experiment,
                        model=model,
                        run=run,
                        active_orders=active_orders,
                        market_order_share=market_order_share,
                        changed_ticks=changed_tick_share(prices),
                        max_flat_stretch=longest_flat_stretch(prices),
                    )
                )

    return rows


def passes_gate(metrics: RunMetrics, gate: dict[str, float | int]) -> bool:
    return (
        metrics.active_orders >= gate["active_orders"]
        and metrics.market_order_share >= gate["market_order_share"]
        and metrics.changed_ticks >= gate["changed_ticks"]
        and metrics.max_flat_stretch <= gate["max_flat_stretch"]
    )


def write_per_run_metrics(rows: list[RunMetrics]) -> None:
    path = OUT_DIR / "liveness_gate_per_run_metrics.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "model",
                "run",
                "active_orders",
                "market_order_share",
                "changed_ticks",
                "max_flat_stretch",
            ],
        )
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r.experiment, MODEL_ORDER.index(r.model), r.run)):
            writer.writerow(
                {
                    "experiment": row.experiment,
                    "model": row.model,
                    "run": row.run,
                    "active_orders": row.active_orders,
                    "market_order_share": f"{row.market_order_share:.6f}",
                    "changed_ticks": f"{row.changed_ticks:.6f}",
                    "max_flat_stretch": row.max_flat_stretch,
                }
            )


def sensitivity_rows(rows: list[RunMetrics]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[RunMetrics]] = {}
    for row in rows:
        grouped.setdefault((row.experiment, row.model), []).append(row)

    output: list[dict[str, str]] = []
    for (experiment, model), runs in grouped.items():
        item = {"experiment": experiment, "model": model}
        for gate_name, gate in GATES.items():
            live_runs = sum(passes_gate(run, gate) for run in runs)
            item[gate_name] = f"{live_runs}/5"
        output.append(item)

    return sorted(output, key=sort_key)


def write_sensitivity_csv(rows: list[dict[str, str]]) -> None:
    path = OUT_DIR / "liveness_gate_sensitivity.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "model", *GATES.keys()])
        writer.writeheader()
        writer.writerows(rows)


def write_sensitivity_markdown(rows: list[dict[str, str]]) -> None:
    path = OUT_DIR / "liveness_gate_sensitivity.md"
    lines = [
        "# Liveness Gate Sensitivity",
        "",
        "The sensitivity gates apply one mechanical tightening multiplier to the four live-market liveness criteria. Active-order, market-order-share, and changed-tick requirements are multiplied by the gate factor; the maximum flat-stretch allowance is divided by the same factor and rounded to whole ticks.",
        "",
        "| Gate | Active orders | Market-order share | Changed ticks | Max flat stretch |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for gate_name, gate in GATES.items():
        lines.append(
            f"| {gate_name} | >= {gate['active_orders']:,} | >= {gate['market_order_share']:.0%} | >= {gate['changed_ticks']:.0%} | <= {gate['max_flat_stretch']} ticks |"
        )

    lines.extend(
        [
            "",
            "## Full Sensitivity Matrix",
            "",
            "| Experiment | Model | 1x | 1.5x | 2x | 3x | 4x |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['experiment']} | `{row['model']}` | {row['1x']} | {row['1.5x']} | {row['2x']} | {row['3x']} | {row['4x']} |"
        )

    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    metrics = collect_run_metrics()
    rows = sensitivity_rows(metrics)
    write_per_run_metrics(metrics)
    write_sensitivity_csv(rows)
    write_sensitivity_markdown(rows)

    non_zero = [
        row
        for row in rows
        if any(row[gate] != "0/5" for gate in GATES)
    ]
    print(f"Wrote {len(metrics)} per-run metrics and {len(rows)} configuration rows.")
    print("Non-zero sensitivity rows:")
    for row in non_zero:
        print(
            row["experiment"],
            row["model"],
            " ".join(f"{gate}={row[gate]}" for gate in GATES),
        )


if __name__ == "__main__":
    main()
