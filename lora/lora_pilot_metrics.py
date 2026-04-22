from __future__ import annotations

import csv
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results" / "Phase 3"
OUT_CSV = ROOT / "analysis" / "lora_pilot_metrics.csv"
OUT_MD = ROOT / "analysis" / "lora_pilot_metrics.md"

sys.path.insert(0, str(ROOT))

from simulation.simulation_stats import parse_decision_counts_markdown


CONFIGS = {
    "abm-only, Experiment 1": RESULTS_ROOT / "Experiment 1" / "abm-only",
    "llama3.2:3b, Experiment 1": RESULTS_ROOT / "Experiment 1" / "llama3.2:3b",
    "LoRA llama3.2:3b, Experiment 1": RESULTS_ROOT
    / "LoRA Pilot"
    / "live"
    / "llama3.2-3b-exp1-rule-sft-1epoch",
    "qwen3:8b, Experiment 1": RESULTS_ROOT / "Experiment 1" / "qwen3:8b",
    "LoRA qwen3:8b, Experiment 1": RESULTS_ROOT
    / "LoRA Pilot"
    / "live"
    / "qwen3-8b-exp1-rule-sft-1epoch",
}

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


@dataclass(frozen=True)
class RunMetrics:
    configuration: str
    run: int
    market_buy: int
    limit_buy: int
    market_sell: int
    limit_sell: int
    abstain: int
    active_orders: int
    sell_share: float
    market_order_share: float
    changed_ticks: float
    max_flat_stretch: int


def parse_prices(path: Path) -> list[float]:
    prices: list[float] = []
    last_price: float | None = None
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            value = row["closing_price"].strip().removeprefix("$")
            if not value:
                if last_price is not None:
                    prices.append(last_price)
                continue
            last_price = float(value)
            prices.append(last_price)
    return prices


def changed_tick_share(prices: list[float]) -> float:
    if len(prices) < 2:
        return 0.0
    changed = sum(1 for previous, price in zip(prices, prices[1:]) if price != previous)
    return changed / (len(prices) - 1)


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


def fundamental_counts(counts: dict[str, dict[str, int]]) -> dict[str, int]:
    if "LLMFundamentalAgent" in counts:
        return counts["LLMFundamentalAgent"]
    if "FundamentalAgent" in counts:
        return counts["FundamentalAgent"]
    raise KeyError("No fundamental-agent decision row found")


def collect_config_metrics(configuration: str, run_dir: Path) -> list[RunMetrics]:
    rows: list[RunMetrics] = []
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    for decisions_path in sorted(run_dir.glob("*_decisions.md")):
        run = int(decisions_path.stem.split("_")[0])
        price_path = run_dir / f"{run}.csv"
        if not price_path.exists():
            raise FileNotFoundError(price_path)

        counts = fundamental_counts(parse_decision_counts_markdown(str(decisions_path)))
        market_buy = counts["MARKET_BUY"]
        limit_buy = counts["LIMIT_BUY"]
        market_sell = counts["MARKET_SELL"]
        limit_sell = counts["LIMIT_SELL"]
        abstain = counts["ABSTAIN"]
        active_orders = market_buy + limit_buy + market_sell + limit_sell
        market_orders = market_buy + market_sell
        sell_orders = market_sell + limit_sell
        prices = parse_prices(price_path)

        rows.append(
            RunMetrics(
                configuration=configuration,
                run=run,
                market_buy=market_buy,
                limit_buy=limit_buy,
                market_sell=market_sell,
                limit_sell=limit_sell,
                abstain=abstain,
                active_orders=active_orders,
                sell_share=sell_orders / active_orders if active_orders else 0.0,
                market_order_share=market_orders / active_orders if active_orders else 0.0,
                changed_ticks=changed_tick_share(prices),
                max_flat_stretch=longest_flat_stretch(prices),
            )
        )

    if len(rows) != 5:
        raise ValueError(f"{configuration}: expected 5 runs, found {len(rows)}")
    return rows


def passes_gate(row: RunMetrics, gate: dict[str, float | int]) -> bool:
    return (
        row.active_orders >= gate["active_orders"]
        and row.market_order_share >= gate["market_order_share"]
        and row.changed_ticks >= gate["changed_ticks"]
        and row.max_flat_stretch <= gate["max_flat_stretch"]
    )


def mean_sd(values: list[float | int]) -> str:
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.2f} +/- {sd:.2f}"


def aggregate(rows: list[RunMetrics]) -> dict[str, float]:
    active_orders = sum(row.active_orders for row in rows)
    sell_orders = sum(row.market_sell + row.limit_sell for row in rows)
    market_orders = sum(row.market_buy + row.market_sell for row in rows)
    return {
        "active_total": active_orders,
        "active_mean": active_orders / len(rows),
        "sell_share": sell_orders / active_orders if active_orders else 0.0,
        "market_order_share": market_orders / active_orders if active_orders else 0.0,
        "changed_ticks_mean": statistics.fmean(row.changed_ticks for row in rows),
        "max_flat_mean": statistics.fmean(row.max_flat_stretch for row in rows),
        "active_mean_sd": statistics.stdev(row.active_orders for row in rows),
        "sell_share_sd": statistics.stdev(row.sell_share for row in rows),
        "market_order_share_sd": statistics.stdev(row.market_order_share for row in rows),
        "changed_ticks_sd": statistics.stdev(row.changed_ticks for row in rows),
        "max_flat_sd": statistics.stdev(row.max_flat_stretch for row in rows),
    }


def write_csv(rows: list[RunMetrics]) -> None:
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "configuration",
                "run",
                "market_buy",
                "limit_buy",
                "market_sell",
                "limit_sell",
                "abstain",
                "active_orders",
                "sell_share",
                "market_order_share",
                "changed_ticks",
                "max_flat_stretch",
                *[f"passes_{gate}" for gate in GATES],
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "configuration": row.configuration,
                    "run": row.run,
                    "market_buy": row.market_buy,
                    "limit_buy": row.limit_buy,
                    "market_sell": row.market_sell,
                    "limit_sell": row.limit_sell,
                    "abstain": row.abstain,
                    "active_orders": row.active_orders,
                    "sell_share": f"{row.sell_share:.6f}",
                    "market_order_share": f"{row.market_order_share:.6f}",
                    "changed_ticks": f"{row.changed_ticks:.6f}",
                    "max_flat_stretch": row.max_flat_stretch,
                    **{f"passes_{gate}": passes_gate(row, thresholds) for gate, thresholds in GATES.items()},
                }
            )


def write_markdown(grouped: dict[str, list[RunMetrics]]) -> None:
    lines = [
        "# LoRA Pilot Live Metrics",
        "",
        "This report compares the two LoRA-remediated Experiment 1 models with their original live-market behaviour and the `abm-only` smoke-test control.",
        "",
        "## Live Smoke-Test Summary",
        "",
        "| Configuration | Active orders/run | Sell share | Market-order share | Changed ticks | Max flat stretch | 1x | 2x | 3x | 4x |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for configuration, rows in grouped.items():
        summary = aggregate(rows)
        lines.append(
            f"| {configuration} | {summary['active_mean']:,.1f} | {summary['sell_share']:.1%} | "
            f"{summary['market_order_share']:.1%} | {summary['changed_ticks_mean']:.1%} | "
            f"{summary['max_flat_mean']:.1f} | "
            f"{sum(passes_gate(row, GATES['1x']) for row in rows)}/5 | "
            f"{sum(passes_gate(row, GATES['2x']) for row in rows)}/5 | "
            f"{sum(passes_gate(row, GATES['3x']) for row in rows)}/5 | "
            f"{sum(passes_gate(row, GATES['4x']) for row in rows)}/5 |"
        )

    lines.extend(
        [
            "",
            "## Per-Run LoRA Metrics",
            "",
            "| Configuration | Run | Active orders | Sell share | Market-order share | Changed ticks | Max flat stretch | 1x | 2x | 3x | 4x |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for configuration, rows in grouped.items():
        if not configuration.startswith("LoRA"):
            continue
        for row in rows:
            lines.append(
                f"| {configuration} | {row.run} | {row.active_orders:,} | {row.sell_share:.1%} | "
                f"{row.market_order_share:.1%} | {row.changed_ticks:.1%} | {row.max_flat_stretch} | "
                f"{'yes' if passes_gate(row, GATES['1x']) else 'no'} | "
                f"{'yes' if passes_gate(row, GATES['2x']) else 'no'} | "
                f"{'yes' if passes_gate(row, GATES['3x']) else 'no'} | "
                f"{'yes' if passes_gate(row, GATES['4x']) else 'no'} |"
            )

    lines.extend(
        [
            "",
            "## LoRA Aggregate Decision Counts",
            "",
            "| Configuration | MARKET_BUY | LIMIT_BUY | MARKET_SELL | LIMIT_SELL | ABSTAIN | Active orders |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for configuration, rows in grouped.items():
        if not configuration.startswith("LoRA"):
            continue
        market_buy = sum(row.market_buy for row in rows)
        limit_buy = sum(row.limit_buy for row in rows)
        market_sell = sum(row.market_sell for row in rows)
        limit_sell = sum(row.limit_sell for row in rows)
        abstain = sum(row.abstain for row in rows)
        active_orders = market_buy + limit_buy + market_sell + limit_sell
        lines.append(
            f"| {configuration} | {market_buy:,} | {limit_buy:,} | {market_sell:,} | "
            f"{limit_sell:,} | {abstain:,} | {active_orders:,} |"
        )

    lines.extend(
        [
            "",
            "## Mean +/- SD for LoRA Runs",
            "",
            "| Configuration | Active orders | Sell share | Market-order share | Changed ticks | Max flat stretch |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for configuration, rows in grouped.items():
        if not configuration.startswith("LoRA"):
            continue
        lines.append(
            f"| {configuration} | {mean_sd([row.active_orders for row in rows])} | "
            f"{mean_sd([row.sell_share * 100 for row in rows])}% | "
            f"{mean_sd([row.market_order_share * 100 for row in rows])}% | "
            f"{mean_sd([row.changed_ticks * 100 for row in rows])}% | "
            f"{mean_sd([row.max_flat_stretch for row in rows])} ticks |"
        )

    lines.append("")
    OUT_MD.write_text("\n".join(lines))


def main() -> None:
    grouped = {
        configuration: collect_config_metrics(configuration, path)
        for configuration, path in CONFIGS.items()
    }
    all_rows = [row for rows in grouped.values() for row in rows]
    write_csv(all_rows)
    write_markdown(grouped)
    print(f"Wrote {OUT_CSV.relative_to(ROOT)}")
    print(f"Wrote {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
