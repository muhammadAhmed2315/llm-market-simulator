"""
Analyse LLMFundamentalAgent decision data across 4 experiments.
Compares average order-type proportions of SLM (local) models vs Gemini.
"""

import re
import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "results" / "phase3" / "live"

# Model folders under results/phase3/live/<folder>/ for each experiment.
EXPERIMENTS = {
    "Experiment 1": {
        "folder": "experiment1",
        "gemini": "gemini_3_1_flash_lite_preview",
        "slm": [
            "gemma4_e2b", "gemma4_e4b", "llama3_1_8b", "llama3_2_3b",
            "phi4_mini", "qwen2_5_7b", "qwen3_8b", "qwen3_5_4b", "qwen3_5_9b",
        ],
    },
    "Experiment 2": {
        "folder": "experiment2",
        "gemini": "gemini_3_1_flash_lite_preview",
        "slm": [
            "gemma4_e2b", "gemma4_e4b", "llama3_1_8b", "llama3_2_3b",
            "phi4_mini", "qwen2_5_7b", "qwen3_8b", "qwen3_5_4b", "qwen3_5_9b",
        ],
    },
    "Experiment 3": {
        "folder": "experiment3",
        "gemini": "gemini_3_1_flash_lite_preview",
        "slm": [
            "gemma4_e2b", "gemma4_e4b", "llama3_1_8b", "llama3_2_3b",
            "phi4_mini", "qwen2_5_7b", "qwen3_8b", "qwen3_5_4b", "qwen3_5_9b",
        ],
    },
    "Experiment 4": {
        "folder": "experiment4",
        "gemini": "gemini_3_1_flash_lite_preview",
        "slm": [
            "gemma4_e2b", "gemma4_e4b", "llama3_1_8b", "llama3_2_3b",
            "phi4_mini", "qwen2_5_7b", "qwen3_8b", "qwen3_5_4b", "qwen3_5_9b",
        ],
    },
}

ORDER_TYPES = ["MarketBuy", "LimitBuy", "MarketSell", "LimitSell"]


def parse_decisions(filepath: Path) -> dict[str, int] | None:
    """Parse an aggregated decisions markdown file.
    Returns dict with keys MarketBuy, LimitBuy, MarketSell, LimitSell, Abstain
    for the LLMFundamentalAgent row, or None if file missing / no LLM row.
    """
    if not filepath.exists():
        print(f"  WARNING: {filepath} not found")
        return None

    text = filepath.read_text()
    for line in text.splitlines():
        if "LLMFundamentalAgent" not in line:
            continue
        # Extract numbers from the table row
        nums = [int(x) for x in re.findall(r"\d+", line)]
        # Expected: MarketBuy, LimitBuy, MarketSell, LimitSell, Abstain, Total
        if len(nums) < 6:
            print(f"  WARNING: unexpected format in {filepath}")
            return None
        return {
            "MarketBuy": nums[0],
            "LimitBuy": nums[1],
            "MarketSell": nums[2],
            "LimitSell": nums[3],
            "Abstain": nums[4],
        }
    return None


def compute_proportions(counts: dict[str, int]) -> dict[str, float]:
    """Compute proportions of each order type out of total orders (excl. Abstain)."""
    total_orders = sum(counts[k] for k in ORDER_TYPES)
    if total_orders == 0:
        return {k: 0.0 for k in ORDER_TYPES}
    return {k: counts[k] / total_orders for k in ORDER_TYPES}


def gather_data():
    """Return structured data: {experiment: {"gemini": proportions, "slm_avg": proportions, "slm_individual": {model: proportions}}}"""
    data = {}
    for exp_name, exp_cfg in EXPERIMENTS.items():
        exp_dir = LIVE_DIR / exp_cfg["folder"]

        # Gemini
        gemini_path = exp_dir / exp_cfg["gemini"] / "decisions_aggregated.md"
        gemini_counts = parse_decisions(gemini_path)
        gemini_props = compute_proportions(gemini_counts) if gemini_counts else None

        # SLMs
        slm_props_list = []
        slm_individual = {}
        for model in exp_cfg["slm"]:
            path = exp_dir / model / "decisions_aggregated.md"
            counts = parse_decisions(path)
            if counts:
                props = compute_proportions(counts)
                slm_props_list.append(props)
                slm_individual[model] = props

        # Average SLM proportions
        if slm_props_list:
            slm_avg = {}
            for k in ORDER_TYPES:
                slm_avg[k] = np.mean([p[k] for p in slm_props_list])
        else:
            slm_avg = None

        data[exp_name] = {
            "gemini": gemini_props,
            "slm_avg": slm_avg,
            "slm_individual": slm_individual,
        }

    return data


def plot_4_order_types(data: dict):
    """Bar chart: 4 order types, SLM avg vs Gemini, one subplot per experiment."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), sharey=True)
    fig.suptitle(
        "Order Type Proportions: SLM Average vs Gemini 3.1 Flash Lite Preview",
        fontsize=14, fontweight="bold", y=1.02,
    )

    x = np.arange(len(ORDER_TYPES))
    bar_width = 0.35
    labels = ["Market\nBuy", "Limit\nBuy", "Market\nSell", "Limit\nSell"]

    for ax, exp_name in zip(axes, EXPERIMENTS.keys()):
        exp = data[exp_name]
        slm_vals = [exp["slm_avg"][k] * 100 for k in ORDER_TYPES]
        gem_vals = [exp["gemini"][k] * 100 for k in ORDER_TYPES]

        bars1 = ax.bar(x - bar_width / 2, slm_vals, bar_width, label="SLM Average", color="#5B9BD5", edgecolor="white")
        bars2 = ax.bar(x + bar_width / 2, gem_vals, bar_width, label="Gemini 3.1 Flash\nLite Preview", color="#ED7D31", edgecolor="white")

        # Value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                if h > 0.5:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%",
                            ha="center", va="bottom", fontsize=8)

        ax.set_title(exp_name, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Proportion of Orders (%)" if ax == axes[0] else "")
        ax.set_ylim(0, max(max(slm_vals), max(gem_vals)) * 1.15 + 2)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    out = LIVE_DIR / "decision_analysis_4_order_types.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


def plot_buy_vs_sell(data: dict):
    """Bar chart: Buy vs Sell, SLM avg vs Gemini, one subplot per experiment."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), sharey=True)
    fig.suptitle(
        "Buy vs Sell Proportions: SLM Average vs Gemini 3.1 Flash Lite Preview",
        fontsize=14, fontweight="bold", y=1.02,
    )

    x = np.arange(2)
    bar_width = 0.35
    labels = ["Buy", "Sell"]

    for ax, exp_name in zip(axes, EXPERIMENTS.keys()):
        exp = data[exp_name]

        slm_buy = (exp["slm_avg"]["MarketBuy"] + exp["slm_avg"]["LimitBuy"]) * 100
        slm_sell = (exp["slm_avg"]["MarketSell"] + exp["slm_avg"]["LimitSell"]) * 100
        gem_buy = (exp["gemini"]["MarketBuy"] + exp["gemini"]["LimitBuy"]) * 100
        gem_sell = (exp["gemini"]["MarketSell"] + exp["gemini"]["LimitSell"]) * 100

        bars1 = ax.bar(x - bar_width / 2, [slm_buy, slm_sell], bar_width, label="SLM Average", color="#5B9BD5", edgecolor="white")
        bars2 = ax.bar(x + bar_width / 2, [gem_buy, gem_sell], bar_width, label="Gemini 3.1 Flash\nLite Preview", color="#ED7D31", edgecolor="white")

        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                if h > 0.5:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}%",
                            ha="center", va="bottom", fontsize=10)

        ax.set_title(exp_name, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel("Proportion of Orders (%)" if ax == axes[0] else "")
        ax.set_ylim(0, max(slm_buy, slm_sell, gem_buy, gem_sell) * 1.15 + 2)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9, loc="upper right")

    fig.tight_layout()
    out = LIVE_DIR / "decision_analysis_buy_vs_sell.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


def print_summary(data: dict):
    """Print a text summary of the proportions."""
    for exp_name, exp in data.items():
        print(f"\n{'='*60}")
        print(f"  {exp_name}")
        print(f"{'='*60}")

        print(f"\n  Gemini 3.1 Flash Lite Preview:")
        for k in ORDER_TYPES:
            print(f"    {k:12s}: {exp['gemini'][k]*100:6.2f}%")
        buy = (exp['gemini']['MarketBuy'] + exp['gemini']['LimitBuy']) * 100
        sell = (exp['gemini']['MarketSell'] + exp['gemini']['LimitSell']) * 100
        print(f"    {'Buy':12s}: {buy:6.2f}%")
        print(f"    {'Sell':12s}: {sell:6.2f}%")

        print(f"\n  SLM Average (across {len(exp['slm_individual'])} models):")
        for k in ORDER_TYPES:
            print(f"    {k:12s}: {exp['slm_avg'][k]*100:6.2f}%")
        buy = (exp['slm_avg']['MarketBuy'] + exp['slm_avg']['LimitBuy']) * 100
        sell = (exp['slm_avg']['MarketSell'] + exp['slm_avg']['LimitSell']) * 100
        print(f"    {'Buy':12s}: {buy:6.2f}%")
        print(f"    {'Sell':12s}: {sell:6.2f}%")

        print(f"\n  Individual SLM models:")
        for model, props in sorted(exp["slm_individual"].items()):
            vals = " | ".join(f"{props[k]*100:5.1f}%" for k in ORDER_TYPES)
            print(f"    {model:20s}: {vals}")


if __name__ == "__main__":
    data = gather_data()
    print_summary(data)
    plot_4_order_types(data)
    plot_buy_vs_sell(data)
    print("\nDone.")
