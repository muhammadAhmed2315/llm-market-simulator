"""
Visualisations for the LoRA pilot runs.

Saves plots under `results/phase3/lora/figures/` using the same matplotlib style
as `analysis_scripts/phase2_figures.py`.

Data sources:
    - `results/phase3/lora/live/<model>/{0..4}.csv`: per-run closing prices from
      5 in-simulation runs of each LoRA-fine-tuned model.
    - `results/phase3/lora/live/<model>/{0..4}_decisions.md`: per-run
      `LLMFundamentalAgent` decision counts (parsed via
      `simulation.simulation_stats.parse_decision_counts_markdown`).
    - `results/phase3/lora/offline_eval/<model>.csv`: 500-row offline
      classification panel with `correct_action` and `predicted_action`.
    - `results/phase3/live/experiment1/<model>/`: Experiment 1 reference runs
      (base SLM, Gemini, and rule-based `abm_only`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.simulation_stats import (
    DECISION_ACTIONS,
    parse_decision_counts_markdown,
)

LORA_DIR = ROOT / "results" / "phase3" / "lora"
LIVE_DIR = LORA_DIR / "live"
OFFLINE_DIR = LORA_DIR / "offline_eval"
BASELINE_DIR = ROOT / "results" / "phase3" / "live" / "experiment1"
OUT_DIR = LORA_DIR / "figures"

LORA_MODELS: dict[str, dict[str, str]] = {
    "llama3_2_3b_exp1_rule_sft_1epoch": {
        "label": "Llama 3.2 3B + LoRA",
        "base": "llama3_2_3b",
        "base_label": "Llama 3.2 3B (base)",
    },
    "qwen3_8b_exp1_rule_sft_1epoch": {
        "label": "Qwen 3 8B + LoRA",
        "base": "qwen3_8b",
        "base_label": "Qwen 3 8B (base)",
    },
}

DECISION_COLOURS: dict[str, str] = {
    "MARKET_BUY": "#2ca02c",
    "LIMIT_BUY": "#98df8a",
    "MARKET_SELL": "#d62728",
    "LIMIT_SELL": "#ff9896",
    "ABSTAIN": "#bdbdbd",
}


def _ensure_out_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_prices(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )
    return df["closing_price"].to_numpy()


def collect_run_prices(run_dir: Path) -> list[tuple[int, np.ndarray]]:
    csv_files = sorted(
        [f for f in os.listdir(run_dir) if f.endswith(".csv") and f[:-4].isdigit()],
        key=lambda x: int(x[:-4]),
    )
    return [(int(f[:-4]), load_prices(run_dir / f)) for f in csv_files]


def aggregated_decisions(run_dir: Path) -> dict[str, int]:
    """
    Sum `LLMFundamentalAgent` decision counts across per-run markdown files.

    Falls back to `FundamentalAgent` if no LLM row is present (`abm_only`).
    """
    totals = {action: 0 for action in DECISION_ACTIONS}
    for md in sorted(run_dir.glob("*_decisions.md")):
        counts = parse_decision_counts_markdown(str(md))
        row = counts.get("LLMFundamentalAgent") or counts.get("FundamentalAgent")
        if row is None:
            continue
        for action, value in row.items():
            totals[action] += value
    return totals


def autocorrelation(series: np.ndarray, max_lag: int) -> np.ndarray:
    series = series - series.mean()
    var = np.dot(series, series)
    return np.array(
        [
            np.dot(series[lag:], series[: len(series) - lag]) / var
            for lag in range(max_lag + 1)
        ]
    )


def plot_run_trajectories(run_dir: Path, title: str, save_name: str) -> None:
    """Plot all `{n}.csv` closing-price trajectories in `run_dir` on one set of axes."""
    runs = collect_run_prices(run_dir)
    if not runs:
        print(f"No run CSVs in {run_dir}, skipping {save_name}")
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    cmap = plt.get_cmap("tab10")
    for i, (run_id, prices) in enumerate(runs):
        ax.plot(prices, color=cmap(i % 10), linewidth=0.8, label=f"Run {run_id}")

    ax.set_title(title)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Closing Price ($)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150)
    plt.show()
    plt.close(fig)


def plot_lora_vs_base_trajectories(model_key: str, save_name: str) -> None:
    """Plot base SLM (left) and LoRA-fine-tuned SLM (right) price trajectories side by side."""
    meta = LORA_MODELS[model_key]
    base_dir = BASELINE_DIR / meta["base"]
    lora_dir = LIVE_DIR / model_key

    base_runs = collect_run_prices(base_dir) if base_dir.exists() else []
    lora_runs = collect_run_prices(lora_dir)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
    cmap = plt.get_cmap("tab10")

    for ax, runs, title in (
        (axes[0], base_runs, meta["base_label"]),
        (axes[1], lora_runs, meta["label"]),
    ):
        if not runs:
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
        for i, (run_id, prices) in enumerate(runs):
            ax.plot(prices, color=cmap(i % 10), linewidth=0.8, label=f"Run {run_id}")
        ax.set_title(title)
        ax.set_xlabel("Timestep")
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("white")
        if runs:
            ax.legend(loc="upper right", fontsize=7, ncol=2)

    axes[0].set_ylabel("Closing Price ($)")
    fig.suptitle(f"Closing-price trajectories — {meta['base_label']} vs {meta['label']}")
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150)
    plt.show()
    plt.close(fig)


def plot_decision_mix_bars(save_name: str = "lora_decision_mix.png") -> None:
    """
    Plot stacked horizontal bars of decision-action shares across all 5 runs per model.

    Compares the LoRA models against same-prompt Experiment 1 baselines (base SLM,
    Gemini, and rule-based `abm_only`).
    """
    targets: list[tuple[str, Path]] = [
        ("abm-only (rule)", BASELINE_DIR / "abm_only"),
        ("Gemini 3.1 flash-lite", BASELINE_DIR / "gemini_3_1_flash_lite_preview"),
    ]
    for model_key, meta in LORA_MODELS.items():
        targets.append((meta["base_label"], BASELINE_DIR / meta["base"]))
        targets.append((meta["label"], LIVE_DIR / model_key))

    labels: list[str] = []
    shares: list[np.ndarray] = []
    for label, path in targets:
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping {label}")
            continue
        counts = aggregated_decisions(path)
        total = sum(counts.values())
        if total == 0:
            print(f"  WARNING: zero decisions for {label}")
            continue
        labels.append(label)
        shares.append(
            np.array([counts[action] / total for action in DECISION_ACTIONS])
        )

    if not labels:
        print("No decision data found.")
        return

    shares_arr = np.vstack(shares)
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(labels) + 2.0))
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for j, action in enumerate(DECISION_ACTIONS):
        segment = shares_arr[:, j]
        ax.barh(
            y,
            segment,
            left=left,
            color=DECISION_COLOURS[action],
            edgecolor="white",
            linewidth=0.6,
            label=action,
        )
        for i, value in enumerate(segment):
            if value > 0.04:
                ax.text(
                    left[i] + value / 2,
                    y[i],
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )
        left += segment

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of decisions")
    ax.set_title("LLMFundamentalAgent decision mix across LoRA Pilot and baselines")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=len(DECISION_ACTIONS),
        fontsize=8,
        frameon=False,
    )
    ax.set_facecolor("white")
    ax.grid(True, axis="x", alpha=0.3)
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_offline_confusion_matrix(model_key: str, save_name: str) -> None:
    """Plot a confusion-matrix heatmap of `correct_action` vs `predicted_action` on the offline panel."""
    csv_path = OFFLINE_DIR / f"{model_key}.csv"
    if not csv_path.exists():
        print(f"Offline CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    pred = df["predicted_action"].fillna("INVALID")
    cols = list(DECISION_ACTIONS) + ["INVALID"]

    matrix = pd.crosstab(df["correct_action"], pred).reindex(
        index=list(DECISION_ACTIONS), columns=cols, fill_value=0
    )
    accuracy = (df["predicted_action"] == df["correct_action"]).mean()

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(matrix.to_numpy(), cmap="Blues", aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(DECISION_ACTIONS)))
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_yticklabels(list(DECISION_ACTIONS))
    ax.set_xlabel("Predicted action")
    ax.set_ylabel("Correct action (rule label)")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix.iat[i, j])
            if value == 0:
                continue
            colour = "white" if value > matrix.to_numpy().max() / 2 else "black"
            ax.text(j, i, value, ha="center", va="center", color=colour, fontsize=9)

    label = LORA_MODELS.get(model_key, {}).get("label", model_key)
    ax.set_title(f"Offline confusion matrix — {label}\n(500-state panel, accuracy {accuracy:.1%})")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150)
    plt.show()
    plt.close(fig)


def plot_offline_recall_bars(save_name: str = "lora_offline_recall.png") -> None:
    """Plot grouped per-class recall bars across LoRA models on the offline panel."""
    per_class: dict[str, dict[str, float]] = {}
    for model_key in LORA_MODELS:
        csv_path = OFFLINE_DIR / f"{model_key}.csv"
        if not csv_path.exists():
            print(f"  WARNING: {csv_path} missing")
            continue
        df = pd.read_csv(csv_path)
        recalls: dict[str, float] = {}
        for action in DECISION_ACTIONS:
            mask = df["correct_action"] == action
            denom = int(mask.sum())
            recalls[action] = (
                ((df.loc[mask, "predicted_action"] == action).sum() / denom)
                if denom
                else 0.0
            )
        per_class[model_key] = recalls

    if not per_class:
        print("No offline CSVs found.")
        return

    x = np.arange(len(DECISION_ACTIONS))
    width = 0.8 / max(len(per_class), 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (model_key, recalls) in enumerate(per_class.items()):
        values = [recalls[a] for a in DECISION_ACTIONS]
        ax.bar(
            x + (i - (len(per_class) - 1) / 2) * width,
            values,
            width=width,
            label=LORA_MODELS[model_key]["label"],
        )
        for j, v in enumerate(values):
            ax.text(
                x[j] + (i - (len(per_class) - 1) / 2) * width,
                v + 0.01,
                f"{v:.0%}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(list(DECISION_ACTIONS), rotation=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall")
    ax.set_title("Offline per-class recall after LoRA (500-state E1 panel)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150)
    plt.show()
    plt.close(fig)


def plot_log_return_acf(run_path: Path, save_name: str, max_lag: int = 200) -> None:
    """Plot the ACF of log returns and absolute log returns for one run (as in Figure 8a of Mota Navarro & Larralde, 2017)."""
    prices = load_prices(run_path)
    if len(prices) < max_lag + 2:
        max_lag = max(10, len(prices) // 4)
    returns = np.log(prices[1:] / prices[:-1])

    lags = np.arange(2, max_lag + 1)
    acf_returns = autocorrelation(returns, max_lag=max_lag)[2:]
    acf_abs = autocorrelation(np.abs(returns), max_lag=max_lag)[2:]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lags, acf_returns, color="blue", linewidth=1.0, label="ACF of log returns")
    ax.plot(lags, acf_abs, color="red", linewidth=1.0, label="ACF of |log returns|")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_ylim(-0.2, 0.3)
    ax.set_title(f"Return ACF — {run_path.parent.name} / {run_path.name}")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150)
    plt.show()
    plt.close(fig)


def plot_log_return_pdf(run_path: Path, save_name: str) -> None:
    """Plot the semi-log PDF of log returns against a Gaussian reference (as in Figure 9a of Mota Navarro & Larralde, 2017)."""
    prices = load_prices(run_path)
    returns = np.log(prices[1:] / prices[:-1])
    returns = returns[np.isfinite(returns)]
    if returns.size == 0:
        print(f"No finite returns in {run_path}")
        return

    mu, sigma = returns.mean(), returns.std()
    lo, hi = returns.min(), returns.max()
    bins = np.linspace(lo, hi, 81)
    counts, edges = np.histogram(returns, bins=bins, density=True)
    centres = 0.5 * (edges[:-1] + edges[1:])
    mask = counts > 0

    x = np.linspace(lo, hi, 500)
    gaussian = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(
        centres[mask],
        counts[mask],
        color="red",
        linewidth=1.0,
        drawstyle="steps-mid",
        label="LoRA run",
    )
    ax.semilogy(x, gaussian, color="blue", linewidth=1.0, label="Gaussian (same μ, σ)")
    ax.set_xlabel("Log return")
    ax.set_ylabel("P(r)")
    ax.set_title(f"Log-return PDF — {run_path.parent.name} / {run_path.name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(OUT_DIR / save_name, dpi=150)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    _ensure_out_dir()

    for model_key, meta in LORA_MODELS.items():
        run_dir = LIVE_DIR / model_key
        plot_lora_vs_base_trajectories(
            model_key, save_name=f"lora_vs_base_{model_key}.png"
        )
        plot_offline_confusion_matrix(
            model_key, save_name=f"lora_confusion_{model_key}.png"
        )
        run0 = run_dir / "0.csv"
        if run0.exists():
            plot_log_return_acf(run0, save_name=f"lora_acf_{model_key}.png")

    plot_decision_mix_bars()
