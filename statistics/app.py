import math
import os
import statistics

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_data(filepath: str = None) -> pd.DataFrame:
    """Load and preprocess the closing prices CSV file."""
    if filepath is None:
        filepath = os.path.join(
            os.path.dirname(__file__), "results", "closing_prices.csv"
        )

    df = pd.read_csv(filepath)
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )
    return df


def plot_all_closing_prices() -> None:
    folders = [i / 10 for i in range(3, 18)]
    stats_dir = os.path.dirname(__file__)

    for folder in folders:
        fig, axes = plt.subplots(10, 5, figsize=(20, 24), sharex=True)
        fig.suptitle(f"Closing Prices — λ = {folder}", fontsize=16, y=0.98)

        for i in range(50):
            ax = axes[i // 5, i % 5]
            df = load_data(os.path.join(stats_dir, f"{folder}/{i}.csv"))
            rolling_avg = df["closing_price"].rolling(window=50).mean()
            ax.plot(df["tick"], rolling_avg, color="darkred", linewidth=0.5)
            ax.set_title(f"Run {i}", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)

        fig.supxlabel("Time Step", fontsize=12)
        fig.supylabel("Price", fontsize=12)
        fig.tight_layout(rect=[0.02, 0.02, 1, 0.96])
        plt.show()


def plot_all_log_returns() -> None:
    folders = [i / 10 for i in range(3, 18)]
    stats_dir = os.path.dirname(__file__)

    for folder in folders:
        fig, axes = plt.subplots(10, 5, figsize=(20, 24), sharex=True)
        fig.suptitle(f"Log Returns — λ = {folder}", fontsize=16, y=0.98)

        for i in range(50):
            ax = axes[i // 5, i % 5]
            df = load_data(os.path.join(stats_dir, f"{folder}/{i}.csv"))
            prices = df["closing_price"].to_numpy()
            log_returns = np.log(prices[1:] / prices[:-1])
            ticks = df["tick"].to_numpy()[1:]
            ax.plot(ticks, log_returns, color="red", linewidth=0.5)
            ax.set_title(f"Run {i}", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)

        fig.supxlabel("Time Step", fontsize=12)
        fig.supylabel("Return", fontsize=12)
        fig.tight_layout(rect=[0.02, 0.02, 1, 0.96])
        plt.show()


def plot_closing_prices(df: pd.DataFrame) -> None:
    rolling_avg = df["closing_price"].rolling(window=50).mean()

    plt.figure(figsize=(12, 6))
    plt.plot(df["tick"], rolling_avg, color="darkred", linewidth=1)
    plt.title("Fig 5. Asset Price Over Time")
    plt.xlabel("Time Step")
    plt.ylabel("Price")
    plt.gca().set_facecolor("white")
    plt.gcf().set_facecolor("white")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_log_returns(df: pd.DataFrame) -> None:
    # df = df[(df["tick"] >= 0) & (df["tick"] <= 20000)]
    prices = df["closing_price"].to_numpy()
    log_returns = np.log(prices[1:] / prices[:-1])
    ticks = df["tick"].to_numpy()[1:]

    plt.figure(figsize=(14, 4))
    plt.plot(ticks, log_returns, color="red", linewidth=0.5)
    plt.title("Fig 6a. Log Returns Over Time")
    plt.xlabel("Time Step")
    plt.ylabel("Return")
    plt.margins(x=0.01)
    plt.grid(True, alpha=0.3)
    plt.gca().set_facecolor("white")
    plt.gcf().set_facecolor("white")
    plt.tight_layout()
    plt.show()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plt.tight_layout()
    plt.show()


def plot_kurtosis_across_folders() -> None:
    stats_dir = os.path.dirname(__file__)
    folder_names = list(range(300, 1800, 100))

    means = []
    stds = []

    for folder in folder_names:
        folder_path = os.path.join(stats_dir, str(folder))
        csv_files = sorted(
            [f for f in os.listdir(folder_path) if f.endswith(".csv")],
            key=lambda x: int(x.replace(".csv", "")),
        )
        excess_kurtoses = []
        for fname in csv_files:
            df = load_data(os.path.join(folder_path, fname))
            prices = df["closing_price"].to_numpy()
            log_returns = np.log(prices[1:] / prices[:-1])
            n = len(log_returns)
            mean = np.mean(log_returns)
            std = np.std(log_returns, ddof=0)
            kurtosis = np.sum(((log_returns - mean) / std) ** 4) / n
            excess_kurtosis = kurtosis - 3.0
            excess_kurtoses.append(excess_kurtosis)

        folder_mean = np.mean(excess_kurtoses)
        folder_std = np.std(excess_kurtoses, ddof=1)
        means.append(folder_mean)
        stds.append(folder_std)
        print(
            f"Folder {folder:4d}: mean excess kurtosis = {folder_mean:.4f}  (std = {folder_std:.4f})"
        )

    means = np.array(means)
    stds = np.array(stds)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        folder_names,
        means,
        color="steelblue",
        linewidth=1.5,
        marker="o",
        markersize=4,
        zorder=3,
    )
    for x, m, s in zip(folder_names, means, stds):
        ax.plot([x, x], [m - s, m + s], color="green", linewidth=1.5, zorder=2)

    ax.set_title("Mean Excess Kurtosis of Log Returns Across Folders")
    ax.set_xlabel("Folder (λ × 1000)")
    ax.set_ylabel("Mean Excess Kurtosis")
    ax.set_xticks(folder_names)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def median_kurtosis(dfs: list[pd.DataFrame]) -> dict[str, float]:
    results = [print_kurtosis(df) for df in dfs]
    kurtoses = [r["kurtosis"] for r in results]
    excess_kurtoses = [r["excess_kurtosis"] for r in results]

    median_k = np.median(kurtoses)
    median_ek = np.median(excess_kurtoses)

    print(f"Median Kurtosis:        {median_k:.4f}")
    print(f"Median Excess Kurtosis: {median_ek:.4f}")

    return {"median_kurtosis": median_k, "median_excess_kurtosis": median_ek}


def print_kurtosis(df: pd.DataFrame) -> dict[str, float]:
    prices = df["closing_price"].to_numpy()
    log_returns = np.log(prices[1:] / prices[:-1])

    n = len(log_returns)
    mean = np.mean(log_returns)
    std = np.std(log_returns, ddof=0)
    kurtosis = np.sum(((log_returns - mean) / std) ** 4) / n
    excess_kurtosis = kurtosis - 3.0

    # print(f"Kurtosis:        {kurtosis:.4f}")
    # print(f"Excess Kurtosis: {excess_kurtosis:.4f}")

    return {"kurtosis": kurtosis, "excess_kurtosis": excess_kurtosis}


if __name__ == "__main__":
    plot_kurtosis_across_folders()
