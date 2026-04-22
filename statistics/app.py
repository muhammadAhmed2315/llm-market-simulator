import os
import random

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


def figure_21() -> None:
    """Mean kurtosis + std across all folders"""
    stats_dir = os.path.join(os.path.dirname(__file__))
    folder_names = list(range(300, 1800, 100))

    means = []
    stds = []

    for folder in folder_names:
        folder_path = os.path.join(stats_dir, str(folder))
        csv_files = sorted(
            [
                f
                for f in os.listdir(folder_path)
                if f.endswith(".csv") and f[:-4].isdigit()
            ],
            key=lambda x: int(x[:-4]),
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

    fig, ax = plt.subplots(figsize=(10, 6))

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

    ax.set_title("Mean Excess Kurtosis of Log Returns Across Folders (± Std Dev)")
    ax.set_xlabel("Folder (λ × 1000)")
    ax.set_ylabel("Mean Excess Kurtosis")
    ax.set_xticks(folder_names)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")

    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 21")
    plt.show()


def figure_5(results_dir: str = None, n_runs: int = 10) -> None:
    """Plot 10 randomly sampled runs for each T/F ratio"""

    def load_run(path: str) -> np.ndarray:
        df = pd.read_csv(path)
        df["closing_price"] = (
            df["closing_price"].str.replace("$", "", regex=False).astype(float)
        )
        return df["closing_price"].to_numpy()

    def plot_folder(folder_path: str) -> None:
        csv_files = sorted(
            [
                f
                for f in os.listdir(folder_path)
                if f.endswith(".csv") and f[:-4].isdigit()
            ],
            key=lambda x: int(x[:-4]),
        )
        sample = random.sample(csv_files, min(n_runs, len(csv_files)))
        folder_name = os.path.basename(folder_path)

        paths = [os.path.join(folder_path, f) for f in sample]
        series = [load_run(p) for p in paths]

        fig, ax = plt.subplots(figsize=(14, 5))
        cmap = plt.get_cmap("tab10")
        for i, (fname, prices) in enumerate(zip(sample, series)):
            ax.plot(
                prices, color=cmap(i % 10), linewidth=0.8, label=f"Run {fname[:-4]}"
            )

        ax.set_title("Closing Price Trajectories Across 10 Runs")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Closing Price ($)")
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        fig.set_facecolor("white")
        ax.set_facecolor("white")
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(__file__), "results")

    folders = sorted(
        [
            os.path.join(results_dir, d)
            for d in os.listdir(results_dir)
            if os.path.isdir(os.path.join(results_dir, d)) and d.isdigit()
        ],
        key=lambda p: int(os.path.basename(p)),
    )

    for folder_path in folders:
        plot_folder(folder_path)


def figure_7(filepath: str) -> None:
    """Reproduce Figure 7 from Mota-Navarro (2017).

    Main plot: autocorrelation of log returns (τ=1) for lags 0–200.
    Inset:     log return time series computed with τ=50.
    """
    filepath = os.path.join(os.path.dirname(__file__), filepath)

    def load_prices(path: str) -> np.ndarray:
        df = pd.read_csv(path)
        df["closing_price"] = (
            df["closing_price"].str.replace("$", "", regex=False).astype(float)
        )
        return df["closing_price"].to_numpy()

    def autocorrelation(series: np.ndarray, max_lag: int) -> np.ndarray:
        series = series - series.mean()
        var = np.dot(series, series)
        acf = np.array(
            [
                np.dot(series[lag:], series[: len(series) - lag]) / var
                for lag in range(max_lag + 1)
            ]
        )
        return acf

    prices = load_prices(filepath)

    # τ=1 log returns and their autocorrelation
    returns_1 = np.log(prices[1:] / prices[:-1])
    lags = np.arange(2, 201)
    acf = autocorrelation(returns_1, max_lag=200)[2:]

    # τ=50 log returns and their autocorrelation for the inset
    # Start at lag 50 since consecutive τ=50 returns overlap for shorter lags
    returns_50 = np.log(prices[50:] / prices[:-50])
    max_lag_50 = min(20000, len(returns_50) - 1)
    lags_50 = np.arange(50, max_lag_50 + 1)
    acf_50 = autocorrelation(returns_50, max_lag=max_lag_50)[50:]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(lags, acf, color="red", linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_ylim(-1, 1)
    ax.set_title("Autocorrelation of Returns (τ = 1, Run 5)")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")

    # Inset: ACF of τ=50 returns, lags 0–20,000
    ax_inset = ax.inset_axes([0.55, 0.55, 0.4, 0.38])
    ax_inset.plot(lags_50, acf_50, color="blue", linewidth=0.5)
    ax_inset.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax_inset.set_ylim(-1, 1)
    ax_inset.set_title("ACF of Log Returns (τ = 50)", fontsize=8)
    ax_inset.set_xlabel("Lag", fontsize=7)
    ax_inset.set_ylabel("Autocorrelation", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.set_facecolor("white")

    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 7")
    plt.show()


def figure_8a(filepath: str) -> None:
    """Reproduce Figure 8a from Mota-Navarro (2017).

    Plots the ACF of log returns (blue) and ACF of absolute log returns (red)
    for lags 0–200 on the same axes.

    Log returns show absence of autocorrelation in returns, meaning that raw returns
    are essentially uncorrelated over time.

    Absolute log returns show volatility clustering, since there is higher
    autocorrelation in shorter lags than there is for longer lags, which shows that
    returns are correlated over a short period of time, but not over longer periods of
    time
    """
    filepath = os.path.join(os.path.dirname(__file__), filepath)

    df = pd.read_csv(filepath)
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )
    prices = df["closing_price"].to_numpy()
    returns = np.log(prices[1:] / prices[:-1])

    def autocorrelation(series: np.ndarray, max_lag: int) -> np.ndarray:
        series = series - series.mean()
        var = np.dot(series, series)
        return np.array(
            [
                np.dot(series[lag:], series[: len(series) - lag]) / var
                for lag in range(max_lag + 1)
            ]
        )

    lags = np.arange(2, 201)
    acf_returns = autocorrelation(returns, max_lag=200)[2:]
    acf_abs_returns = autocorrelation(np.abs(returns), max_lag=200)[2:]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lags, acf_returns, color="blue", linewidth=1.0, label="ACF of log returns")
    ax.plot(
        lags, acf_abs_returns, color="red", linewidth=1.0, label="ACF of |log returns|"
    )
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_ylim(-0.1, 0.15)
    ax.set_title("Autocorrelation of Returns and Absolute Returns (Run 5, τ = 1)")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 8a")
    plt.show()


def figure_9a(filepath: str) -> None:
    """Reproduce Figure 9a from Mota-Navarro (2017).

    Plots the probability density function (PDF) of normalised log returns
    on a semi-log scale alongside a Gaussian curve to show fat tails.
    """
    filepath = os.path.join(os.path.dirname(__file__), filepath)

    df = pd.read_csv(filepath)
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )
    prices = df["closing_price"].to_numpy()
    returns = np.log(prices[1:] / prices[:-1])

    mu = returns.mean()
    sigma = returns.std()

    fig, ax = plt.subplots(figsize=(10, 6))

    # Empirical PDF via histogram
    lo, hi = returns.min(), returns.max()
    bins = np.linspace(lo, hi, 101)
    counts, bin_edges = np.histogram(returns, bins=bins, density=True)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    mask = counts > 0
    ax.semilogy(
        bin_centres[mask],
        counts[mask],
        color="red",
        linewidth=1.0,
        drawstyle="steps-mid",
        label="Simulation",
    )

    # Gaussian reference with same mean/std
    x = np.linspace(lo, hi, 500)
    gaussian = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )
    gauss_mask = gaussian >= 1e-3
    ax.semilogy(
        x[gauss_mask],
        gaussian[gauss_mask],
        color="blue",
        linewidth=1.0,
        label="Gaussian",
    )

    ax.set_xlim(-0.02, 0.02)
    ax.set_ylim(1e-4, 1e3)
    ax.set_title("PDF of Log Returns (Run 5)")
    ax.set_xlabel("Log Return")
    ax.set_ylabel("P(r)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 9a")
    plt.show()


def figure_10a(filepath: str) -> None:
    """Reproduce Figure 10a from Mota-Navarro (2017).

    Plots the complementary CDF (1 - P(return < |r|)) of positive returns,
    negative returns, and a Gaussian reference on log-log axes. The left tail
    (negative returns, red) being heavier than the right tail (positive returns,
    blue) shows the negative skewness of the distribution.
    """
    filepath = os.path.join(os.path.dirname(__file__), filepath)

    df = pd.read_csv(filepath)
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )
    prices = df["closing_price"].to_numpy()
    returns = np.log(prices[1:] / prices[:-1])

    pos_returns = np.sort(returns[returns > 0])
    neg_returns = np.sort(np.abs(returns[returns < 0]))

    N_pos = len(pos_returns)
    N_neg = len(neg_returns)
    ccdf_pos = (N_pos - np.arange(N_pos)) / N_pos
    ccdf_neg = (N_neg - np.arange(N_neg)) / N_neg

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.loglog(
        neg_returns, ccdf_neg, color="red", linewidth=1.0, label="Negative returns"
    )
    ax.loglog(
        pos_returns, ccdf_pos, color="blue", linewidth=1.0, label="Positive returns"
    )
    ax.set_ylim(1e-5, 2.0)
    ax.set_xlabel("|r|")
    ax.set_ylabel("1 - P(return < |r|)")
    ax.set_title("Complementary CDF of Log Returns: Positive vs Negative Tails (Run 5)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 10a")
    plt.show()


def plot_trading_volume(filepath: str, title: str = "Trading Volume") -> None:
    """Plot trading volume over time from a CSV with columns: tick, volume."""
    filepath = os.path.join(os.path.dirname(__file__), filepath)

    df = pd.read_csv(filepath)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["tick"], df["volume"], color="red", linewidth=1.0)
    ax.set_xlabel("Tick")
    ax.set_ylabel("Volume")
    ax.set_ylim(top=400)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")

    # Inset: histogram of trading volume (top-right)
    ax_inset = ax.inset_axes([0.65, 0.55, 0.32, 0.38])
    ax_inset.hist(df["volume"], bins=30, histtype="step", color="blue", linewidth=0.8)
    ax_inset.set_title("Trading Volume Distribution", fontsize=7)
    ax_inset.set_xlabel("Volume", fontsize=7)
    ax_inset.set_ylabel("Frequency", fontsize=7)
    ax_inset.tick_params(labelsize=6)
    ax_inset.grid(True, alpha=0.3)
    ax_inset.set_facecolor("white")

    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 17b")
    plt.show()


def plot_all_runs(results_dir: str = None) -> None:
    """Plot all {number}.csv files from results_dir on a single graph."""
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(__file__))

    csv_files = sorted(
        [f for f in os.listdir(results_dir) if f.endswith(".csv") and f[:-4].isdigit()],
        key=lambda x: int(x[:-4]),
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    cmap = plt.get_cmap("tab10")

    for i, fname in enumerate(csv_files):
        df = load_data(os.path.join(results_dir, fname))
        ax.plot(
            df["tick"],
            df["closing_price"],
            color=cmap(i % 10),
            linewidth=0.8,
            label=f"Run {fname[:-4]}",
        )

    ax.set_title("Closing Price Trajectories Across 10 Runs")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Closing Price ($)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 5")
    plt.show()


def plot_log_returns_with_technical_activity(
    run: int, folder: str = "results", start_chunk: int = 0
) -> None:
    """Plot log returns with vertical lines at technical agent active timesteps.

    Args:
        run: The run number (e.g. 0 loads <folder>/0.csv and
            <folder>/0_technical_agent_activity.csv).
        folder: Folder under `statistics/` containing the run CSVs.
        start_chunk: First chunk index to render (skips earlier chunks).
    """
    results_dir = os.path.join(os.path.dirname(__file__), folder)
    prices_path = os.path.join(results_dir, f"{run}.csv")
    activity_path = os.path.join(results_dir, f"{run}_technical_agent_activity.csv")

    prices_df = pd.read_csv(prices_path)
    prices_df["closing_price"] = (
        prices_df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )
    prices = prices_df["closing_price"].to_numpy()

    log_returns = np.log(prices[1:] / prices[:-1])
    ticks = prices_df["tick"].to_numpy()[1:]

    activity_df = pd.read_csv(activity_path)
    active_ticks = activity_df["tick"].to_numpy()

    chunk_size = 10_000
    n_chunks = len(log_returns) // chunk_size

    for i in range(start_chunk, n_chunks + 1):
        start = i * chunk_size
        end = start + chunk_size

        chunk_ticks = ticks[start:end]
        if len(chunk_ticks) == 0:
            break
        chunk_returns = log_returns[start:end]
        t_start, t_end = chunk_ticks[0], chunk_ticks[-1]

        chunk_active = active_ticks[(active_ticks >= t_start) & (active_ticks <= t_end)]

        fig, ax = plt.subplots(figsize=(14, 5))

        ax.plot(chunk_ticks, chunk_returns, color="darkred", linewidth=0.8, zorder=2)

        for t in chunk_active:
            ax.axvline(x=t, color="lightblue", linewidth=0.5, alpha=0.4, zorder=1)

        ax.set_title(
            f"Log Returns with Technical Agent Activity (Run {run}, "
            f"t={t_start}–{t_end})"
        )
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Log Return r(t)")
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("white")
        fig.set_facecolor("white")
        fig.tight_layout()
        plt.show()
        plt.close(fig)


def plot_most_active_chunk(
    n_runs: int = 10, chunk_size: int = 10_000, stride: int = 5_000
) -> None:
    """Across all runs 0..n_runs-1, find the longest sustained period of
    consecutive technical-agent-active timesteps and plot a chunk centred on it.
    """
    results_dir = os.path.join(os.path.dirname(__file__), "results")

    best_run, best_start, best_streak_len = 0, 0, 0
    run_data = {}

    for run in range(n_runs):
        prices_path = os.path.join(results_dir, f"{run}.csv")
        activity_path = os.path.join(results_dir, f"{run}_technical_agent_activity.csv")

        prices_df = pd.read_csv(prices_path)
        prices_df["closing_price"] = (
            prices_df["closing_price"].str.replace("$", "", regex=False).astype(float)
        )
        prices = prices_df["closing_price"].to_numpy()
        log_returns = np.log(prices[1:] / prices[:-1])
        ticks = prices_df["tick"].to_numpy()[1:]
        active_ticks = pd.read_csv(activity_path)["tick"].to_numpy()
        run_data[run] = (log_returns, ticks, active_ticks)

        is_active = np.isin(ticks, active_ticks)

        for start in range(0, len(log_returns), stride):
            end = min(start + chunk_size, len(ticks))
            chunk_active = is_active[start:end]
            # Longest consecutive run of True in this chunk
            padded = np.concatenate([[False], chunk_active, [False]])
            diffs = np.diff(padded.astype(int))
            runs = np.where(diffs == -1)[0] - np.where(diffs == 1)[0]
            streak = int(runs.max()) if len(runs) > 0 else 0
            if streak > best_streak_len:
                best_streak_len = streak
                best_start = start
                best_run = run

    log_returns, ticks, active_ticks = run_data[best_run]
    start = best_start
    end = min(start + chunk_size, len(ticks))

    chunk_ticks = ticks[start:end]
    chunk_returns = log_returns[start:end]
    t_start, t_end = chunk_ticks[0], chunk_ticks[-1]
    chunk_active = active_ticks[(active_ticks >= t_start) & (active_ticks <= t_end)]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(chunk_ticks, chunk_returns, color="darkred", linewidth=0.8, zorder=2)
    for t in chunk_active:
        ax.axvline(x=t, color="lightblue", linewidth=0.5, alpha=0.4, zorder=1)

    print(best_streak_len)
    ax.set_title(
        f"Log Returns & Technical Agent Activity (Run {best_run}, t={t_start}–{t_end})"
    )
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Log Return r(t)")
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Figure 6a")
    plt.show()
    plt.close(fig)


# For the MAO buy and sell signals plot
def plot_price_with_mao_signals(folder: str, run: int) -> None:
    """Graph 1: Closing price with MAO buy/sell signal markers overlaid."""
    stats_dir = os.path.dirname(__file__)
    base = os.path.join(stats_dir, folder)

    df = load_data(os.path.join(base, f"{run}.csv"))
    rolling_avg = df["closing_price"].rolling(window=50).mean()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        df["tick"], rolling_avg, color="darkred", linewidth=0.8, label="Price (MA-50)"
    )

    buy_path = os.path.join(base, f"{run}_mao_buy_signals.csv")
    sell_path = os.path.join(base, f"{run}_mao_sell_signals.csv")

    if os.path.exists(buy_path):
        buy_df = pd.read_csv(buy_path)
        buy_ticks = buy_df["tick"].values
        buy_prices = np.interp(buy_ticks, df["tick"].values, rolling_avg.values)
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

    if os.path.exists(sell_path):
        sell_df = pd.read_csv(sell_path)
        sell_ticks = sell_df["tick"].values
        sell_prices = np.interp(sell_ticks, df["tick"].values, rolling_avg.values)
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

    ax.set_title(f"Price with MAO Signals — {folder}, Run {run}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Price ($)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.savefig("Price with MAO Signals")
    plt.show()


if __name__ == "__main__":
    FILE = "1delete/0.csv"
    abs_path = os.path.join(os.path.dirname(__file__), FILE)

    df = load_data(abs_path)
    prices = df["closing_price"].to_numpy()
    log_returns = np.log(prices[1:] / prices[:-1])

    n = len(log_returns)
    mean = log_returns.mean()
    std = log_returns.std()
    kurtosis = np.sum(((log_returns - mean) / std) ** 4) / n
    print(f"Kurtosis: {kurtosis}")
    print(f"Excess Kurtosis: {kurtosis - 3.0}")

    # Closing price trajectory
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["tick"], df["closing_price"], color="steelblue", linewidth=0.8)
    ax.set_title("Closing Price Trajectory — 1delete/0.csv")
    ax.set_xlabel("Tick")
    ax.set_ylabel("Closing Price ($)")
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()

    # Log returns time series
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["tick"].to_numpy()[1:], log_returns, color="darkred", linewidth=0.6)
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_title("Log Returns (τ = 1) — 1delete/0.csv")
    ax.set_xlabel("Tick")
    ax.set_ylabel("Log Return r(t)")
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()

    figure_8a(FILE)

    # These need 0_technical_agent_activity.csv and 0_mao_{buy,sell}_signals.csv
    # alongside 0.csv in 1delete/ — re-run app.py after wiring CSV writing.
    plot_log_returns_with_technical_activity(run=0, folder="1delete", start_chunk=1)
    plot_price_with_mao_signals(folder="1delete", run=0)
