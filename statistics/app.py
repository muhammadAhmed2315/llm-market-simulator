import os
import warnings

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


def load_spread(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["spread"] = df["spread"].str.replace("$", "", regex=False).astype(float)
    return df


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
    plt.show()


def plot_technical_activity(folder: str, run: int) -> None:
    """Graph 2: Technical agent buy and sell order counts over time."""
    stats_dir = os.path.dirname(__file__)
    base = os.path.join(stats_dir, folder)

    fig, ax = plt.subplots(figsize=(14, 5))

    buy_path = os.path.join(base, f"{run}_technical_buy_activity.csv")
    sell_path = os.path.join(base, f"{run}_technical_sell_activity.csv")

    if os.path.exists(buy_path):
        buy_df = pd.read_csv(buy_path)
        ax.plot(
            buy_df["tick"],
            buy_df["buy_count"],
            color="green",
            linewidth=0.6,
            alpha=0.8,
            label="Buy Orders",
        )

    if os.path.exists(sell_path):
        sell_df = pd.read_csv(sell_path)
        ax.plot(
            sell_df["tick"],
            sell_df["sell_count"],
            color="red",
            linewidth=0.6,
            alpha=0.8,
            label="Sell Orders",
        )

    ax.set_title(f"Technical Agent Activity — {folder}, Run {run}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Order Count")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_order_book_depth(folder: str, run: int) -> None:
    """Graph 3: Order book bid and ask volume over time."""
    stats_dir = os.path.dirname(__file__)
    base = os.path.join(stats_dir, folder)

    depth_path = os.path.join(base, f"{run}_order_book_depth.csv")
    if not os.path.exists(depth_path):
        print(f"No order book depth data for {folder}, run {run}")
        return

    df = pd.read_csv(depth_path)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(
        df["tick"], df["bid_volume"], alpha=0.4, color="green", label="Bid Volume"
    )
    ax.fill_between(
        df["tick"], df["ask_volume"], alpha=0.4, color="red", label="Ask Volume"
    )
    ax.plot(df["tick"], df["bid_volume"], color="green", linewidth=0.7)
    ax.plot(df["tick"], df["ask_volume"], color="red", linewidth=0.7)

    ax.set_title(f"Order Book Depth — {folder}, Run {run}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Volume")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_bid_ask_spread(folder: str, run: int) -> None:
    """Graph 4: Bid-ask spread over time."""
    stats_dir = os.path.dirname(__file__)
    base = os.path.join(stats_dir, folder)

    spread_path = os.path.join(base, f"{run}_bid_ask_spread.csv")
    if not os.path.exists(spread_path):
        print(f"No bid-ask spread data for {folder}, run {run}")
        return

    df = load_spread(spread_path)
    rolling_spread = df["spread"].rolling(window=50).mean()

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df["tick"], rolling_spread, color="steelblue", linewidth=0.7)

    ax.set_title(f"Bid-Ask Spread (MA-50) — {folder}, Run {run}")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Spread ($)")
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_all_stats(folder: str, run: int) -> None:
    """Plot all 4 graphs for a single simulation run."""
    plot_price_with_mao_signals(folder, run)
    plot_technical_activity(folder, run)
    plot_order_book_depth(folder, run)
    plot_bid_ask_spread(folder, run)


def _get_folders():
    stats_dir = os.path.dirname(__file__)
    folder_names = sorted(
        [
            d
            for d in os.listdir(stats_dir)
            if os.path.isdir(os.path.join(stats_dir, d)) and d.isdigit()
        ],
        key=int,
    )
    return stats_dir, folder_names


def plot_mean_spread_across_folders() -> None:
    """Mean bid-ask spread (averaged over time then over 50 runs) vs λ."""
    stats_dir, folder_names = _get_folders()

    means, stds = [], []
    for folder in folder_names:
        run_means = []
        for run in range(50):
            path = os.path.join(stats_dir, folder, f"{run}_bid_ask_spread.csv")
            if not os.path.exists(path):
                continue
            df = load_spread(path)
            run_means.append(df["spread"].mean())
        means.append(np.mean(run_means))
        stds.append(np.std(run_means, ddof=1))

    means, stds = np.array(means), np.array(stds)
    xs = [int(f) for f in folder_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        xs, means, color="steelblue", linewidth=1.5, marker="o", markersize=5, zorder=3
    )
    for x, m, s in zip(xs, means, stds):
        ax.plot([x, x], [m - s, m + s], color="orange", linewidth=2, zorder=2)
    ax.set_title("Mean Bid-Ask Spread Across λ")
    ax.set_xlabel("λ × 1000")
    ax.set_ylabel("Mean Spread ($)")
    ax.set_xticks(xs)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_mean_depth_across_folders() -> None:
    """Mean order book bid/ask volume vs λ."""
    stats_dir, folder_names = _get_folders()

    bid_means, bid_stds = [], []
    ask_means, ask_stds = [], []
    for folder in folder_names:
        run_bid, run_ask = [], []
        for run in range(50):
            path = os.path.join(stats_dir, folder, f"{run}_order_book_depth.csv")
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            run_bid.append(df["bid_volume"].mean())
            run_ask.append(df["ask_volume"].mean())
        bid_means.append(np.mean(run_bid))
        bid_stds.append(np.std(run_bid, ddof=1))
        ask_means.append(np.mean(run_ask))
        ask_stds.append(np.std(run_ask, ddof=1))

    bid_means, bid_stds = np.array(bid_means), np.array(bid_stds)
    ask_means, ask_stds = np.array(ask_means), np.array(ask_stds)
    xs = [int(f) for f in folder_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        xs,
        bid_means,
        color="green",
        linewidth=1.5,
        marker="o",
        markersize=5,
        label="Bid Volume",
        zorder=3,
    )
    ax.plot(
        xs,
        ask_means,
        color="red",
        linewidth=1.5,
        marker="s",
        markersize=5,
        label="Ask Volume",
        zorder=3,
    )
    for x, m, s in zip(xs, bid_means, bid_stds):
        ax.plot(
            [x, x], [m - s, m + s], color="green", linewidth=1.5, alpha=0.5, zorder=2
        )
    for x, m, s in zip(xs, ask_means, ask_stds):
        ax.plot([x, x], [m - s, m + s], color="red", linewidth=1.5, alpha=0.5, zorder=2)
    ax.set_title("Mean Order Book Depth Across λ")
    ax.set_xlabel("λ × 1000")
    ax.set_ylabel("Mean Volume")
    ax.set_xticks(xs)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_mean_technical_activity_across_folders() -> None:
    """Mean technical agent buy/sell orders per timestep vs λ."""
    stats_dir, folder_names = _get_folders()

    buy_means, buy_stds = [], []
    sell_means, sell_stds = [], []
    for folder in folder_names:
        run_buy, run_sell = [], []
        for run in range(50):
            buy_path = os.path.join(
                stats_dir, folder, f"{run}_technical_buy_activity.csv"
            )
            sell_path = os.path.join(
                stats_dir, folder, f"{run}_technical_sell_activity.csv"
            )
            if os.path.exists(buy_path):
                df = pd.read_csv(buy_path)
                run_buy.append(df["buy_count"].mean())
            if os.path.exists(sell_path):
                df = pd.read_csv(sell_path)
                run_sell.append(df["sell_count"].mean())
        buy_means.append(np.mean(run_buy) if run_buy else 0)
        buy_stds.append(np.std(run_buy, ddof=1) if len(run_buy) > 1 else 0)
        sell_means.append(np.mean(run_sell) if run_sell else 0)
        sell_stds.append(np.std(run_sell, ddof=1) if len(run_sell) > 1 else 0)

    buy_means, buy_stds = np.array(buy_means), np.array(buy_stds)
    sell_means, sell_stds = np.array(sell_means), np.array(sell_stds)
    xs = [int(f) for f in folder_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        xs,
        buy_means,
        color="green",
        linewidth=1.5,
        marker="^",
        markersize=6,
        label="Buy Orders",
        zorder=3,
    )
    ax.plot(
        xs,
        sell_means,
        color="red",
        linewidth=1.5,
        marker="v",
        markersize=6,
        label="Sell Orders",
        zorder=3,
    )
    for x, m, s in zip(xs, buy_means, buy_stds):
        ax.plot(
            [x, x], [m - s, m + s], color="green", linewidth=1.5, alpha=0.5, zorder=2
        )
    for x, m, s in zip(xs, sell_means, sell_stds):
        ax.plot([x, x], [m - s, m + s], color="red", linewidth=1.5, alpha=0.5, zorder=2)
    ax.set_title("Mean Technical Agent Activity Across λ")
    ax.set_xlabel("λ × 1000")
    ax.set_ylabel("Mean Orders per Active Timestep")
    ax.set_xticks(xs)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_mean_mao_signals_across_folders() -> None:
    """Mean number of MAO buy/sell signals per run vs λ."""
    stats_dir, folder_names = _get_folders()

    buy_means, buy_stds = [], []
    sell_means, sell_stds = [], []
    for folder in folder_names:
        run_buy, run_sell = [], []
        for run in range(50):
            buy_path = os.path.join(stats_dir, folder, f"{run}_mao_buy_signals.csv")
            sell_path = os.path.join(stats_dir, folder, f"{run}_mao_sell_signals.csv")
            if os.path.exists(buy_path):
                df = pd.read_csv(buy_path)
                run_buy.append(len(df))
            else:
                run_buy.append(0)
            if os.path.exists(sell_path):
                df = pd.read_csv(sell_path)
                run_sell.append(len(df))
            else:
                run_sell.append(0)
        buy_means.append(np.mean(run_buy))
        buy_stds.append(np.std(run_buy, ddof=1))
        sell_means.append(np.mean(run_sell))
        sell_stds.append(np.std(run_sell, ddof=1))

    buy_means, buy_stds = np.array(buy_means), np.array(buy_stds)
    sell_means, sell_stds = np.array(sell_means), np.array(sell_stds)
    xs = [int(f) for f in folder_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        xs,
        buy_means,
        color="green",
        linewidth=1.5,
        marker="^",
        markersize=6,
        label="Buy Signals",
        zorder=3,
    )
    ax.plot(
        xs,
        sell_means,
        color="red",
        linewidth=1.5,
        marker="v",
        markersize=6,
        label="Sell Signals",
        zorder=3,
    )
    for x, m, s in zip(xs, buy_means, buy_stds):
        ax.plot(
            [x, x], [m - s, m + s], color="green", linewidth=1.5, alpha=0.5, zorder=2
        )
    for x, m, s in zip(xs, sell_means, sell_stds):
        ax.plot([x, x], [m - s, m + s], color="red", linewidth=1.5, alpha=0.5, zorder=2)
    ax.set_title("Mean MAO Signal Count Across λ")
    ax.set_xlabel("λ × 1000")
    ax.set_ylabel("Signals per Run")
    ax.set_xticks(xs)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("white")
    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


def plot_all_cross_folder_stats() -> None:
    """Plot all 4 aggregate graphs across λ folders."""
    plot_mean_spread_across_folders()
    plot_mean_depth_across_folders()
    plot_mean_technical_activity_across_folders()
    plot_mean_mao_signals_across_folders()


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
    stats_dir = os.path.join(os.path.dirname(__file__), "Checkpoint Four Results")
    folder_names = list(range(1300, 1800, 100))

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

    fig, (ax, ax_table) = plt.subplots(
        1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [2, 1]}
    )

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

    ax_table.axis("off")
    ax_table.set_title("Values per Folder", fontsize=10)
    header = ["Folder", "Mean", "Std"]
    rows = [
        [str(folder), f"{m:.4f}", f"{s:.4f}"]
        for folder, m, s in zip(folder_names, means, stds)
    ]
    table = ax_table.table(
        cellText=rows,
        colLabels=header,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.auto_set_column_width([0, 1, 2])

    fig.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(os.path.join(stats_dir, "results.png"), dpi=150)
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


def plot_returns_histogram() -> None:
    """Histogram of log returns (pooled across 50 runs) per λ folder (1300–1700),
    with a fitted normal distribution overlaid to visualise the distribution shape."""
    from scipy.stats import norm

    stats_dir = os.path.dirname(__file__)
    folders = [str(f) for f in range(1300, 1800, 100)]

    fig, axes = plt.subplots(1, len(folders), figsize=(18, 5), sharey=False)
    fig.suptitle("Log Returns Distribution per λ", fontsize=14)

    for ax, folder in zip(axes, folders):
        all_returns = []
        for run in range(50):
            path = os.path.join(stats_dir, folder, f"{run}.csv")
            if not os.path.exists(path):
                continue
            df = load_data(path)
            prices = df["closing_price"].to_numpy()
            log_returns = np.log(prices[1:] / prices[:-1])
            all_returns.append(log_returns)

        if not all_returns:
            ax.set_title(f"λ={int(folder)/1000}")
            continue

        pooled = np.concatenate(all_returns)
        mu, sigma = norm.fit(pooled)

        ax.hist(
            pooled,
            bins=100,
            density=True,
            color="steelblue",
            alpha=0.6,
            label="Returns",
        )

        x = np.linspace(pooled.min(), pooled.max(), 400)
        ax.plot(
            x,
            norm.pdf(x, mu, sigma),
            color="darkred",
            linewidth=1.5,
            label=f"N({mu:.5f}, {sigma:.5f})",
        )

        ax.set_title(f"λ = {int(folder) / 1000:.1f}")
        ax.set_xlabel("Log Return")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("white")

    fig.set_facecolor("white")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_returns_histogram()
