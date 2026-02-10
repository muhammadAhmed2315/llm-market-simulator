import csv

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import kurtosis


def visualise_closing_prices(window: int) -> None:
    df = pd.read_csv("results/closing_prices.csv")

    # clean price column
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )

    # rolling average
    df["smooth"] = df["closing_price"].rolling(window=window).mean()

    # plot both raw and smoothed data
    plt.figure(figsize=(12, 6))

    plt.plot(df["tick"], df["closing_price"], alpha=0.15)
    plt.plot(df["tick"], df["smooth"], linewidth=2)

    plt.xlabel("Tick")
    plt.ylabel("Closing Price ($)")
    plt.title(f"Closing Price with {window}-Tick Rolling Average")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def visualise_returns():
    input_file = "results/raw_returns.csv"

    ticks = []
    returns = []

    # Read raw returns
    with open(input_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ticks.append(int(row["tick"]))
            returns.append(float(row["raw_return"]))

    # Create line-only plot (no markers)
    plt.figure(figsize=(8, 5))
    plt.plot(ticks, returns)  # no marker argument
    plt.axhline(0)

    plt.xlabel("Tick")
    plt.ylabel("Raw Return ($)")
    plt.title("Raw Returns Over Time")

    plt.tight_layout()
    plt.show()


def visualise_returns_histogram():
    returns = pd.read_csv("results/raw_returns.csv")["raw_return"]

    plt.figure(figsize=(8, 5))
    plt.hist(returns, bins=50, density=True)
    plt.yscale("log")  # shows fat tails clearly
    plt.xlabel("Return")
    plt.ylabel("Density")
    plt.title("Return Distribution (Log Scale)")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def visualise_volatility():
    ticks = []
    volatility = []

    with open("results/raw_volatility.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = row["volatility"].strip()
            if v == "":
                continue

            ticks.append(int(row["tick"]))
            volatility.append(float(v))

    plt.figure(figsize=(8, 5))
    plt.plot(ticks, volatility)  # no marker argument
    plt.xlabel("Tick")
    plt.ylabel("Volatility")
    plt.title("Volatility vs Tick")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def calculate_returns_kurtosis() -> float:
    """
    Reads closing prices from results/closing_prices.csv and calculates
    the kurtosis of the daily returns distribution.

    Returns:
        float: The kurtosis value (excess kurtosis)
    """
    df = pd.read_csv("results/closing_prices.csv")
    df["closing_price"] = df["closing_price"].str.replace("$", "").astype(float)

    ticks_per_day = 390
    df["day"] = df.index // ticks_per_day
    daily = df.groupby("day")["closing_price"].last().reset_index(drop=True)
    returns = daily.pct_change().dropna()

    kurt = kurtosis(returns, fisher=True)
    print(f"Excess Kurtosis: {kurt:.4f}")
    print(f"Kurtosis: {kurt + 3:.4f}")
