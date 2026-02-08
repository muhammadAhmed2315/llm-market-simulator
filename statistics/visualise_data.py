import csv

import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd


def visualise_closing_prices():
    df = pd.read_csv("results/closing_prices.csv")

    # clean price column
    df["closing_price"] = (
        df["closing_price"].str.replace("$", "", regex=False).astype(float)
    )

    # 20-tick rolling average
    window = 20
    df["smooth"] = df["closing_price"].rolling(window=window).mean()

    # drop NaNs created by rolling window
    df = df.dropna(subset=["smooth"])

    # plot only the smoothed line
    plt.figure(figsize=(12, 6))

    plt.plot(df["tick"], df["smooth"], linewidth=2)

    plt.xlabel("Tick")
    plt.ylabel("Closing Price ($)")
    plt.title("20-Tick Rolling Average of Closing Price")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def visualise_ohlc():
    df = pd.read_csv("results/ohlc_prices.csv")

    # clean currency symbols
    for col in ["open", "high", "low", "close"]:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("$", "", regex=False)
            .replace("", None)
            .astype(float)
        )

    # drop rows with ANY missing OHLC values
    df = df.dropna(subset=["open", "high", "low", "close"])

    # create fake time index for spacing
    df["tick"] = pd.to_datetime(df["tick"], unit="s")
    df = df.set_index("tick")

    df.columns = ["Open", "High", "Low", "Close"]

    mpf.plot(
        df,
        type="candle",
        style="yahoo",
        figsize=(14, 7),
        warn_too_much_data=len(df) + 1,  # silence warning for 10k+ points
    )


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
