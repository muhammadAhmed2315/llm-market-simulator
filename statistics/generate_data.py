import csv
import math
from statistics import stdev

import pandas as pd


def generate_raw_returns():
    input_file = "results/closing_prices.csv"
    output_file = "results/raw_returns.csv"

    df = pd.read_csv(input_file)
    df["closing_price"] = df["closing_price"].str.replace("$", "").astype(float)

    df["raw_return"] = df["closing_price"].pct_change()
    df = df.dropna(subset=["raw_return"])

    df[["tick", "raw_return"]].to_csv(output_file, index=False)

    print(f"Generating raw returns...")


def generate_raw_volatility():
    INPUT_FILE = "results/closing_prices.csv"
    OUTPUT_FILE = "results/raw_volatility.csv"

    WINDOW = 5  # change window size if you want

    # ---------- load prices ----------
    ticks = []
    prices = []

    with open(INPUT_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            closing_price = row["closing_price"].replace("$", "").strip()
            if closing_price:  # Skip empty values
                ticks.append(int(row["tick"]))
                price = float(closing_price)
                prices.append(price)

    # ---------- compute log returns ----------
    returns = [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]

    # ---------- rolling volatility ----------
    vols = []

    for i in range(len(returns)):
        if i + 1 < WINDOW:
            vols.append("")  # not enough data yet
        else:
            window_slice = returns[i + 1 - WINDOW : i + 1]
            vols.append(stdev(window_slice))

    # ---------- write output ----------
    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "volatility"])

        for tick, vol in zip(ticks[1:], vols):
            writer.writerow([tick, vol])

    print("Generating volatility timeseries...")
