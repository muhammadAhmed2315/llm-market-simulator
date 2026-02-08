import csv
import math
from statistics import stdev


def generate_raw_returns():
    input_file = "results/closing_prices.csv"
    output_file = "results/raw_returns.csv"

    prices = []

    # Read closing prices and convert to float
    with open(input_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            price = float(row["closing_price"].replace("$", ""))
            prices.append(price)

    # Compute raw returns: r_t = P_t - P_{t-1}
    returns = []
    for i in range(1, len(prices)):
        raw_return = prices[i] - prices[i - 1]
        returns.append((i, raw_return))

    # Write results
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tick", "raw_return"])
        for tick, r in returns:
            writer.writerow([tick, f"{r:.4f}"])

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
            ticks.append(int(row["tick"]))
            price = float(row["closing_price"].replace("$", ""))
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
