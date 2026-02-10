import argparse

from generate_data import generate_raw_returns, generate_raw_volatility
from visualise_data import (
    calculate_returns_kurtosis,
    visualise_closing_prices,
    visualise_returns,
    visualise_returns_histogram,
    visualise_volatility,
)


def main():
    ROLLING_WINDOW = 2000

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--visualise",
        action="store_true",
        help="Only visualise the data (do not generate more)",
    )

    args = parser.parse_args()

    if not args.visualise:
        generate_raw_returns()
        generate_raw_volatility()

    visualise_closing_prices(window=ROLLING_WINDOW)
    visualise_returns()
    visualise_returns_histogram()
    visualise_volatility()
    calculate_returns_kurtosis()


if __name__ == "__main__":
    main()
