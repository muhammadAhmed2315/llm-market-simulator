from generate_data import generate_raw_returns, generate_raw_volatility
from visualise_data import (visualise_closing_prices, visualise_ohlc,
                            visualise_returns, visualise_volatility)


def main():
    generate_raw_returns()
    generate_raw_volatility()

    visualise_closing_prices()
    visualise_ohlc()
    visualise_returns()
    visualise_volatility()


if __name__ == "__main__":
    main()
