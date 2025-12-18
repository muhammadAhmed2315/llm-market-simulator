from logging_config import setup_logging
import logging


def main():
    setup_logging(level=logging.INFO)
    logging.getLogger(__name__).info("Simulation starting")


if __name__ == "__main__":
    main()
