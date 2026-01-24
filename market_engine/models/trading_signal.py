from enum import Enum


class TradingSignal(Enum):
    """
    Enum class used to represent a trading signal.
    TODO: Should this belong in market_engine/models package or should I create a new a
    new package in /simulation called /simulation/models and store it in there? Or
    perhaps an entirely new folder that stores values used by both? Not too sure.

    Typically returned by some function to return whether the agent should buy, sell,
    or continue holding (do nothing).
    """

    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
