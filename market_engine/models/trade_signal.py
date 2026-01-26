from enum import Enum


class TradeSignal(Enum):
    """
    Discrete trading signal produced by strategies or indicators.

    BUY and SELL indicate directional intent, while HOLD represents no action.
    """

    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
