from enum import Enum

# TODO:
# - Add Pydoc comments
# - Should this not be in utils?


class Signal(Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
