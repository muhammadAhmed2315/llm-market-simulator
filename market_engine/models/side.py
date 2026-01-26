from enum import Enum


class Side(Enum):
    """
    Enum class used to represent the side of an order.

    Typically used to indicate whether an order is a buy or a sell.
    """

    BUY = "buy"
    SELL = "sell"
