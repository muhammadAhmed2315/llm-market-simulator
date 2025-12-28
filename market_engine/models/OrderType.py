from enum import Enum


class OrderType(Enum):
    """
    Enum class used to represent the type of an order.

    Typically used to indicate whether an order is a limit order or a market order.
    """

    LIMIT = "limit"
    MARKET = "market"
