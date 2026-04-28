from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class SimSettings:
    """
    Configuration settings for the market simulation.

    News, initial spread, and default order-size values follow Mota Navarro &
    Larralde (2017); the remaining fields control view depth, decimal precision,
    and event publishing.

    Attributes:
        MU_NEWS: Mean of the normal distribution for news impact values.
        SIGMA_NEWS: Standard deviation of the normal distribution for news impact.
        LAMBDA_NEWS: Mean number of ticks between news events (gaps are drawn from a
            Poisson distribution with this mean).
        INITIAL_ORDER_BOOK_SPREAD: Maximum distance of each seed order from the
            mid-price when the order book is initialised.
        VOLUME_MAP_VIEW_DEPTH: Number of price levels included in `VolumeMapView`
            snapshots.
        DEFAULT_ORDER_SIZE: Default quantity for orders when size is not specified.
        MONEY_QUANTIZATION_TEMPLATE: Decimal template defining precision for monetary
            values.
        MONEY_DECIMAL_PRECISION: Total decimal precision used in `Money` arithmetic.
        PUBLISH_ORDER_BOOK_DEPTH: Whether `OrderBook` publishes `VolumeUpdated` depth
            snapshots on every order placement and cancellation.
    """

    MU_NEWS: float = 0
    SIGMA_NEWS: float = 0.1
    LAMBDA_NEWS: int = 100
    INITIAL_ORDER_BOOK_SPREAD: float = 1
    VOLUME_MAP_VIEW_DEPTH: int = 5
    DEFAULT_ORDER_SIZE: int = 1
    MONEY_QUANTIZATION_TEMPLATE: Decimal = Decimal("0.01")
    MONEY_DECIMAL_PRECISION: int = 28

    # Disabled by default to avoid copying depth snapshots on every order when no
    # agent reads book depth.
    PUBLISH_ORDER_BOOK_DEPTH: bool = False


settings = SimSettings()
