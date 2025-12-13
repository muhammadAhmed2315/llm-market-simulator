# Agent Class:
# - Properties:
#   - ID (just generate a UUID)
#   - Cash
#   - Dictionary representing current portfolio <stockID: str, numberOfShares: int>
#
# - Functions:
#   - Buy
#   - Sell
import uuid
from classes.Money import Money


class Agent:
    def __init__(self) -> None:
        self.__id = str(uuid.uuid4())
        self.__cash = Money(10000)
        self.__portfolio = {}

    @property
    def cash(self) -> Money:
        return self.__cash

    @property
    def portfolio(self) -> dict[str, int]:
        return self.__portfolio

    @property
    def id(self) -> str:
        return self.__id

    def __has_enough_cash(self, order_price: Money, order_volume: int) -> bool:
        return
