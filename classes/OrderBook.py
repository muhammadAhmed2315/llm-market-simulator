from sortedcontainers import SortedDict
import logging

from .Money import Money
from .TimePriorityQueue import TimePriorityQueue
from .DLLNode import DLLNode
from .Side import Side
from .Order import Order
from .Trade import Trade
from .EventBus import EventBus
from .EventTypes import TradeExecuted
from .VolumeMap import VolumeMap

logger = logging.getLogger(__name__)


# NOTE:
# - Not sure exactly what attributes should be properties, etc. so just setting
#  everything as private for now. Will change as needed.


class OrderBook:
    """
    Limit order book implementation supporting price-time priority matching.

    Maintains separate bid and ask books, performs order matching,
    tracks active orders, and aggregates volume per price level and side.
    """

    def __init__(self, event_bus: EventBus):
        """
        Initialise empty bid and ask books along with supporting lookup maps.

        - _ask_side: ascending price order
        - _bid_side: descending price order
        - _order_map: maps order ID to its node and queue
        - _volume_map: tracks total volume at each (price, side)
        """
        self._ask_side: SortedDict[Money, TimePriorityQueue] = SortedDict()
        self._bid_side: SortedDict[Money, TimePriorityQueue] = SortedDict(
            lambda x: -x.amount
        )
        self._order_map: dict[str, tuple[DLLNode, TimePriorityQueue]] = {}
        self._volume_map: VolumeMap = VolumeMap()
        self._event_bus = event_bus
        logger.info("Initialised new OrderBook")

    def place_order(self, order: Order) -> list[Trade]:
        """
        Place an order into the order book.

        Attempts to match the order against the opposite side using price-time
        priority. Executes trades until the order is filled, no matching prices remain,
        or the opposite book is empty.

        Remaining volume is added to the appropriate book.
        """
        logger.info(
            "Placing order: %s (%d @ %s)", order.short_id, order.volume, order.price
        )
        fills: list[Trade] = []

        # Simplifies logic
        same_book = self._bid_side if order.side == Side.BUY else self._ask_side
        opposite_book = self._ask_side if order.side == Side.BUY else self._bid_side

        # While the order is not filled and there are orders on the opposite side of
        # the order book
        while order.volume > 0 and len(opposite_book) > 0:
            # Find out if there is a matching price on the other side of the book
            best_order = (
                self._get_best_ask() if order.side == Side.BUY else self._get_best_bid()
            )
            price_match = (
                best_order.price <= order.price
                if order.side == Side.BUY
                else best_order.price >= order.price
            )

            # If no matching price, can break out of the loop
            if not price_match:
                logger.info("No matching orders remaining")
                break

            # Otherwise execute the trade
            trade_price = best_order.price
            trade_volume = min(order.volume, best_order.volume)
            order_decrement = 1 if trade_volume == order.volume else 0
            order.fill(trade_volume)
            best_order.fill(trade_volume)

            key = (trade_price, best_order.side)
            self._volume_map.decrement(*key, trade_volume, order_decrement)

            new_trade = Trade(trade_price, trade_volume, best_order.id, order.id)
            fills.append(new_trade)
            self._event_bus.publish(TradeExecuted(new_trade))

            logger.info(
                "Executing order: %s for %d @ %s",
                best_order.short_id,
                trade_volume,
                trade_price,
            )

            # If the opposite order has been fulfilled, then remove it from the order
            # book
            if best_order.volume == 0:
                logger.info("Order filled: %s", best_order.short_id)
                self.cancel_order(best_order.id)

        # If the current order has not been fully filled, then add it as a partial
        # order onto the order book
        if order.volume > 0:
            self._add_order_to_book(order, same_book)
        else:
            logger.info("Order filled: %s", order.short_id)

        return fills

    def _add_order_to_book(
        self, order: Order, book: SortedDict[Money, TimePriorityQueue]
    ) -> None:
        """
        Add an unfilled order to the specified book.

        Creates a new price level if necessary, enqueues the order at the tail of the
        time-priority queue, and updates lookup maps.
        """
        logger.info("Adding order to OrderBook: %s (%s)", order.short_id, order.side)
        if order.volume == 0:
            return

        # Initialise dictionary key-value if necessary
        if order.price not in book:
            book[order.price] = TimePriorityQueue(order.side)

        # Add the order to the end of the queue
        node = book[order.price].enqueue(order)

        # Add the order to order_map
        self._order_map[order.id] = [node, book[order.price]]

        # Update the volume_map
        key = (order.price, order.side)
        self._volume_map.increment(*key, order.volume, 1)

        logger.debug(
            "Updated volume: %s | orders: %d @ %s (%s)",
            self._volume_map.get_volume(order.price, order.side),
            self._volume_map.get_order_count(order.price, order.side),
            order.price,
            order.side,
        )

    def cancel_order(self, order_id: str) -> None:
        order_node, order_queue = self._order_map[order_id]
        order = order_node.value
        logger.info("Cancelling order: %s", order.short_id)

        # Delete from the queue
        order_queue.remove_node(order_node)

        # Remove volume
        key = (order.price, order.side)
        self._volume_map.decrement(*key, order.volume, 1)

        # Delete the queue if its length == 0
        book = self._bid_side if order.side == Side.BUY else self._ask_side
        if len(book[order.price]) == 0:
            del book[order.price]

        # Delete from the order_map
        del self._order_map[order_id]

    def __str__(self) -> str:
        COL_WIDTH = 35

        buy_rows: list[str] = []
        sell_rows: list[str] = []

        # Collect sell orders (ascending prices)
        for price, queue in self._ask_side.items():
            node = queue._head.next
            while node is not None:
                order = node.value
                sell_rows.append(f"{order.volume} @ {price} ({order.id[:8]})")
                node = node.next

        # Collect buy orders (descending prices)
        for price, queue in self._bid_side.items():
            node = queue._head.next
            while node is not None:
                order = node.value
                buy_rows.append(f"{order.volume} @ {price} ({order.id[:8]})")
                node = node.next

        max_rows = max(len(buy_rows), len(sell_rows), 1)

        border = f"+{'-' * COL_WIDTH}+{'-' * COL_WIDTH}+"
        header = (
            border
            + f"\n|{'Buy Orders'.center(COL_WIDTH)}|{'Sell Orders'.center(COL_WIDTH)}|"
            + f"\n{border}"
        )

        lines = [header]

        for i in range(max_rows):
            buy = buy_rows[i] if i < len(buy_rows) else ""
            sell = sell_rows[i] if i < len(sell_rows) else ""
            lines.append(f"| {buy:<{COL_WIDTH-2}}| {sell:<{COL_WIDTH-2}}|")

        lines.append(border)
        return "\n".join(lines)
