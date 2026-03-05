import logging
from itertools import count

from sortedcontainers import SortedDict

from utils.events.event_bus import EventBus
from utils.events.event_types import (BBOUpdated, TimestepTick, TradeExecuted,
                                      VolumeUpdated)
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder, OrderBase
from utils.models.order_view import TView
from utils.models.side import Side
from utils.models.trade import Trade

from ..datastructures.dll_node import DLLNode
from ..datastructures.time_priority_queue import TimePriorityQueue
from ..datastructures.volume_map import VolumeMap

logger = logging.getLogger(__name__)

from config import settings


class OrderBook:
    """
    Limit order book implementation supporting price-time priority matching.

    Maintains separate bid and ask books, performs order matching,
    tracks active orders, and aggregates volume per price level and side.
    """

    def __init__(self, event_bus: EventBus, clock: int = 0):
        """
        Initialise empty bid and ask books along with supporting lookup maps.

        - _ask_side: ascending price order
        - _bid_side: descending price order
        - _order_map: maps order ID to its node and queue
        - _bid_depth: tracks total volume at each price at the bid side
        - _ask_depth: tracks total volume at each price at the ask side
        """
        self._clock: int = clock
        self._ask_side: SortedDict[Money, TimePriorityQueue] = SortedDict()
        self._bid_side: SortedDict[Money, TimePriorityQueue] = SortedDict(
            lambda x: -x.amount
        )
        self._order_map: dict[int, tuple[DLLNode, TimePriorityQueue]] = {}
        self._bid_depth: VolumeMap = VolumeMap(Side.BUY)
        self._ask_depth: VolumeMap = VolumeMap(Side.SELL)
        self._event_bus = event_bus
        self._trade_ids = count()

        # Subscribe to relevant market events to keep state in sync
        event_bus.subscribe(TimestepTick, self._on_tick)

        logger.info("Initialised new OrderBook")

    # ================
    # == PUBLIC API ==
    # ================

    def place_order(self, order: OrderBase) -> list[Trade]:
        """
        Place an order into the order book.

        Attempts to match the order against the opposite side using price-time
        priority. Executes trades until the order is filled, no matching prices remain,
        or the opposite book is empty.

        Self-trade cancellation policy: Cancel Newest (CN). The incoming order may
        be partially filled against orders from other agents. If the order would
        then match against an existing order from the same agent, the remaining
        unfilled portion is cancelled and not added to the book.

        Remaining volume is added to the appropriate book.
        """
        logger.info("Placing order: %s", order)
        fills: list[Trade] = []
        original_order_size = order.size
        self_trade = False

        # Simplifies logic
        same_book = self._bid_side if order.side == Side.BUY else self._ask_side
        opposite_book = self._ask_side if order.side == Side.BUY else self._bid_side

        # While the order is not filled and there are orders on the opposite side of
        # the order book
        while order.size > 0 and len(opposite_book) > 0:
            # Get best order on opposite side of the book
            best_order = (
                self._get_best_ask() if order.side == Side.BUY else self._get_best_bid()
            )

            # Find out if there is a price match with the best order (on the opposite
            # side of the book)
            if isinstance(order, MarketOrder):
                price_match = True
            elif order.side == Side.BUY:
                price_match = best_order.price <= order.price
            else:
                price_match = best_order.price >= order.price

            # If no matching price, break out of the loop
            if not price_match:
                logger.info("No matching orders remaining")
                break

            # Self-trade protection policy (Cancel Newest)
            if order.agent_id == best_order.agent_id:
                logger.info("Self-trade detected, cancelling newest order")
                self_trade = True
                break

            # Otherwise execute the trade
            trade_price = best_order.price
            trade_volume = min(order.size, best_order.size)
            order_count_decrement = (
                1 if trade_volume == order.size and isinstance(order, LimitOrder) else 0
            )
            order.fill(trade_volume)
            best_order.fill(trade_volume)

            # Update the depth of the correct side of the order book
            if best_order.side == Side.BUY:
                self._bid_depth.decrement(
                    trade_price, trade_volume, order_count_decrement
                )
            else:
                self._ask_depth.decrement(
                    trade_price, trade_volume, order_count_decrement
                )

            # Save the trade
            new_trade = Trade(
                next(self._trade_ids),
                trade_price,
                trade_volume,<=
                self._clock,
                best_order.id,
                order.id,
                best_order.agent_id,
                order.agent_id,
                best_order.side,
                order.side,
            )
            fills.append(new_trade)

            # Emit an event to the MarketData and OrderBook classes
            self._event_bus.publish(TradeExecuted(new_trade))

            logger.info(
                "Executing order: %s for %d @ %s",
                best_order.id,
                trade_volume,
                trade_price,
            )

            # If the opposite order has been fulfilled, then remove it from the order
            # book
            if best_order.size == 0:
                logger.info("Order filled: %s", best_order.id)
                self.cancel_order(order_id=best_order.id, publish_events=False)

        # If the current order is a limit order and it has not been fully filled, then
        # add it as a partial order onto the order book
        volume_filled = original_order_size - order.size

        if isinstance(order, LimitOrder) and not self_trade:
            if order.size > 0:
                self._add_order_to_book(order, same_book)
                logger.info(
                    "Adding remaining order to the OrderBook: %s (filled %s/%s)",
                    order.id,
                    volume_filled,
                    original_order_size,
                )
            else:
                logger.info(
                    "Order filled: %s (filled %s/%s)",
                    order.id,
                    volume_filled,
                    original_order_size,
                )
        else:
            if order.size == original_order_size:
                logger.info(
                    "No depth on %s side of the order book, cancelling order: %s (filled %s/%s)",
                    order.side,
                    order.id,
                    volume_filled,
                    original_order_size,
                )
            elif order.size > 0:
                logger.info(
                    "Cancelling remaining order: %s (filled %s/%s)",
                    order.id,
                    volume_filled,
                    original_order_size,
                )
            else:
                logger.info(
                    "Order filled: %s (filled %s/%s)",
                    order.id,
                    volume_filled,
                    original_order_size,
                )

        # Emit an event to the MarketData class
        self._event_bus.publish(
            BBOUpdated(self._get_best_bid_view(), self._get_best_ask_view())
        )
        if settings.PUBLISH_ORDER_BOOK_DEPTH:
            self._event_bus.publish(
                VolumeUpdated(self._bid_depth.to_view(), self._ask_depth.to_view())
            )

        return fills

    # =================
    # == PRIVATE API ==
    # =================

    def _add_order_to_book(
        self, order: OrderBase, book: SortedDict[Money, TimePriorityQueue]
    ) -> None:
        """
        Add an unfilled order to the specified book.

        Creates a new price level if necessary, enqueues the order at the tail of the
        time-priority queue, and updates lookup maps.
        """
        logger.info("Adding order to OrderBook: %s (%s)", order.id, order.side)

        # Initialise dictionary key-value if necessary
        if order.price not in book:
            book[order.price] = TimePriorityQueue(order.side)

        # Add the order to the end of the queue
        node = book[order.price].enqueue(order)

        # Add the order to order_map
        self._order_map[order.id] = (node, book[order.price])

        volume_map = self._bid_depth if order.side == Side.BUY else self._ask_depth

        # Update the volume_map
        volume_map.increment(order.price, order.size, 1)

        logger.debug(
            "Updated volume: %s | orders: %d @ %s (%s)",
            volume_map.get_volume(order.price),
            volume_map.get_order_count(order.price),
            order.price,
            order.side,
        )

    def _get_best_bid(self) -> OrderBase:
        """
        Retrieve the highest-price buy order currently in the book, or None if the buy
        side of the book is currently empty.
        """
        if len(self._bid_side) == 0:
            return None
        return self._bid_side.peekitem(0)[1].peek_order()

    def _get_best_ask(self) -> OrderBase:
        """
        Retrieve the lowest-price sell order currently in the book, or None if the sell
        side of the book is currently empty.
        """
        if len(self._ask_side) == 0:
            return None
        return self._ask_side.peekitem(0)[1].peek_order()

    def _get_best_bid_view(self) -> TView | None:
        """
        Retrieve a read-only snapshot of the highest-price buy order currently in the
        book (for external use), or None if the buy side of the book is currently empty.
        """
        best_bid = self._get_best_bid()
        return None if best_bid is None else best_bid.to_view()

    def _get_best_ask_view(self) -> TView | None:
        """
        Retrieve a read-only snapshot of the lowest-price sell order currently in the
        book (for external use), or None if the sell side of the book is currently
        empty.
        """
        best_ask = self._get_best_ask()
        return None if best_ask is None else best_ask.to_view()

    def cancel_order(self, order_id: int, publish_events: bool = True) -> None:
        """
        Cancel an existing order in the book using its ID.

        Removes the order from the queue, updates volume maps, deletes empty price
        levels in the volume ma, and emits market data events.
        """
        if order_id not in self._order_map:
            return

        order_node, order_queue = self._order_map[order_id]
        order = order_node.value
        logger.info("Cancelling order: %s", order.id)

        # Delete from the queue
        order_queue.remove_node(order_node)

        # Remove volume
        if order.side == Side.BUY:
            self._bid_depth.decrement(order.price, order.size, 1)
        else:
            self._ask_depth.decrement(order.price, order.size, 1)

        # Delete the queue if its length == 0
        book = self._bid_side if order.side == Side.BUY else self._ask_side
        if len(book[order.price]) == 0:
            del book[order.price]

        # Delete from the order_map
        del self._order_map[order_id]

        # Emit an event to the MarketData class
        if publish_events:
            self._event_bus.publish(
                BBOUpdated(self._get_best_bid_view(), self._get_best_ask_view())
            )
            self._event_bus.publish(
                VolumeUpdated(self._bid_depth.to_view(), self._ask_depth.to_view())
            )

    def __str__(self) -> str:
        COL_WIDTH = 35

        buy_rows: list[str] = []
        sell_rows: list[str] = []

        # Collect sell orders (ascending prices)
        for price, queue in self._ask_side.items():
            node = queue._head.next
            while node is not None:
                order = node.value
                sell_rows.append(f"{order.size} @ {price} ({order.id[:8]})")
                node = node.next

        # Collect buy orders (descending prices)
        for price, queue in self._bid_side.items():
            node = queue._head.next
            while node is not None:
                order = node.value
                buy_rows.append(f"{order.size} @ {price} ({order.id[:8]})")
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

    # ====================
    # == EVENT HANDLERS ==
    # ====================

    def _on_tick(self, event: TimestepTick) -> None:
        """
        Handle a TimestepTick event.

        Sets the current value of the clock to be aligned with the value of the
        simulation clock.
        """
        self._clock = event.step
