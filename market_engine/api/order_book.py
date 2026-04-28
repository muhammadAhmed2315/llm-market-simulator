import logging
from itertools import count

from sortedcontainers import SortedDict

from utils.events.event_bus import EventBus
from utils.events.event_types import (BBAUpdated, TimestepTick, TradeExecuted,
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
    Limit order book supporting price-time priority matching.

    Maintains separate bid and ask books, matches incoming orders, tracks resting
    orders by ID, and aggregates volume per price level.
    """

    def __init__(self, event_bus: EventBus, clock: int = 0):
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

        event_bus.subscribe(TimestepTick, self._on_tick)

        logger.info("Initialised new OrderBook")

    def place_order(self, order: OrderBase) -> list[Trade]:
        """
        Place an order into the order book and return any resulting trades.

        Matches against the opposite side in price-time priority until the order is
        filled, no crossing prices remain, or the opposite book is empty. Any unfilled
        remainder of a limit order rests on the book; unfilled market-order volume is
        discarded.

        Self-trade prevention uses Cancel Newest: if an incoming order would match a
        resting order from the same agent, matching stops and the remaining incoming
        volume is cancelled rather than added to the book.
        """
        logger.info("Placing order: %s", order)
        fills: list[Trade] = []
        original_order_size = order.size
        self_trade = False

        same_book = self._bid_side if order.side == Side.BUY else self._ask_side
        opposite_book = self._ask_side if order.side == Side.BUY else self._bid_side

        while order.size > 0 and len(opposite_book) > 0:
            best_order = (
                self._get_best_ask() if order.side == Side.BUY else self._get_best_bid()
            )

            if isinstance(order, MarketOrder):
                price_match = True
            elif order.side == Side.BUY:
                price_match = best_order.price <= order.price
            else:
                price_match = best_order.price >= order.price

            if not price_match:
                logger.info("No matching orders remaining")
                break

            if order.agent_id == best_order.agent_id:
                logger.info("Self-trade detected, cancelling newest order")
                self_trade = True
                break

            trade_price = best_order.price
            trade_volume = min(order.size, best_order.size)
            order.fill(trade_volume)
            best_order.fill(trade_volume)

            # Remove the traded volume from the resting side's depth. The order count
            # is left alone here: if the resting order is fully filled,
            # cancel_order() below removes it from the book and decrements the count.
            if best_order.side == Side.BUY:
                self._bid_depth.decrement(trade_price, trade_volume, 0)
            else:
                self._ask_depth.decrement(trade_price, trade_volume, 0)

            new_trade = Trade(
                next(self._trade_ids),
                trade_price,
                trade_volume,
                self._clock,
                best_order.id,
                order.id,
                best_order.agent_id,
                order.agent_id,
                best_order.side,
                order.side,
            )
            fills.append(new_trade)

            self._event_bus.publish(TradeExecuted(new_trade))

            logger.info(
                "Executing order: %s for %d @ %s",
                best_order.id,
                trade_volume,
                trade_price,
            )

            if best_order.size == 0:
                logger.info("Order filled: %s", best_order.id)
                self.cancel_order(order_id=best_order.id, publish_events=False)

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

        self._event_bus.publish(
            BBAUpdated(self._get_best_bid_view(), self._get_best_ask_view())
        )
        if settings.PUBLISH_ORDER_BOOK_DEPTH:
            self._event_bus.publish(
                VolumeUpdated(self._bid_depth.to_view(), self._ask_depth.to_view())
            )

        return fills

    def _add_order_to_book(
        self, order: OrderBase, book: SortedDict[Money, TimePriorityQueue]
    ) -> None:
        """Add a resting limit order to `book` and update lookup and depth maps."""
        logger.info("Adding order to OrderBook: %s (%s)", order.id, order.side)

        if order.price not in book:
            book[order.price] = TimePriorityQueue(order.side)

        node = book[order.price].enqueue(order)
        self._order_map[order.id] = (node, book[order.price])

        volume_map = self._bid_depth if order.side == Side.BUY else self._ask_depth

        volume_map.increment(order.price, order.size, 1)

        logger.debug(
            "Updated volume: %s | orders: %d @ %s (%s)",
            volume_map.get_volume(order.price),
            volume_map.get_order_count(order.price),
            order.price,
            order.side,
        )

    def _get_best_bid(self) -> OrderBase | None:
        if len(self._bid_side) == 0:
            return None
        return self._bid_side.peekitem(0)[1].peek_order()

    def _get_best_ask(self) -> OrderBase | None:
        if len(self._ask_side) == 0:
            return None
        return self._ask_side.peekitem(0)[1].peek_order()

    def _get_best_bid_view(self) -> TView | None:
        best_bid = self._get_best_bid()
        return None if best_bid is None else best_bid.to_view()

    def _get_best_ask_view(self) -> TView | None:
        best_ask = self._get_best_ask()
        return None if best_ask is None else best_ask.to_view()

    def cancel_order(self, order_id: int, publish_events: bool = True) -> None:
        """
        Cancel a resting order by ID, if present.

        Args:
            order_id: ID of the order to cancel; unknown IDs are ignored.
            publish_events: Whether to emit BBA and depth updates (False when
                called internally during matching, which publishes once at the end).
        """
        if order_id not in self._order_map:
            return

        order_node, order_queue = self._order_map[order_id]
        order = order_node.value
        logger.info("Cancelling order: %s", order.id)

        order_queue.remove_node(order_node)

        if order.side == Side.BUY:
            self._bid_depth.decrement(order.price, order.size, 1)
        else:
            self._ask_depth.decrement(order.price, order.size, 1)

        book = self._bid_side if order.side == Side.BUY else self._ask_side
        if len(book[order.price]) == 0:
            del book[order.price]

        del self._order_map[order_id]

        if publish_events:
            self._event_bus.publish(
                BBAUpdated(self._get_best_bid_view(), self._get_best_ask_view())
            )
            if settings.PUBLISH_ORDER_BOOK_DEPTH:
                self._event_bus.publish(
                    VolumeUpdated(self._bid_depth.to_view(), self._ask_depth.to_view())
                )

    def __str__(self) -> str:
        COL_WIDTH = 35

        buy_rows: list[str] = []
        sell_rows: list[str] = []

        for price, queue in self._ask_side.items():
            node = queue.peek_node()
            while node is not None:
                order = node.value
                sell_rows.append(f"{order.size} @ {price} ({order.id})")
                node = node.next

        for price, queue in self._bid_side.items():
            node = queue.peek_node()
            while node is not None:
                order = node.value
                buy_rows.append(f"{order.size} @ {price} ({order.id})")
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
            lines.append(f"| {buy:<{COL_WIDTH - 1}}| {sell:<{COL_WIDTH - 1}}|")

        lines.append(border)
        return "\n".join(lines)

    def _on_tick(self, event: TimestepTick) -> None:
        """Sync the order book clock with the simulation timestep."""
        self._clock = event.step
