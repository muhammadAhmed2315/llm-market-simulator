from utils.models.order import LimitOrder
from utils.models.side import Side

from .dll_node import DLLNode


class TimePriorityQueue:
    """
    FIFO queue maintaining time priority for limit orders at a single price level.

    Implemented as a doubly linked list with a static sentinel head node to
    simplify boundary handling and a tail pointer tracking the newest node.
    """

    __slots__ = ("_head", "_tail", "_length", "_side")

    def __init__(self, side: Side):
        """Initialise an empty queue bound to `side`; only orders on this side may be enqueued."""
        self._head = DLLNode()
        self._tail = self._head
        self._length = 0
        self._side = side

    def __len__(self) -> int:
        return self._length

    def enqueue(self, order: LimitOrder) -> DLLNode:
        """Add `order` to the back of the queue, raising ValueError if its side does not match."""
        if order.side != self._side:
            raise ValueError(
                f"order side ({order.side}) does not match queue side ({self._side})"
            )

        node = DLLNode(order)
        self._tail.next = node
        node.prev = self._tail
        self._tail = node
        self._length += 1

        return node

    def dequeue(self) -> DLLNode | None:
        """Remove and return the oldest order node at the front of the queue, or None if empty."""
        if self._length == 0:
            return None

        node = self._head.next

        self._head.next = node.next
        if self._head.next:
            self._head.next.prev = self._head
        self._length -= 1

        if self._length == 0:
            self._tail = self._head

        node.prev = None
        node.next = None

        return node

    def peek_node(self) -> DLLNode | None:
        """Return the oldest order node without removing it, or None if empty."""
        if self._length == 0:
            return None
        return self._head.next

    def peek_order(self) -> LimitOrder | None:
        """Return the oldest order without removing it, or None if empty."""
        if self._length == 0:
            return None
        return self._head.next.value

    def remove_node(self, order_node: DLLNode) -> DLLNode:
        """Remove `order_node` from the queue and return it with its links cleared."""
        order_node.prev.next = order_node.next
        if order_node.next:
            order_node.next.prev = order_node.prev

        if self._tail == order_node:
            self._tail = order_node.prev

        order_node.prev = None
        order_node.next = None

        self._length -= 1

        return order_node

    def __str__(self) -> str:
        orders = []
        current = self._head.next
        while current:
            orders.append(str(current.value))
            current = current.next
        return f"TPQ({self._side}, size={self._length}): [" + ", ".join(orders) + "]"
