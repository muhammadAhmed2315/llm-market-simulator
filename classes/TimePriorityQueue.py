from classes.DLLNode import DLLNode
from classes.Order import Order
from classes import Side


class TimePriorityQueue:
    def __init__(self, side: Side):
        self._head = DLLNode()
        self._tail = self._head
        self._length = 0
        self._side = side

    def __len__(self) -> int:
        return self._length

    def enqueue(self, order: Order) -> None:
        if order.side != self._side:
            raise ValueError(
                f"order side ({order.side}) does not match queue side ({self._side})"
            )

        node = DLLNode(order)
        self._tail.next = node
        node.prev = self._tail
        self._tail = node
        self._length += 1

    def dequeue(self) -> DLLNode | None:
        if self._length == 0:
            return None

        node = self._head.next

        self._head.next = node.next
        if self._head.next:
            self._head.next.prev = self._head
        self._length -= 1

        if self._length == 0:
            self._tail = self._head

        return node

    def peek(self) -> DLLNode | None:
        if self._length == 0:
            return None
        return self._head.next
