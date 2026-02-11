from utils.models.order import LimitOrder
from utils.models.side import Side

from .dll_node import DLLNode


class TimePriorityQueue:
    """
    A FIFO queue used to maintain the time prioroity for orders on a single side.

    Internally implemented as a doubly linked list with a sentinel head node. The
    sentinel head remains static to simplify boundary conditions, while the tail
    pointer is updated dynamicalyl to track the most recently added node.
    """

    __slots__ = ("_head", "_tail", "_length", "_side")

    def __init__(self, side: Side):
        """
        Initialise an empty time-priority queue for a given side.

        :param side: The trading side this queue is bound to; only orders of this side may be enqueued.
        """
        self._head = DLLNode()
        self._tail = self._head
        self._length = 0
        self._side = side

    def __len__(self) -> int:
        return self._length

    def enqueue(self, order: LimitOrder) -> DLLNode:
        """
        Adds an order to the end of the queue.

        Orders must match the queue's side; otherwise, a ValueError is raised.
        """
        # Validate that the order matches the queue's side, else raise a ValueError
        if order.side != self._side:
            raise ValueError(
                f"order side ({order.side}) does not match queue side ({self._side})"
            )

        # Create a DLLNode from the order, and add this node to the end of the doubly
        # linked list
        node = DLLNode(order)
        self._tail.next = node
        node.prev = self._tail
        self._tail = node
        self._length += 1

        return node

    def dequeue(self) -> DLLNode | None:
        """
        Remove and return the oldest order node from the queue (i.e., the node at the
        front of the queue), or None if the queue is empty.
        """
        if self._length == 0:
            return None

        node = self._head.next

        self._head.next = node.next
        if self._head.next:
            self._head.next.prev = self._head
        self._length -= 1

        if self._length == 0:
            self._tail = self._head

        # Clear the removed node's pointers
        node.prev = None
        node.next = None

        return node

    def peek_node(self) -> DLLNode | None:
        """
        Returns the oldest order node (i.e., the node at the front of the queue)
        without removing it, or None if the queue is empty.
        """
        if self._length == 0:
            return None
        return self._head.next

    def peek_order(self) -> LimitOrder | None:
        """
        Returns the oldest order (i.e., the value of the order at the front of the
        queue) without removing it, or None if the queue is empty.
        """
        if self._length == 0:
            return None
        return self._head.next.value

    def remove_node(self, order_node: DLLNode) -> DLLNode:
        """
        Remove a specific node from the queue.

        Handles all internal pointer updates, decrements queue length, and returns the
        removed node with its pointers cleared.
        """
        # Remove previous and next node's pointers to order_node
        order_node.prev.next = order_node.next
        if order_node.next:
            order_node.next.prev = order_node.prev

        # Update tail if necessary
        if self._tail == order_node:
            self._tail = order_node.prev

        # Clear the node's pointers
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
