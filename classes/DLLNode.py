from __future__ import annotations
from Order import Order


class DLLNode:
    """
    A node in a doubly linked list.

    Each node holds a reference to an Order value and pointers to the previous and next
    nodes in the list.
    """

    __slots__ = ("value", "next", "prev")

    def __init__(
        self,
        value: Order | None = None,
        prev: DLLNode | None = None,
        next: DLLNode | None = None,
    ):
        self.value = value
        self.prev = prev
        self.next = next

    # TODO: might have to implement more functions depending on the TimePriorityQueue class
