from __future__ import annotations

from utils.models.order import LimitOrder


class DLLNode:
    """
    A node in a doubly linked list.

    Each node holds a reference to a LimitOrder value and pointers to the previous and next
    nodes in the list.
    """

    __slots__ = ("value", "prev", "next")

    def __init__(
        self,
        value: LimitOrder | None = None,
        prev: DLLNode | None = None,
        next: DLLNode | None = None,
    ):
        self.value = value
        self.prev = prev
        self.next = next

    def __str__(self) -> str:
        if self.value is None:
            return "DLLNode(Empty)"

        return f"DLLNode({str(self.value)})"
