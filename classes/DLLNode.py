from __future__ import annotations
from classes import Order


class DLLNode:
    __slots__ = ("value", "next", "prev")

    def __init__(self, value: Order, prev: DLLNode = None, next: DLLNode = None):
        # TODO: this check may not be necessary depending on the TimePriorityQueue class
        if not isinstance(value, Order):
            raise ValueError(
                f"value must be of type DLLNode, not {type(value).__name__}"
            )

        self.value = value
        self.prev = prev
        self.next = next

    # TODO: might have to implement more functions depending on the TimePriorityQueue class
