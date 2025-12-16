from __future__ import annotations
from classes.Order import Order


class DLLNode:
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
