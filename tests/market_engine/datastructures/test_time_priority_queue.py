import pytest

from market_engine.datastructures.dll_node import DLLNode
from market_engine.datastructures.time_priority_queue import TimePriorityQueue
from utils.models.money import Money
from utils.models.order import LimitOrder
from utils.models.side import Side


def test_time_priority_queue_valid_constructor() -> None:
    new_list = TimePriorityQueue(Side.BUY)
    assert len(new_list) == 0
    assert new_list._head == new_list._tail
    assert isinstance(new_list._head, DLLNode)


def test_single_enqueue_dequeue() -> None:
    new_list = TimePriorityQueue(Side.BUY)
    order = LimitOrder(1, Money(1), Side.BUY, 0, "")

    assert new_list.peek_node() is None
    assert new_list.peek_order() is None

    new_list.enqueue(order)
    assert len(new_list) == 1
    assert new_list.peek_order() == order
    assert new_list.peek_node().value == order
    assert len(new_list) == 1

    node = new_list.dequeue()
    assert node.value == order
    assert node.prev is None
    assert node.next is None
    assert len(new_list) == 0
    assert new_list._head.value == new_list._tail.value

    assert new_list.dequeue() is None
    assert len(new_list) == 0
    assert new_list._head.value == new_list._tail.value
    assert new_list.peek_node() is None


def test_invalid_enqueue() -> None:
    new_list = TimePriorityQueue(Side.SELL)
    invalid_order = LimitOrder(1, Money(1), Side.BUY, 0, "")
    with pytest.raises(ValueError):
        new_list.enqueue(invalid_order)

    new_list = TimePriorityQueue(Side.BUY)
    invalid_order = LimitOrder(1, Money(1), Side.SELL, 0, "")
    with pytest.raises(ValueError):
        new_list.enqueue(invalid_order)


def test_multiple_enqueue_dequeue() -> None:
    new_list = TimePriorityQueue(Side.SELL)
    valid_order_one = LimitOrder(1, Money(1), Side.SELL, 0, "")
    valid_order_two = LimitOrder(2, Money(2), Side.SELL, 0, "")

    new_list.enqueue(valid_order_one)
    new_list.enqueue(valid_order_two)

    assert len(new_list) == 2
    assert new_list._head != new_list._tail
    assert new_list._head.next.value == valid_order_one
    assert new_list._tail.value == valid_order_two

    new_list.dequeue()
    assert len(new_list) == 1
    assert new_list._head != new_list._tail
    assert new_list._head.next.value == valid_order_two
    assert new_list._tail.value == valid_order_two

    new_list.dequeue()
    assert len(new_list) == 0
    assert new_list._head == new_list._tail


def test_remove_node() -> None:
    new_list = TimePriorityQueue(Side.BUY)
    order_one = LimitOrder(1, Money(1), Side.BUY, 0, "")
    order_two = LimitOrder(2, Money(2), Side.BUY, 0, "")
    order_three = LimitOrder(3, Money(3), Side.BUY, 0, "")

    original_head = new_list._head
    original_tail = new_list._tail

    new_list.enqueue(order_one)
    new_list.enqueue(order_two)
    new_list.enqueue(order_three)

    node_one = new_list._head.next
    node_two = node_one.next
    node_three = node_two.next

    new_node_two = new_list.remove_node(node_two)
    assert len(new_list) == 2
    assert new_list._head.next.next == node_three
    assert new_node_two.prev is None
    assert new_node_two.next is None

    new_node_one = new_list.remove_node(node_one)
    assert len(new_list) == 1
    assert new_list._head.next == node_three
    assert new_node_one.prev is None
    assert new_node_one.next is None

    new_node_three = new_list.remove_node(node_three)
    assert len(new_list) == 0
    assert new_node_three.prev is None
    assert new_node_three.next is None

    assert new_list._head == original_head
    assert new_list._tail == original_tail
