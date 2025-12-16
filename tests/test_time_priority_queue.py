import pytest
from classes.TimePriorityQueue import TimePriorityQueue
from classes.DLLNode import DLLNode
from classes.Order import Order
from classes.Money import Money
from classes.Side import Side


def test_time_priority_queue_valid_constructor():
    """The constructor creates a valid TimePriorityQueue."""
    new_list = TimePriorityQueue(Side.BUY)
    assert len(new_list) == 0
    assert new_list._head == new_list._tail
    assert isinstance(new_list._head, DLLNode)


def test_single_enqueue_dequeue():
    """The TimePriorityQueue class can handle a single enqueue and dequeue."""
    new_list = TimePriorityQueue(Side.BUY)
    order = Order(1, Money(1), Side.BUY)
    new_list.enqueue(order)
    assert len(new_list) == 1
    assert new_list._head.value != order
    assert new_list._tail.value == order

    assert new_list.peek().value == order
    assert len(new_list) == 1

    assert new_list.dequeue().value == order
    assert len(new_list) == 0
    assert new_list._head.value == new_list._tail.value

    assert new_list.dequeue() == None
    assert len(new_list) == 0
    assert new_list._head.value == new_list._tail.value

    assert new_list.peek() == None


def test_invalid_enqueue():
    """
    The TimePriorityQueue class only stores orders from the same side of the order book.
    """
    new_list = TimePriorityQueue(Side.SELL)
    invalid_order = Order(1, Money(1), Side.BUY)
    with pytest.raises(ValueError):
        new_list.enqueue(invalid_order)

    new_list = TimePriorityQueue(Side.BUY)
    invalid_order = Order(1, Money(1), Side.SELL)
    with pytest.raises(ValueError):
        new_list.enqueue(invalid_order)


def test_multiple_enqueue_dequeue():
    """The TimePriorityQueue class can handle multiple enqueues and dequeues."""
    new_list = TimePriorityQueue(Side.SELL)
    valid_order_one = Order(1, Money(1), Side.SELL)
    valid_order_two = Order(2, Money(2), Side.SELL)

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
