import pytest
import re

from market_engine.datastructures.TimePriorityQueue import TimePriorityQueue
from market_engine.datastructures.DLLNode import DLLNode
from market_engine.models.Order import Order
from market_engine.models.Money import Money
from market_engine.models.Side import Side


def test_time_priority_queue_valid_constructor() -> None:
    """The constructor creates a valid TimePriorityQueue."""
    new_list = TimePriorityQueue(Side.BUY)
    assert len(new_list) == 0
    assert new_list._head == new_list._tail
    assert isinstance(new_list._head, DLLNode)


def test_single_enqueue_dequeue() -> None:
    """The TimePriorityQueue class can handle a single enqueue and dequeue."""
    new_list = TimePriorityQueue(Side.BUY)
    order = Order(1, Money(1), Side.BUY)

    # Test no initial node
    assert new_list.peek_node() is None
    assert new_list.peek_order() is None

    # Test enqueueing an order works
    new_list.enqueue(order)
    assert len(new_list) == 1
    assert new_list.peek_order() == order
    assert new_list.peek_node().value == order
    assert len(new_list) == 1

    # Test dequeueing an order works
    node = new_list.dequeue()
    assert node.value == order
    assert node.prev is None
    assert node.next is None
    assert len(new_list) == 0
    assert new_list._head.value == new_list._tail.value

    # Test that dequeueing again doesn't work
    assert new_list.dequeue() is None
    assert len(new_list) == 0
    assert new_list._head.value == new_list._tail.value
    assert new_list.peek_node() is None


def test_invalid_enqueue() -> None:
    """
    The TimePriorityQueue class only stores orders from the same side of the order book.
    """
    # TPQ only stores SELL orders
    new_list = TimePriorityQueue(Side.SELL)
    invalid_order = Order(1, Money(1), Side.BUY)
    with pytest.raises(ValueError):
        new_list.enqueue(invalid_order)

    # TPQ only stores BUY orders
    new_list = TimePriorityQueue(Side.BUY)
    invalid_order = Order(1, Money(1), Side.SELL)
    with pytest.raises(ValueError):
        new_list.enqueue(invalid_order)


def test_multiple_enqueue_dequeue() -> None:
    """The TimePriorityQueue class can handle multiple enqueues and dequeues."""
    new_list = TimePriorityQueue(Side.SELL)
    valid_order_one = Order(1, Money(1), Side.SELL)
    valid_order_two = Order(2, Money(2), Side.SELL)

    # Enqueue two orders and validate them
    new_list.enqueue(valid_order_one)
    new_list.enqueue(valid_order_two)

    assert len(new_list) == 2
    assert new_list._head != new_list._tail
    assert new_list._head.next.value == valid_order_one
    assert new_list._tail.value == valid_order_two

    # Dequeue the first order
    new_list.dequeue()
    assert len(new_list) == 1
    assert new_list._head != new_list._tail
    assert new_list._head.next.value == valid_order_two
    assert new_list._tail.value == valid_order_two

    # Dequeue the second order
    new_list.dequeue()
    assert len(new_list) == 0
    assert new_list._head == new_list._tail


def test_remove_node() -> None:
    """The TimePriorityQueue class can handle the removal of specific nodes."""
    new_list = TimePriorityQueue(Side.BUY)
    order_one = Order(1, Money(1), Side.BUY)
    order_two = Order(2, Money(2), Side.BUY)
    order_three = Order(3, Money(3), Side.BUY)

    # Save dummy and tail pointers for later
    original_head = new_list._head
    original_tail = new_list._tail

    # Enqueue three orders
    new_list.enqueue(order_one)
    new_list.enqueue(order_two)
    new_list.enqueue(order_three)

    # Get the DLLNode of every order
    node_one = new_list._head.next
    node_two = node_one.next
    node_three = node_two.next

    # Remove the second order
    new_node_two = new_list.remove_node(node_two)
    assert len(new_list) == 2
    assert new_list._head.next.next == node_three
    assert new_node_two.prev is None
    assert new_node_two.next is None

    # Remove the first order
    new_node_one = new_list.remove_node(node_one)
    assert len(new_list) == 1
    assert new_list._head.next == node_three
    assert new_node_one.prev is None
    assert new_node_one.next is None

    # Remove the third order
    new_node_three = new_list.remove_node(node_three)
    assert len(new_list) == 0
    assert new_node_three.prev is None
    assert new_node_three.next is None

    # Check head and tail pointers
    assert new_list._head == original_head
    assert new_list._tail == original_tail


def test_str() -> None:
    """Verify that TimePriorityQueue objects return the correct string representation."""
    new_list = TimePriorityQueue(Side.SELL)
    order_one = Order(1, Money(1), Side.SELL)
    order_two = Order(2, Money(2), Side.SELL)

    new_list.enqueue(order_one)
    new_list.enqueue(order_two)

    pattern = (
        r"TPQ\(Side\.SELL, size=2\): "
        r"\[Side\.SELL Order: 1 @ Money\(1\) \([a-z0-9]{8}\), "
        r"Side\.SELL Order: 2 @ Money\(2\) \([a-z0-9]{8}\)\]"
    )
    assert re.fullmatch(pattern, str(new_list)) is not None

    new_list.dequeue()
    pattern = (
        r"TPQ\(Side\.SELL, size=1\): "
        r"\[Side\.SELL Order: 2 @ Money\(2\) \([a-z0-9]{8}\)\]"
    )
    assert re.fullmatch(pattern, str(new_list)) is not None

    new_list.dequeue()
    assert str(new_list) == "TPQ(Side.SELL, size=0): []"
