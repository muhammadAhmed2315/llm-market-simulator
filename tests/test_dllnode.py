from market_engine.datastructures.DLLNode import DLLNode
from market_engine.models.Order import Order
from market_engine.models.Money import Money
from market_engine.models.Side import Side


def test_str_valid_order() -> None:
    """Verify that a DLLNode containing an Order returns a formatted string including Order details."""
    order = Order(100, Money(100), Side.BUY)
    node = DLLNode(order)
    assert str(node).startswith("DLLNode(Side.BUY Order: 100 @ Money(100) (")


def test_str_no_order() -> None:
    """Verify that an empty DLLNode returns a specific 'Empty' string representation."""
    node = DLLNode()
    assert str(node) == "DLLNode(Empty)"
