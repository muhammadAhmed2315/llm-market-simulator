import pytest

from utils.clock import Clock


# ==============================
# VALID TESTS
# ==============================
def test_clock_initializes_at_zero() -> None:
    """Verify that Clock initializes with time set to zero by default."""
    clock = Clock()
    assert clock.now == 0

    clock.tick()
    assert clock.now == 1


def test_clock_initializes_with_custom_time() -> None:
    """Verify that Clock initializes with the specified custom initial time."""
    clock = Clock(10)
    assert clock.now == 10

    clock.tick()
    assert clock.now == 11


def test_clock_view_reflects_clock_state() -> None:
    """Verify that ClockView reflects the current state of the Clock."""
    clock = Clock()
    clock_view = clock.get_clock_view()

    assert clock.now == 0
    assert clock_view.now == 0

    clock.tick()
    assert clock.now == 1
    assert clock_view.now == 1


def test_clock_view_reflects_custom_initial_time() -> None:
    """Verify that ClockView reflects a Clock initialized with custom initial time."""
    clock = Clock(10)
    clock_view = clock.get_clock_view()

    assert clock.now == 10
    assert clock_view.now == 10

    clock.tick()
    assert clock.now == 11
    assert clock_view.now == 11


def test_multiple_clock_views_stay_synchronized() -> None:
    """Verify that multiple ClockView instances remain synchronized with the Clock."""
    clock = Clock()
    cv_one = clock.get_clock_view()
    cv_two = clock.get_clock_view()

    assert clock.now == 0
    assert cv_one.now == 0
    assert cv_two.now == 0

    clock.tick()
    assert clock.now == 1
    assert cv_one.now == 1
    assert cv_two.now == 1


def test_multiple_clock_views_synchronized_with_custom_initial_time() -> None:
    """Verify that multiple ClockView instances stay synchronized with a custom-initialized Clock."""
    clock = Clock(15)
    cv_one = clock.get_clock_view()
    cv_two = clock.get_clock_view()

    assert clock.now == 15
    assert cv_one.now == 15
    assert cv_two.now == 15

    clock.tick()
    assert clock.now == 16
    assert cv_one.now == 16
    assert cv_two.now == 16


# ==============================
# INVALID TESTS
# ==============================
def test_clock_rejects_non_integer_initial_time() -> None:
    """Verify that Clock raises TypeError when initialized with non-integer values."""
    with pytest.raises(TypeError):
        Clock(20.0)

    with pytest.raises(TypeError):
        Clock(True)

    with pytest.raises(TypeError):
        Clock("10")

    with pytest.raises(TypeError):
        Clock(None)

    with pytest.raises(TypeError):
        Clock([])


def test_clock_rejects_negative_initial_time() -> None:
    """Verify that Clock raises ValueError when initialized with negative values."""
    with pytest.raises(ValueError):
        Clock(-1)

    with pytest.raises(ValueError):
        Clock(-100)
