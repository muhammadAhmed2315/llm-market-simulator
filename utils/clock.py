from typing import Protocol


class TimeView(Protocol):
    @property
    def now(self) -> int: ...


class Clock:
    def __init__(self, initial_time: int = 0) -> None:
        if not isinstance(initial_time, int) or isinstance(initial_time, bool):
            raise TypeError("initial_time must be an int")
        if initial_time < 0:
            raise ValueError("initial_time must be non-negative")

        self._time = initial_time

    @property
    def now(self) -> int:
        return self._time

    def tick(self) -> None:
        self._time += 1

    def get_clock_view(self) -> TimeView:
        return ClockView(self)


class ClockView:
    def __init__(self, time_view: TimeView) -> None:
        self._time_view = time_view

    @property
    def now(self) -> int:
        return self._time_view.now
