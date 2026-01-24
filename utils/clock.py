from typing import Protocol


class TimeView(Protocol):
    @property
    def time(self) -> int: ...


class Clock:
    def __init__(self, initial_time: int = 0) -> None:
        self._time = initial_time

    @property
    def time(self) -> int:
        return self._time

    def tick(self) -> None:
        self._time += 1

    def get_clock_view(self) -> TimeView:
        return ClockView(self)


class ClockView:
    def __init__(self, time_view: TimeView) -> None:
        self._time_view = time_view

    @property
    def time(self) -> int:
        return self._time_view.time
