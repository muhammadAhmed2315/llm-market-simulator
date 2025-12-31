from typing import Protocol


class TimeView(Protocol):
    @property
    def time(self) -> int: ...


class Clock:
    def __init__(self) -> None:
        self._time: int = 0

    @property
    def time(self) -> int:
        return self._time

    def tick(self) -> None:
        self._time += 1

    def view(self) -> TimeView:
        return self


class ClockView:
    def __init__(self, time_view: TimeView) -> None:
        self._time_view = time_view

    @property
    def time(self) -> int:
        return self._time_view.time
