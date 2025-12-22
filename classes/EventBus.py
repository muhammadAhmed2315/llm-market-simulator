from collections import defaultdict
from typing import Callable, Type, Any


class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[Type, list[Callable]] = defaultdict(list)

    def subscribe(self, event_type: Type, handler: Callable) -> None:
        self._subscribers[event_type].append(handler)

    def publish(self, event: Any) -> None:
        for handler in self._subscribers[type(event)]:
            handler(event)
