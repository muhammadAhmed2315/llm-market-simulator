from collections import defaultdict
from typing import Any, Callable, Type


class EventBus:
    """Simple synchronous publish/subscribe event bus."""

    def __init__(self) -> None:
        self._subscribers: dict[Type, list[Callable]] = defaultdict(list)

    def subscribe(self, event_type: Type, handler: Callable) -> None:
        """Register `handler` to be called when an event of type `event_type` is published."""
        self._subscribers[event_type].append(handler)

    def publish(self, event: Any) -> None:
        """Invoke all handlers registered for `type(event)` synchronously in registration order."""
        for handler in self._subscribers[type(event)]:
            handler(event)
