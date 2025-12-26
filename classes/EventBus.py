from collections import defaultdict
from typing import Callable, Type, Any


class EventBus:
    """
    A simple synchronous event bus implementation.

    The EventBus allows functions (handlers) to subcribe to specific event types and be
    notified and executed when an event of that type is published.
    """

    def __init__(self) -> None:
        self._subscribers: dict[Type, list[Callable]] = defaultdict(list)

    def subscribe(self, event_type: Type, handler: Callable) -> None:
        """
        Subscribe a handler function to a specific event type.

        When an event of the given type is published, the handler will be invoked with
        the event instance as its only argument.
        """
        self._subscribers[event_type].append(handler)

    def publish(self, event: Any) -> None:
        """
        Publish an event to all subscribed handlers.

        All handlers subscribed to the type of the given event will be executed
        synchronously, in the order they were registered.
        """
        for handler in self._subscribers[type(event)]:
            handler(event)
