from dataclasses import dataclass
from collections import defaultdict
from .Money import Money
from .Side import Side


@dataclass
class VolumeStats:
    total_volume: int = 0
    order_count: int = 0


class VolumeMap:
    def __init__(self) -> None:
        self._volume_map: dict[tuple[Money, Side], VolumeStats] = defaultdict(
            VolumeStats
        )

    def get_volume(self, money: Money, side: Side) -> int:
        return self._volume_map[(money, side)].total_volume

    def get_order_count(self, money: Money, side: Side) -> int:
        return self._volume_map[(money, side)].order_count

    def increment(
        self, money: Money, side: Side, volume: int, order_count: int
    ) -> None:
        key = (money, side)
        self._volume_map[key].total_volume += volume
        self._volume_map[key].order_count += order_count

    def decrement(
        self, money: Money, side: Side, volume: int, order_count: int
    ) -> None:
        key = (money, side)
        if key not in self._volume_map:
            return

        self._volume_map[key].total_volume -= volume
        self._volume_map[key].order_count -= order_count

        if (
            self._volume_map[key].total_volume == 0
            and self._volume_map[key].order_count == 0
        ):
            del self._volume_map[key]
