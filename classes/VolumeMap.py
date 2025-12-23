from dataclasses import dataclass
from sortedcontainers import SortedDict
from .Money import Money
from .Side import Side


@dataclass
class VolumeStats:
    total_volume: int = 0
    order_count: int = 0


class VolumeMap:
    def __init__(self, side: Side) -> None:
        self._volume_map: SortedDict[Money, VolumeStats] = SortedDict()
        self.side = side

    def get_volume(self, money: Money) -> int:
        return self._volume_map[money].total_volume if money in self._volume_map else 0

    def get_order_count(self, money: Money) -> int:
        return self._volume_map[money].order_count if money in self._volume_map else 0

    def increment(self, money: Money, volume: int, order_count: int) -> None:
        if money not in self._volume_map:
            self._volume_map[money] = VolumeStats()

        self._volume_map[money].total_volume += volume
        self._volume_map[money].order_count += order_count

    def decrement(self, money: Money, volume: int, order_count: int) -> None:
        if money not in self._volume_map:
            return

        self._volume_map[money].total_volume -= volume
        self._volume_map[money].order_count -= order_count

        if (
            self._volume_map[money].total_volume == 0
            and self._volume_map[money].order_count == 0
        ):
            del self._volume_map[money]

    def __str__(self) -> str:
        if not self._volume_map:
            return f"VolumeMap(side={self.side})"

        lines = [f"VolumeMap(side={self.side},"]
        for money, stats in self._volume_map.items():
            lines.append(
                f"  {money}: volume={stats.total_volume}, orders={stats.order_count}"
            )
        lines.append(")")

        return "\n".join(lines)
