from dataclasses import dataclass
from itertools import islice
from types import MappingProxyType
from typing import Mapping

from sortedcontainers import SortedDict

from config import settings
from utils.models.money import Money
from utils.models.side import Side


# -----------------------------
# Internal (mutable) stats
# -----------------------------
@dataclass(slots=True)
class _MutableVolumeStats:
    """
    Internal mutable volume details for a single price level.

    Used by VolumeMap to store and update volume and order counts.

    Attributes:
        total_volume (int): Cumulative volume at this price level.
        order_count (int): Number of orders at this price level.
    """

    total_volume: int = 0
    order_count: int = 0


# -----------------------------
# External (immutable) stats
# -----------------------------
@dataclass(frozen=True, slots=True)
class VolumeStats:
    """
    Immutable volume details for a single price level.

    Used in read-only snapshots of VolumeMap.

    Attributes:
        total_volume (int): Cumulative volume at this price level.
        order_count (int): Number of orders at this price level.
    """

    total_volume: int
    order_count: int


from typing import TypeAlias

VolumeMapView: TypeAlias = Mapping[Money, VolumeStats]


class VolumeMap:
    __slots__ = ("_volume_map", "_side")

    def __init__(self, side: Side) -> None:
        """Create a volume map for a specific market side."""
        self._volume_map: SortedDict[Money, _MutableVolumeStats] = SortedDict(
            lambda x: -x.amount if side == Side.BUY else x.amount
        )
        self._side = side

    def get_volume(self, money: Money) -> int:
        """Return total volume at the given price level, or 0 if absent."""
        return self._volume_map[money].total_volume if money in self._volume_map else 0

    def get_order_count(self, money: Money) -> int:
        """Return number of orders at the given price level, or 0 if absent."""
        return self._volume_map[money].order_count if money in self._volume_map else 0

    def increment(self, money: Money, volume: int, order_count: int) -> None:
        """Increase volume and order count at the given price level."""
        try:
            stats = self._volume_map[money]
        except KeyError:
            stats = _MutableVolumeStats()
            self._volume_map[money] = stats
        stats.total_volume += volume
        stats.order_count += order_count

    def decrement(self, money: Money, volume: int, order_count: int) -> None:
        """Decrease volume and order count at the given price level, removing it if empty."""
        if money not in self._volume_map:
            return

        stats = self._volume_map[money]
        stats.total_volume -= volume
        stats.order_count -= order_count

        if stats.total_volume == 0 and stats.order_count == 0:
            del self._volume_map[money]

    def to_view(self) -> VolumeMapView:
        """
        Returns a read-only, immutable snapshot:
        - mapping cannot be mutated
        - values are immutable VolumeStats
        """
        snapshot = SortedDict(
            lambda key: -key.amount if self._side == Side.BUY else key.amount,
            islice(
                (
                    (money, VolumeStats(stats.total_volume, stats.order_count))
                    for money, stats in self._volume_map.items()
                ),
                settings.VOLUME_MAP_VIEW_DEPTH,
            ),
        )
        return MappingProxyType(snapshot)

    def __str__(self) -> str:
        if not self._volume_map:
            return f"VolumeMap(side={self._side})"

        lines = [f"VolumeMap(side={self._side},"]
        for money, stats in self._volume_map.items():
            lines.append(
                f"  {money}: volume={stats.total_volume}, orders={stats.order_count}"
            )
        lines.append(")")
        return "\n".join(lines)
