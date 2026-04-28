from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from utils.models.order_view import TView

if TYPE_CHECKING:
    from simulation.agents.agent import Agent

from market_engine.datastructures.volume_map import VolumeMapView
from utils.models.trade import Trade


@dataclass(frozen=True, slots=True)
class TimestepTick:
    """Published when the simulation clock advances to the next tick."""

    step: int


@dataclass(frozen=True, slots=True)
class TradeExecuted:
    """Published when the order book executes a trade."""

    trade: Trade


@dataclass(frozen=True, slots=True)
class BBAUpdated:
    """Published whenever the best bid or best ask in the order book changes."""

    best_bid: TView | None
    best_ask: TView | None


@dataclass(frozen=True, slots=True)
class VolumeUpdated:
    """Published when aggregated bid or ask depth changes (gated by PUBLISH_ORDER_BOOK_DEPTH)."""

    bid_depth: VolumeMapView
    ask_depth: VolumeMapView


@dataclass(frozen=True, slots=True)
class AgentAdded:
    """
    Published when a TechnicalAgent joins the simulation, so MarketData can keep enough
    price history for the agent's long moving-average window.
    """

    agent: Agent
