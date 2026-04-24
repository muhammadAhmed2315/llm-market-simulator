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
    """
    Event representing the advancement of the simulation clock.

    This event is emitted at the start of each new timestep, allowing subscribers
    to perform per-tick updates such as clearing caches or recording state.

    Attributes:
        step (int): The current simulation timestep index.
    """

    step: int


@dataclass(frozen=True, slots=True)
class TradeExecuted:
    """
    Event representing the execution of a trade.

    This event is emitted when a trade has been successfully executed and contains the
    immutable trade details.

    Attributes:
        trade (Trade): The executed trade with all immutable execution details.
    """

    trade: Trade


@dataclass(frozen=True, slots=True)
class BBOUpdated:
    """
    Event representing an update to the current Best Bid and Offer (BBO).

    This event is emitted whenever the best bid or best ask in the order book changes.

    Attributes:
        best_bid (TView | None): The current best bid order, or None if no bids exist.
        best_ask (TView | None): The current best ask order, or None if no asks exist.
    """

    best_bid: TView | None
    best_ask: TView | None


@dataclass(frozen=True, slots=True)
class VolumeUpdated:
    """
    Event representing an update to the order book volume.

    This event is emitted when the aggregated bid or ask depth changes, providing
    updated volume maps for both sides of the book.

    Attributes:
        bid_depth (VolumeMapView): Aggregated volume information for the bid side.
        ask_depth (VolumeMapView): Aggregated volume information for the ask side.
    """

    bid_depth: VolumeMapView
    ask_depth: VolumeMapView


@dataclass(frozen=True, slots=True)
class AgentAdded:
    """
    Published when a TechnicalAgent joins the simulation, so MarketData can keep enough
    price history for the agent's long moving-average window.
    """

    agent: Agent
