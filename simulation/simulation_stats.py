from collections import defaultdict
from typing import NamedTuple

from utils.models.money import Money

# Canonical ordering of decision actions used throughout the project.
DECISION_ACTIONS: tuple[str, ...] = (
    "MARKET_BUY",
    "LIMIT_BUY",
    "MARKET_SELL",
    "LIMIT_SELL",
    "ABSTAIN",
)

# Display labels for the markdown table header.
DECISION_LABELS: dict[str, str] = {
    "MARKET_BUY": "MarketBuy",
    "LIMIT_BUY": "LimitBuy",
    "MARKET_SELL": "MarketSell",
    "LIMIT_SELL": "LimitSell",
    "ABSTAIN": "Abstain",
}


def _empty_decision_bucket() -> dict[str, int]:
    return {action: 0 for action in DECISION_ACTIONS}


class PriceTick(NamedTuple):
    timestamp: int
    price: Money


class SimulationStats:
    def __init__(self):
        self.closing_prices: list[PriceTick] = []

        # <timestep, number of technical agents active>
        self.technical_agent_activity: dict[int, int] = defaultdict(int)
        # <timestep, number of orders placed (trading volume)>
        self.trading_volume: dict[int, int] = defaultdict(int)

        # <(short, long), [timesteps  fired]>
        self.mao_buy_signals: dict[tuple[int, int], list[int]] = defaultdict(list)
        # <(short, long), [timesteps  fired]>
        self.mao_sell_signals: dict[tuple[int, int], list[int]] = defaultdict(list)

        # <agent_class_name, {action: count}> where action is one of DECISION_ACTIONS.
        # Only decisions made while the agent was "active" are recorded.
        self.decision_counts: dict[str, dict[str, int]] = defaultdict(
            _empty_decision_bucket
        )

        # <disposition_name, {"BUY": [timesteps], "SELL": [timesteps]}>
        self.value_agent_activity: dict[str, dict[str, list[int]]] = defaultdict(
            lambda: {"BUY": [], "SELL": []}
        )

    def record_closing_price(self, timestamp: int, price: Money) -> None:
        self.closing_prices.append(PriceTick(timestamp, price))

    def record_technical_agent_activity(self, timestamp: int) -> None:
        self.technical_agent_activity[timestamp] += 1

    def record_mao_buy_signals(self, short: int, long: int, timestamp: int) -> None:
        self.mao_buy_signals[(short, long)].append(timestamp)

    def record_mao_sell_signals(self, short: int, long: int, timestamp: int) -> None:
        self.mao_sell_signals[(short, long)].append(timestamp)

    def record_trading_volume(self, timestamp: int, volume: int) -> None:
        self.trading_volume[timestamp] += volume

    def record_decision(self, agent_class: str, action: str) -> None:
        if action not in DECISION_ACTIONS:
            raise ValueError(
                f"Unknown decision action {action!r}; expected one of {DECISION_ACTIONS}"
            )
        self.decision_counts[agent_class][action] += 1

    def record_value_agent_activity(
        self, disposition: str, action: str, timestamp: int
    ) -> None:
        if action in ("BUY", "SELL"):
            self.value_agent_activity[disposition][action].append(timestamp)

    def decision_summary_markdown(self, title: str | None = None) -> str:
        """Render `decision_counts` as a markdown table.

        Rows are one per agent class (sorted alphabetically). Columns are the 5
        actions in `DECISION_ACTIONS` order plus a total.
        """
        return render_decision_counts_markdown(self.decision_counts, title=title)

    def print_decision_summary(self) -> None:
        print("\n" + "=" * 60)
        print("DECISION SUMMARY BY AGENT TYPE")
        print("=" * 60)
        print(self.decision_summary_markdown())
        print("=" * 60)


def render_decision_counts_markdown(
    counts: dict[str, dict[str, int]], title: str | None = None
) -> str:
    """Render a `{agent_class: {action: count}}` mapping as a markdown table."""
    lines: list[str] = []
    if title:
        lines.append(f"# {title}")
        lines.append("")

    header_cells = ["Agent type", *(DECISION_LABELS[a] for a in DECISION_ACTIONS), "Total"]
    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("|" + "---|" + "---:|" * (len(DECISION_ACTIONS) + 1))

    if not counts:
        lines.append("| _(no decisions recorded)_ |" + " |" * (len(DECISION_ACTIONS) + 1))
    else:
        for agent_class in sorted(counts.keys()):
            bucket = counts[agent_class]
            row_counts = [bucket.get(a, 0) for a in DECISION_ACTIONS]
            total = sum(row_counts)
            row_cells = [agent_class, *(str(c) for c in row_counts), str(total)]
            lines.append("| " + " | ".join(row_cells) + " |")

    return "\n".join(lines) + "\n"


def parse_decision_counts_markdown(path: str) -> dict[str, dict[str, int]]:
    """Read a markdown file produced by `render_decision_counts_markdown` and
    reconstruct the `{agent_class: {action: count}}` mapping.

    Ignores the optional title line and any rows labelled as placeholder
    (`_(no decisions recorded)_`). Only rows whose cell count matches the
    expected shape are parsed.
    """
    expected_cells = 1 + len(DECISION_ACTIONS) + 1  # agent_class + actions + total
    result: dict[str, dict[str, int]] = {}

    with open(path) as f:
        lines = f.readlines()

    in_table = False
    for raw in lines:
        line = raw.strip()
        if not line.startswith("|"):
            if in_table:
                break
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]
        # Skip header row
        if cells and cells[0] == "Agent type":
            in_table = True
            continue
        # Skip separator row (e.g. "---", "---:")
        if cells and all(set(c) <= set("-:") for c in cells if c):
            continue
        if not in_table:
            continue
        if len(cells) < expected_cells:
            continue

        agent_class = cells[0]
        if agent_class.startswith("_"):
            continue

        try:
            action_counts = {
                action: int(cells[1 + i]) for i, action in enumerate(DECISION_ACTIONS)
            }
        except ValueError:
            continue

        result[agent_class] = action_counts

    return result
