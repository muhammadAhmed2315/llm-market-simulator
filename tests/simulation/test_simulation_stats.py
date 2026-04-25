import pytest

from simulation.simulation_stats import (
    SimulationStats,
    parse_decision_counts_markdown,
    render_decision_counts_markdown,
)


def test_decision_counts_markdown_round_trip(tmp_path) -> None:
    """
    Verify that decision counts written as a markdown table are read back unchanged,
    since app.py aggregates a batch's runs by parsing the per-run files.
    """
    stats = SimulationStats()
    for action, n in [("MARKET_BUY", 3), ("LIMIT_SELL", 2), ("ABSTAIN", 7)]:
        for _ in range(n):
            stats.record_decision("FundamentalAgent", action)
    stats.record_decision("TechnicalAgent", "MARKET_SELL")
    path = tmp_path / "0_decisions.md"
    path.write_text(stats.decision_summary_markdown(title="Run 0 decisions"))

    parsed = parse_decision_counts_markdown(str(path))

    assert parsed == {
        "FundamentalAgent": {
            "MARKET_BUY": 3, "LIMIT_BUY": 0, "MARKET_SELL": 0, "LIMIT_SELL": 2, "ABSTAIN": 7
        },
        "TechnicalAgent": {
            "MARKET_BUY": 0, "LIMIT_BUY": 0, "MARKET_SELL": 1, "LIMIT_SELL": 0, "ABSTAIN": 0
        },
    }


def test_empty_table_round_trips_to_no_counts(tmp_path) -> None:
    path = tmp_path / "empty.md"
    path.write_text(render_decision_counts_markdown({}))

    assert parse_decision_counts_markdown(str(path)) == {}


def test_parses_files_with_windows_line_endings(tmp_path) -> None:
    """Some saved Experiment 4 results have CRLF line endings."""
    path = tmp_path / "crlf.md"
    text = render_decision_counts_markdown({"TechnicalAgent": {"ABSTAIN": 5}})
    path.write_bytes(text.replace("\n", "\r\n").encode())

    assert parse_decision_counts_markdown(str(path))["TechnicalAgent"]["ABSTAIN"] == 5


def test_unknown_action_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown decision action"):
        SimulationStats().record_decision("FundamentalAgent", "HOLD")
