import app

BATCH = {
    "n_ticks": 300,
    "n_fundamental": 100,
    "n_llm_fundamental": 0,
    "n_technical": 150,
    "technical_windows": [{"short": 20, "long": 40}, {"short": 10, "long": 20}],
}


def run(index: int) -> tuple[list, dict, dict]:
    simulation = app.build_simulation({**BATCH, "index": index})
    simulation.run(BATCH["n_ticks"])
    stats = simulation.stats
    prices = [tick.price for tick in stats.closing_prices]
    return prices, dict(stats.decision_counts), dict(stats.trading_volume)


def test_rule_based_run_is_reproducible_from_its_seed() -> None:
    """
    Verify that a rule-based run with the same seed gives exactly the same prices,
    decisions and volumes, which is what lets a rule-based run be repeated exactly from
    its seed.
    """
    assert run(index=0) == run(index=0)


def test_different_seeds_give_different_runs() -> None:
    assert run(index=0)[0] != run(index=1)[0]
