import pytest

import app


def test_failing_run_is_retried_a_bounded_number_of_times(monkeypatch, tmp_path) -> None:
    """
    Verify that a run which keeps crashing (e.g. because the LLM server is down) is
    attempted MAX_RUN_ATTEMPTS times and then abandoned, instead of being retried
    forever.
    """
    attempts = []

    def failing_main(batch: dict) -> None:
        attempts.append(batch["index"])
        raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr(app, "main", failing_main)
    batch = {"index": 0, "n_runs": 1, "n_technical": 150, "base_dir": str(tmp_path)}

    app.run_with_retries(batch)

    assert len(attempts) == app.MAX_RUN_ATTEMPTS


def test_successful_run_is_not_retried(monkeypatch, tmp_path) -> None:
    """Verify that a run which succeeds first time is run exactly once."""
    attempts = []
    monkeypatch.setattr(app, "main", lambda batch: attempts.append(batch["index"]))
    batch = {"index": 0, "n_runs": 1, "n_technical": 150, "base_dir": str(tmp_path)}

    app.run_with_retries(batch)

    assert attempts == [0]


LLM_BATCH = {"n_llm_fundamental": 100, "llm_client_type": "ollama", "llm_model": "x"}


def test_llm_batch_without_prompt_variant_is_rejected() -> None:
    """
    Verify that an LLM batch with no prompt_variant fails up front, instead of
    silently running (and labelling its results) with a default prompt.
    """
    with pytest.raises(ValueError, match="prompt_variant"):
        app.validate_batch(LLM_BATCH)


def test_llm_batch_with_unknown_prompt_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown prompt variant"):
        app.validate_batch({**LLM_BATCH, "prompt_variant": "exp9_typo"})


def test_valid_batches_are_accepted() -> None:
    app.validate_batch({**LLM_BATCH, "prompt_variant": "exp3_structured_few_shot"})
    app.validate_batch({"n_llm_fundamental": 0})  # rule-based: no variant needed


QUICK_BATCH = {
    "index": 0,
    "n_runs": 1,
    "n_ticks": 300,
    "n_fundamental": 100,
    "n_llm_fundamental": 0,
    "n_technical": 150,
    "technical_windows": [{"short": 200, "long": 400}, {"short": 100, "long": 200}],
}


def test_trading_volume_matches_executed_trades() -> None:
    """
    Verify that the per-tick trading volume written to <index>_trading_volume.csv
    covers every tick and adds up to the volume of all trades executed in the run.
    """
    simulation = app.build_simulation(QUICK_BATCH)
    simulation.run(QUICK_BATCH["n_ticks"])
    traded = sum(trade.volume for trade in simulation.market_data._trades)

    assert traded > 0
    assert sum(simulation.stats.trading_volume.values()) == traded


def test_run_writes_trading_volume_csv(tmp_path) -> None:
    app.main({**QUICK_BATCH, "base_dir": str(tmp_path)})

    lines = (tmp_path / "0_trading_volume.csv").read_text().splitlines()
    assert lines[0] == "tick,volume"
    assert [int(line.split(",")[0]) for line in lines[1:]] == list(range(300))
