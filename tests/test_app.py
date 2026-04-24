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
