import pytest

import app
import simulation.simulation as simulation_module


class FakeLLMClient:
    """Stands in for an LLM backend: always answers ABSTAIN, or always raises."""

    def __init__(self, model: str | None = None, fail: bool = False):
        self.fail = fail

    def generate(self, prompt, schema):
        if self.fail:
            raise ConnectionError("LLM server down")
        return schema(action="ABSTAIN")


class CountingExecutor(simulation_module.ThreadPoolExecutor):
    """A real ThreadPoolExecutor that records how often it is created and shut down."""

    created = 0
    shut_down = 0

    def __init__(self, *args, **kwargs):
        type(self).created += 1
        super().__init__(*args, **kwargs)

    def shutdown(self, *args, **kwargs):
        type(self).shut_down += 1
        super().shutdown(*args, **kwargs)


@pytest.fixture
def counting_executor(monkeypatch) -> type[CountingExecutor]:
    CountingExecutor.created = CountingExecutor.shut_down = 0
    monkeypatch.setattr(simulation_module, "ThreadPoolExecutor", CountingExecutor)
    return CountingExecutor


def llm_batch(n_llm: int) -> dict:
    return {
        "index": 0,
        "n_fundamental": 20,
        "n_llm_fundamental": n_llm,
        "llm_client_type": "fake",
        "prompt_variant": "exp1_financial_formula",
        "n_technical": 10,
        "technical_windows": [{"short": 5, "long": 10}],
    }


def test_llm_run_uses_one_pool_for_the_whole_run(monkeypatch, counting_executor) -> None:
    """
    Verify that an LLM run creates a single thread pool for all ticks (not one per
    tick) and shuts it down when the run ends.
    """
    monkeypatch.setitem(app.LLM_CLIENTS, "fake", FakeLLMClient)
    simulation = app.build_simulation(llm_batch(n_llm=5))

    simulation.run(50)

    assert counting_executor.created == 1
    assert counting_executor.shut_down == 1


def test_pool_is_shut_down_when_an_agent_crashes(monkeypatch, counting_executor) -> None:
    """
    Verify that an exception from an LLM agent's decide() stops the run and the
    thread pool is still shut down.
    """
    monkeypatch.setitem(
        app.LLM_CLIENTS, "fake", lambda **kwargs: FakeLLMClient(fail=True, **kwargs)
    )
    simulation = app.build_simulation(llm_batch(n_llm=5))

    with pytest.raises(ConnectionError):
        simulation.run(50)

    assert counting_executor.shut_down == 1


def test_rule_based_run_uses_no_pool(counting_executor) -> None:
    batch = llm_batch(n_llm=0)
    del batch["llm_client_type"], batch["prompt_variant"]
    simulation = app.build_simulation(batch)

    simulation.run(50)

    assert counting_executor.created == 0


class FlakyLLMClient:
    """Fails (returns False) on every other call, otherwise answers ABSTAIN."""

    def __init__(self, model: str | None = None):
        self.calls = 0

    def generate(self, prompt, schema):
        self.calls += 1
        return False if self.calls % 2 == 0 else schema(action="ABSTAIN")


def test_llm_run_writes_failure_counts(monkeypatch, tmp_path) -> None:
    """
    Verify that an LLM run writes <index>_llm_failures.csv with one row per tick, and
    that failed calls show up in it.
    """
    monkeypatch.setitem(app.LLM_CLIENTS, "fake", FlakyLLMClient)
    batch = {**llm_batch(n_llm=5), "n_runs": 1, "n_ticks": 50, "base_dir": str(tmp_path)}

    app.main(batch)

    lines = (tmp_path / "0_llm_failures.csv").read_text().splitlines()
    assert lines[0] == "tick,failures"
    assert len(lines) == 1 + 50
    assert sum(int(line.split(",")[1]) for line in lines[1:]) > 0
