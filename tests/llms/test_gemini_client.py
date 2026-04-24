from types import SimpleNamespace

import pytest

import llms.GeminiLLMClient as gemini_module
from llms.GeminiLLMClient import GeminiLLMClient
from simulation.agents.llm_prompts import MarketActionResponse


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    """Record retry back-off sleeps instead of actually sleeping."""
    recorded: list[float] = []
    monkeypatch.setattr(gemini_module.time, "sleep", recorded.append)
    return recorded


def make_client(monkeypatch, generate_content) -> GeminiLLMClient:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    client = GeminiLLMClient(model="test-model", max_retries=5)
    fake_api = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(client, "_get_client", lambda: fake_api)
    return client


def test_missing_project_fails_at_construction(monkeypatch) -> None:
    """
    Verify that a missing GOOGLE_CLOUD_PROJECT is reported clearly when the client is
    created, not as a KeyError from inside the first API call.
    """
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT"):
        GeminiLLMClient()


def test_valid_reply_is_parsed(monkeypatch, sleeps) -> None:
    """Verify that a valid JSON reply is returned as a validated schema instance."""
    client = make_client(
        monkeypatch, lambda **_: SimpleNamespace(text='{"action": "MARKET_SELL"}')
    )

    assert client.generate("prompt", MarketActionResponse) == MarketActionResponse(
        action="MARKET_SELL"
    )
    assert sleeps == []


def test_failing_api_is_retried_without_sleeping_after_last_attempt(
    monkeypatch, sleeps
) -> None:
    """
    Verify that a request that keeps failing is attempted max_retries times, backs off
    between attempts but not after the last one, and is then reported as False.
    """
    calls = []

    def generate_content(**_):
        calls.append(1)
        raise RuntimeError("503 Service Unavailable")

    client = make_client(monkeypatch, generate_content)

    assert client.generate("prompt", MarketActionResponse) is False
    assert len(calls) == 5
    assert len(sleeps) == 4


def test_empty_reply_returns_false(monkeypatch, sleeps) -> None:
    """Verify that a reply with no text is reported as False rather than raising."""
    client = make_client(monkeypatch, lambda **_: SimpleNamespace(text=None))

    assert client.generate("prompt", MarketActionResponse) is False
