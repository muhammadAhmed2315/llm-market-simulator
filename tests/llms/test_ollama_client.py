from types import SimpleNamespace

import pytest

from llms.OllamaLLMClient import OllamaLLMClient
from simulation.agents.llm_prompts import MarketActionResponse


def fake_reply(content: str | None) -> SimpleNamespace:
    """Build an object shaped like the reply from ollama.Client.chat()."""
    return SimpleNamespace(message=SimpleNamespace(content=content))


def make_client(monkeypatch, chat) -> OllamaLLMClient:
    client = OllamaLLMClient(model="test-model", max_retries=3)
    monkeypatch.setattr(client._client, "chat", chat)
    return client


def test_valid_reply_is_parsed(monkeypatch) -> None:
    """Verify that a valid JSON reply is returned as a validated schema instance."""
    client = make_client(monkeypatch, lambda **_: fake_reply('{"action": "LIMIT_BUY"}'))

    response = client.generate("prompt", MarketActionResponse)

    assert response == MarketActionResponse(action="LIMIT_BUY")


@pytest.mark.parametrize("content", [None, "", "no json here", '{"action": "HOLD"}'])
def test_bad_replies_are_retried_then_return_false(monkeypatch, content) -> None:
    """
    Verify that empty, non-JSON or invalid replies are retried max_retries times and
    then reported as a failure (False), rather than raising.
    """
    calls = []

    def chat(**_):
        calls.append(1)
        return fake_reply(content)

    client = make_client(monkeypatch, chat)

    assert client.generate("prompt", MarketActionResponse) is False
    assert len(calls) == 3


def test_server_down_raises_instead_of_abstaining(monkeypatch) -> None:
    """
    Verify that a connection failure propagates (so the run fails visibly) instead of
    being turned into an abstention, which would make an outage look like a dead market.
    """

    def chat(**_):
        raise ConnectionError("Failed to connect to Ollama")

    client = make_client(monkeypatch, chat)

    with pytest.raises(ConnectionError):
        client.generate("prompt", MarketActionResponse)


def test_retries_are_logged_as_warnings(monkeypatch, caplog) -> None:
    """Verify that retries are reported through logging (not print), once per retry."""
    client = make_client(monkeypatch, lambda **_: fake_reply("no json here"))

    with caplog.at_level("WARNING", logger="llms.OllamaLLMClient"):
        client.generate("prompt", MarketActionResponse)

    assert [r.getMessage() for r in caplog.records] == ["Retrying (1/3)", "Retrying (2/3)"]
