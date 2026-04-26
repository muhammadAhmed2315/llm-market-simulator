from decimal import Decimal
from types import SimpleNamespace

import pytest

from simulation.agents.llm_fundamental_agent import LLMFundamentalAgent
from simulation.agents.llm_prompts import PROMPT_VARIANTS
from simulation.simulation_stats import SimulationStats
from utils.models.money import Money
from utils.models.order import LimitOrder, MarketOrder
from utils.models.side import Side


class FakeClient:
    """Records the prompt and answers with a fixed label (or fails if None)."""

    def __init__(self, label: str | None):
        self.label = label
        self.calls: list[tuple[str, type]] = []

    def generate(self, prompt, schema):
        self.calls.append((prompt, schema))
        return schema(action=self.label) if self.label is not None else False


def make_agent(client, prompt_variant="exp1_financial_formula", p_f=22.0):
    return LLMFundamentalAgent(
        p_active=Decimal(1),  # always active
        initial_p_f=Decimal(p_f),
        sigma_delta_p_f=0.2,
        x_opinion=Decimal(10),  # disable herding so p_f is unchanged
        x_market=Decimal("0.05"),
        lambda_limit=3,
        llm_client=client,
        prompt_variant=prompt_variant,
    )


def market(best_ask=22.10, best_bid=21.90, last_trade=22.00):
    quote = lambda p: None if p is None else SimpleNamespace(price=Money(p))
    return SimpleNamespace(
        best_ask=quote(best_ask),
        best_bid=quote(best_bid),
        current_price=None if last_trade is None else Money(last_trade),
        now=7,
    )


def test_unknown_prompt_variant_is_rejected():
    with pytest.raises(ValueError, match="Unknown prompt variant"):
        make_agent(FakeClient("ABSTAIN"), prompt_variant="nope")


@pytest.mark.parametrize("variant", sorted(PROMPT_VARIANTS))
def test_each_variant_sends_its_prompt_and_schema(variant):
    client = FakeClient(None)
    make_agent(client, prompt_variant=variant).decide(market(), None, SimulationStats())
    prompt, schema = client.calls[0]
    assert schema is PROMPT_VARIANTS[variant].schema
    assert prompt.endswith("\n")  # the live experiment runs sent a trailing newline
    assert "22.10" in prompt and "21.90" in prompt


def test_abstract_labels_are_mapped_to_trading_actions():
    stats = SimulationStats()
    order = make_agent(FakeClient("STRONG_UP"), "exp4_decontextualised").decide(
        market(), None, stats
    )
    assert isinstance(order, MarketOrder) and order.side == Side.BUY
    assert stats.decision_counts["LLMFundamentalAgent"]["MARKET_BUY"] == 1


def test_limit_sell_places_a_limit_order():
    order = make_agent(FakeClient("LIMIT_SELL")).decide(market(), None, SimulationStats())
    assert isinstance(order, LimitOrder) and order.side == Side.SELL


def test_failed_llm_call_counts_as_abstain_and_as_a_failure():
    """
    A failed call is still an ABSTAIN in the decision table (as in the saved runs),
    and is also counted as a failure at the current tick.
    """
    stats = SimulationStats()
    assert make_agent(FakeClient(None)).decide(market(), None, stats) is None
    assert stats.decision_counts["LLMFundamentalAgent"]["ABSTAIN"] == 1
    assert stats.llm_failures == {7: 1}


def test_chosen_abstain_is_not_a_failure():
    stats = SimulationStats()
    make_agent(FakeClient("ABSTAIN")).decide(market(), None, stats)
    assert stats.decision_counts["LLMFundamentalAgent"]["ABSTAIN"] == 1
    assert stats.llm_failures == {}


def test_empty_ask_side_falls_back_to_last_trade_price():
    client = FakeClient("ABSTAIN")
    make_agent(client).decide(
        market(best_ask=None, last_trade=22.40), None, SimulationStats()
    )
    assert "22.40" in client.calls[0][0]


def test_empty_side_before_any_trade_abstains_without_calling_llm():
    client = FakeClient("MARKET_BUY")
    stats = SimulationStats()
    assert (
        make_agent(client).decide(market(best_ask=None, last_trade=None), None, stats)
        is None
    )
    assert client.calls == []
    assert stats.decision_counts["LLMFundamentalAgent"]["ABSTAIN"] == 1
