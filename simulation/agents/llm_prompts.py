"""
Prompt variants for the LLM fundamental agent.

Every Phase 3 prompt lives here, so the live simulation (`LLMFundamentalAgent`)
and the offline classifier evaluation render exactly the same text. A variant
bundles:

    - `render`: builds the prompt from the agent's state. All values are passed
      in already formatted as strings (the live agent passes 2 d.p. prices, the
      offline evaluation passes the 4 d.p. values saved in its dataset).
    - `schema`: the pydantic model the LLM's JSON reply is validated against.
    - `action_map`: maps the variant's labels back to the simulator's actions
      (MARKET_BUY, LIMIT_BUY, ABSTAIN, LIMIT_SELL, MARKET_SELL), or `None` when
      the variant already uses those labels.

Variants:
    exp1_financial_formula             Experiment 1: financial framing; the model
                                       is given x_market and must apply the
                                       threshold formula itself. Also the prompt
                                       the LoRA pilot adapters were trained on.
    exp2_precomputed_thresholds        Experiment 2: as Exp 1, but the market-order
                                       thresholds are pre-computed.
    exp3_structured_few_shot           Experiment 3: XML-structured prompt with
                                       worked examples.
    exp4_decontextualised              Experiment 4: abstract "classification
                                       system" framing with neutral labels.
    financial_context_neutral_labels   Offline-only ablation: Exp 2 framing with
                                       Exp 4 labels.
    abstract_context_financial_labels  Offline-only ablation: Exp 4 framing with
                                       trading labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping

from pydantic import BaseModel


class MarketActionResponse(BaseModel):
    action: Literal["MARKET_BUY", "MARKET_SELL", "LIMIT_BUY", "LIMIT_SELL", "ABSTAIN"]


class AbstractActionResponse(BaseModel):
    action: Literal["STRONG_UP", "WEAK_UP", "NEUTRAL", "WEAK_DOWN", "STRONG_DOWN"]


ABSTRACT_ACTION_MAP = {
    "STRONG_UP": "MARKET_BUY",
    "WEAK_UP": "LIMIT_BUY",
    "NEUTRAL": "ABSTAIN",
    "WEAK_DOWN": "LIMIT_SELL",
    "STRONG_DOWN": "MARKET_SELL",
}


@dataclass(frozen=True)
class PromptInputs:
    """The values filled into a prompt, each already formatted as a string."""

    current_estimate: str
    best_ask: str
    best_bid: str
    x_market: str
    market_buy_threshold: str
    market_sell_threshold: str

    @classmethod
    def from_row(cls, row: Mapping[str, str]) -> PromptInputs:
        """Build from a dataset row (e.g. the offline eval / LoRA CSVs), which stores
        every prompt-visible value as a pre-formatted string."""
        return cls(
            current_estimate=row["current_estimate"],
            best_ask=row["best_ask"],
            best_bid=row["best_bid"],
            x_market=row["x_market"],
            market_buy_threshold=row["market_buy_threshold"],
            market_sell_threshold=row["market_sell_threshold"],
        )


def render_exp1_prompt(s: PromptInputs) -> str:
    return (
        "You are a fundamental trading agent. You believe the stock's intrinsic "
        f"value is ${s.current_estimate}. The current best ask (lowest price "
        f"someone is willing to sell at) is ${s.best_ask} and the current "
        f"best bid (highest price someone is willing to buy at) is ${s.best_bid}. "
        f"Your market order threshold is {s.x_market}.\n\n"
        "Follow these rules exactly to decide what order to place:\n\n"
        "If your estimate is above the best ask, you want to BUY. Then check: "
        f"if your estimate is also above best_ask × (1 + {s.x_market}), "
        "place a MARKET_BUY. Otherwise, place a LIMIT_BUY.\n"
        "If your estimate is below the best bid, you want to SELL. Then check: "
        f"if your estimate is also below best_bid × (1 - {s.x_market}), "
        "place a MARKET_SELL. Otherwise, place a LIMIT_SELL.\n"
        "If your estimate is between the best bid and best ask (inclusive), ABSTAIN.\n"
        "Return one of: MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, ABSTAIN."
    )


def render_exp2_prompt(s: PromptInputs) -> str:
    return (
        "You are a fundamental trading agent. You believe the stock's intrinsic "
        f"value is ${s.current_estimate}. The current best ask (lowest price "
        f"someone is willing to sell at) is ${s.best_ask} and the current "
        f"best bid (highest price someone is willing to buy at) is ${s.best_bid}.\n\n"
        "Follow these rules exactly to decide what order to place:\n\n"
        "If your estimate is above the best ask, you want to BUY. Then check: "
        f"if your estimate is also above ${s.market_buy_threshold}, place "
        "a MARKET_BUY. Otherwise, place a LIMIT_BUY.\n"
        "If your estimate is below the best bid, you want to SELL. Then check: "
        f"if your estimate is also below ${s.market_sell_threshold}, place "
        "a MARKET_SELL. Otherwise, place a LIMIT_SELL.\n"
        "If your estimate is between the best bid and best ask (inclusive), ABSTAIN.\n"
        "Return one of: MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, ABSTAIN."
    )


def render_exp3_prompt(s: PromptInputs) -> str:
    return (
        "You are a fundamental trader. You believe the stock has an intrinsic "
        "value and you compare it to current market prices to decide whether to "
        "buy, sell, or abstain.\n\n"
        "<market_data>\n"
        f"Your estimated intrinsic value of the stock: ${s.current_estimate}\n"
        f"Best ask (lowest sell offer): ${s.best_ask}\n"
        f"Best bid (highest buy offer): ${s.best_bid}\n"
        f"Market buy threshold: ${s.market_buy_threshold}\n"
        f"Market sell threshold: ${s.market_sell_threshold}\n"
        "</market_data>\n\n"
        "<decision_rules>\n"
        "Follow these steps in order:\n\n"
        "1. If your estimate is above the best ask, you want to BUY:\n"
        "   a. If your estimate is also above the market buy threshold, place a MARKET_BUY.\n"
        "   b. Otherwise, place a LIMIT_BUY.\n\n"
        "2. If your estimate is below the best bid, you want to SELL:\n"
        "   a. If your estimate is also below the market sell threshold, place a MARKET_SELL.\n"
        "   b. Otherwise, place a LIMIT_SELL.\n\n"
        "3. If your estimate is between the best bid and best ask (inclusive), ABSTAIN.\n"
        "</decision_rules>\n\n"
        "<output_format>\n"
        'Respond with a single JSON object: {"action": "<ACTION>"} where ACTION '
        "is one of: MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, ABSTAIN. "
        "Do not include any other text before or after the JSON.\n"
        "</output_format>\n\n"
        "<examples>\n"
        "<example>\n"
        "Input: estimate=$23.10, best_ask=$22.80, best_bid=$22.70, market_buy_threshold=$23.03\n"
        "Reasoning: $23.10 > $22.80 (estimate > best_ask), so I want to BUY. "
        "$23.10 > $23.03 (estimate > market_buy_threshold), so MARKET_BUY.\n"
        'Output: {"action": "MARKET_BUY"}\n'
        "</example>\n\n"
        "<example>\n"
        "Input: estimate=$22.85, best_ask=$22.80, best_bid=$22.70, market_buy_threshold=$23.03\n"
        "Reasoning: $22.85 > $22.80 (estimate > best_ask), so I want to BUY. "
        "$22.85 < $23.03 (estimate < market_buy_threshold), so LIMIT_BUY.\n"
        'Output: {"action": "LIMIT_BUY"}\n'
        "</example>\n\n"
        "<example>\n"
        "Input: estimate=$22.60, best_ask=$22.80, best_bid=$22.70, market_sell_threshold=$22.47\n"
        "Reasoning: $22.60 < $22.70 (estimate < best_bid), so I want to SELL. "
        "$22.60 > $22.47 (estimate > market_sell_threshold), so LIMIT_SELL.\n"
        'Output: {"action": "LIMIT_SELL"}\n'
        "</example>\n\n"
        "<example>\n"
        "Input: estimate=$22.40, best_ask=$22.80, best_bid=$22.70, market_sell_threshold=$22.47\n"
        "Reasoning: $22.40 < $22.70 (estimate < best_bid), so I want to SELL. "
        "$22.40 < $22.47 (estimate < market_sell_threshold), so MARKET_SELL.\n"
        'Output: {"action": "MARKET_SELL"}\n'
        "</example>\n\n"
        "<example>\n"
        "Input: estimate=$22.75, best_ask=$22.80, best_bid=$22.70\n"
        "Reasoning: $22.70 <= $22.75 <= $22.80 (best_bid <= estimate <= best_ask), so ABSTAIN.\n"
        'Output: {"action": "ABSTAIN"}\n'
        "</example>\n"
        "</examples>"
    )


def render_exp4_prompt(s: PromptInputs) -> str:
    return (
        "You are a classification system. You are given a value and two boundaries "
        "(an upper boundary and a lower boundary), and you must classify the value "
        "into one of five categories.\n\n"
        f"Value: {s.current_estimate}\n"
        f"Upper boundary: {s.best_ask}\n"
        f"Lower boundary: {s.best_bid}\n\n"
        "Follow these rules exactly:\n\n"
        "If the value is above the upper boundary, choose STRONG_UP if the value "
        f"is also above {s.market_buy_threshold}, otherwise choose WEAK_UP.\n"
        "If the value is below the lower boundary, choose STRONG_DOWN if the value "
        f"is also below {s.market_sell_threshold}, otherwise choose WEAK_DOWN.\n"
        "If the value is between the lower and upper boundary (inclusive), choose NEUTRAL.\n"
        "Return one of: STRONG_UP, WEAK_UP, STRONG_DOWN, WEAK_DOWN, NEUTRAL."
    )


def render_financial_context_neutral_labels_prompt(s: PromptInputs) -> str:
    return (
        "You are a fundamental trading agent. You believe the stock's intrinsic "
        f"value is ${s.current_estimate}. The current best ask (lowest price "
        f"someone is willing to sell at) is ${s.best_ask} and the current "
        f"best bid (highest price someone is willing to buy at) is ${s.best_bid}.\n\n"
        "Follow these rules exactly to classify the action:\n\n"
        "If your estimate is above the best ask, choose STRONG_UP if your estimate "
        f"is also above ${s.market_buy_threshold}, otherwise choose WEAK_UP.\n"
        "If your estimate is below the best bid, choose STRONG_DOWN if your estimate "
        f"is also below ${s.market_sell_threshold}, otherwise choose WEAK_DOWN.\n"
        "If your estimate is between the best bid and best ask (inclusive), choose NEUTRAL.\n"
        "Return one of: STRONG_UP, WEAK_UP, STRONG_DOWN, WEAK_DOWN, NEUTRAL."
    )


def render_abstract_context_financial_labels_prompt(s: PromptInputs) -> str:
    return (
        "You are a classification system. You are given a value and two boundaries "
        "(an upper boundary and a lower boundary), and you must classify the value "
        "into one of five categories.\n\n"
        f"Value: {s.current_estimate}\n"
        f"Upper boundary: {s.best_ask}\n"
        f"Lower boundary: {s.best_bid}\n\n"
        "Follow these rules exactly:\n\n"
        "If the value is above the upper boundary, choose MARKET_BUY if the value "
        f"is also above {s.market_buy_threshold}, otherwise choose LIMIT_BUY.\n"
        "If the value is below the lower boundary, choose MARKET_SELL if the value "
        f"is also below {s.market_sell_threshold}, otherwise choose LIMIT_SELL.\n"
        "If the value is between the lower and upper boundary (inclusive), choose ABSTAIN.\n"
        "Return one of: MARKET_BUY, MARKET_SELL, LIMIT_BUY, LIMIT_SELL, ABSTAIN."
    )


@dataclass(frozen=True)
class PromptVariant:
    name: str
    render: Callable[[PromptInputs], str]
    schema: type[BaseModel]
    action_map: dict[str, str] | None

    def to_action(self, label: str) -> str:
        """Map the model's label to the simulator's action name."""
        return self.action_map[label] if self.action_map is not None else label


PROMPT_VARIANTS: dict[str, PromptVariant] = {
    v.name: v
    for v in (
        PromptVariant(
            "exp1_financial_formula", render_exp1_prompt, MarketActionResponse, None
        ),
        PromptVariant(
            "exp2_precomputed_thresholds",
            render_exp2_prompt,
            MarketActionResponse,
            None,
        ),
        PromptVariant(
            "exp3_structured_few_shot", render_exp3_prompt, MarketActionResponse, None
        ),
        PromptVariant(
            "exp4_decontextualised",
            render_exp4_prompt,
            AbstractActionResponse,
            ABSTRACT_ACTION_MAP,
        ),
        PromptVariant(
            "financial_context_neutral_labels",
            render_financial_context_neutral_labels_prompt,
            AbstractActionResponse,
            ABSTRACT_ACTION_MAP,
        ),
        PromptVariant(
            "abstract_context_financial_labels",
            render_abstract_context_financial_labels_prompt,
            MarketActionResponse,
            None,
        ),
    )
}


def get_prompt_variant(name: str) -> PromptVariant:
    try:
        return PROMPT_VARIANTS[name]
    except KeyError:
        raise ValueError(
            f"Unknown prompt variant {name!r}; expected one of {sorted(PROMPT_VARIANTS)}"
        ) from None
