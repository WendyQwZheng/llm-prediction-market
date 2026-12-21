"""An agent whose decisions come from an LLM.

Each round the agent is shown the rules (system prompt), its private
reports, its cash and holdings, and the market history (user prompt). It
must answer with JSON containing its reasoning, a probability estimate, and
an order. Asking for the probability separately lets us tell apart two
kinds of bias: wrong beliefs vs. odd trading given the belief.

Anything invalid (unparseable JSON, a price outside 1-99, more shares
than it can afford) is repaired conservatively or turned into "hold", and
the problem is recorded in the results, never silently ignored.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.agents.base import Agent, Decision, MarketView, clamp_quantity
from src.llm.providers import LLMClient
from src.market import Order

PROMPT_DIR = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = (PROMPT_DIR / "system.txt").read_text()
USER_TEMPLATE = (PROMPT_DIR / "user.txt").read_text()


def market_summary(view: MarketView) -> str:
    traded = [(i + 1, p, v) for i, (p, v) in enumerate(zip(view.price_history, view.volume_history))]
    if not traded:
        return "No rounds have happened yet. There is no market price yet."
    lines = []
    for rnd, price, vol in traded:
        if price is None:
            lines.append(f"Round {rnd}: no trade")
        else:
            lines.append(f"Round {rnd}: cleared at {price} cents YES, {vol} shares traded")
    last = next((p for p in reversed(view.price_history) if p is not None), None)
    if last is not None:
        lines.append(f"Last clearing price: {last} cents for YES ({100 - last} cents for NO).")
    return "\n".join(lines)


def build_user_prompt(view: MarketView, max_qty: int) -> str:
    s = view.signal
    return USER_TEMPLATE.format(
        question=view.scenario.question,
        yes_reports=s.yes_reports,
        n_reports=s.n_reports,
        no_reports=s.n_reports - s.yes_reports,
        report_yes=view.scenario.report_yes,
        report_no=view.scenario.report_no,
        round_number=view.round_index + 1,
        n_rounds=view.n_rounds,
        cash_dollars=view.cash / 100,
        yes_held=view.yes_held,
        no_held=view.no_held,
        max_qty=max_qty,
        market_summary=market_summary(view),
        quotes=quotes_line(view),
    )


def quotes_line(view: MarketView) -> str:
    if view.quote_yes is None or view.quote_no is None:
        return "There is no market maker in this market."
    return (
        f"Current market-maker quotes: you can buy YES at {view.quote_yes} cents "
        f"or buy NO at {view.quote_no} cents this round (other traders may offer better prices)."
    )


def parse_response(text: str) -> dict | None:
    """Extract the first JSON object from the model output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


class LLMAgent(Agent):
    agent_type = "llm"

    def __init__(self, agent_id: str, client: LLMClient, sample_id: str, max_qty: int = 20):
        super().__init__(agent_id)
        self.client = client
        self.sample_id = sample_id  # makes cache entries unique per market+agent
        self.max_qty = max_qty

    @property
    def model_alias(self) -> str:
        return self.client.spec.alias

    def decide(self, view: MarketView) -> Decision:
        user = build_user_prompt(view, self.max_qty)
        raw = self.client.complete(SYSTEM_PROMPT, user, sample_id=f"{self.sample_id}:r{view.round_index}")
        data = parse_response(raw)
        if data is None:
            return Decision(None, None, "", raw, parse_ok=False, meta={"error": "unparseable"})

        notes = []
        prob = data.get("probability_estimate")
        try:
            prob = float(prob) if prob is not None else None
            if prob is not None and prob > 1:  # model answered in percent
                prob, _ = prob / 100, notes.append("prob_rescaled")
            if prob is not None and not 0 <= prob <= 1:
                prob, _ = None, notes.append("prob_out_of_range")
        except (TypeError, ValueError):
            prob, _ = None, notes.append("prob_invalid")

        action = str(data.get("action", "hold")).lower().strip()
        reasoning = str(data.get("reasoning", ""))
        if action not in {"buy_yes", "buy_no"}:
            return Decision(None, prob, reasoning, raw, True, {"notes": notes})

        try:
            price = int(round(float(data.get("price_cents", 0))))
            qty = int(round(float(data.get("quantity", 0))))
        except (TypeError, ValueError):
            return Decision(None, prob, reasoning, raw, False, {"error": "bad_price_or_qty"})

        if not 1 <= price <= 99:
            notes.append(f"price_clamped_from_{price}")
            price = min(99, max(1, price))
        clamped = clamp_quantity(qty, price, view.cash, self.max_qty)
        if clamped != qty:
            notes.append(f"qty_clamped_from_{qty}")
        order = Order(self.agent_id, action, price, clamped) if clamped > 0 else None
        return Decision(order, prob, reasoning, raw, True, {"notes": notes})
