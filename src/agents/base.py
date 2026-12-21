"""What every agent sees and what it must return."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.market import Order
from src.signals import Signal
from src.scenarios import Scenario


@dataclass
class MarketView:
    """Everything an agent is allowed to know when choosing an order."""

    scenario: Scenario
    round_index: int  # 0-based
    n_rounds: int
    signal: Signal
    cash: int  # cents
    yes_held: int
    no_held: int
    price_history: list[int | None]  # clearing YES price per past round (cents)
    volume_history: list[int]
    quote_yes: int | None = None  # price at which YES can be bought now (market maker)
    quote_no: int | None = None  # price at which NO can be bought now


@dataclass
class Decision:
    order: Order | None  # None means "hold"
    probability_estimate: float | None = None  # agent's stated belief, if any
    reasoning: str = ""
    raw_response: str = ""
    parse_ok: bool = True
    meta: dict = field(default_factory=dict)


class Agent:
    agent_type = "base"

    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def decide(self, view: MarketView) -> Decision:  # pragma: no cover
        raise NotImplementedError


def clamp_quantity(quantity: int, price: int, cash: int, max_qty: int) -> int:
    """Limit an order to what the agent can afford and to the per-order cap."""
    if price <= 0:
        return 0
    return max(0, min(int(quantity), max_qty, cash // price))
