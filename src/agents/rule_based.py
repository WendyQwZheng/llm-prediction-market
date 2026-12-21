"""Non-LLM agents used as benchmarks and sanity checks."""

from __future__ import annotations

import random

from src.agents.base import Agent, Decision, MarketView, clamp_quantity
from src.market import Order


def reference_price(view: MarketView) -> int | None:
    """The best public estimate of the current price, in cents.

    The midpoint of the market maker's current quotes if available,
    otherwise the last trade, otherwise None.
    """
    if view.quote_yes is not None and view.quote_no is not None:
        return round((view.quote_yes + (100 - view.quote_no)) / 2)
    traded = [p for p in view.price_history if p is not None]
    return traded[-1] if traded else None


class RationalAgent(Agent):
    """Trades toward a Bayesian belief.

    Belief = its own posterior mean, blended with the latest trade price once
    trading starts (the price carries other agents' information). It buys
    YES when its belief is above the reference price and NO when below,
    with its limit a few cents inside its belief, so it only trades when it
    expects a profit. Order size grows with the size of its edge.

    The reference price is the market maker's current midpoint. If no
    reference exists at all (only in markets run without a market maker),
    it picks a side at random.
    """

    agent_type = "rational"

    def __init__(self, agent_id: str, rng: random.Random, price_weight: float = 0.5,
                 margin: int = 2, max_qty: int = 20):
        super().__init__(agent_id)
        self.rng = rng
        self.price_weight = price_weight
        self.margin = margin
        self.max_qty = max_qty

    def belief(self, view: MarketView) -> float:
        own = view.signal.posterior_mean
        traded = [p for p in view.price_history if p is not None]
        if not traded:
            return own
        return (1 - self.price_weight) * own + self.price_weight * traded[-1] / 100

    def decide(self, view: MarketView) -> Decision:
        b = self.belief(view)
        b_cents = min(98, max(2, round(100 * b)))
        ref = reference_price(view)

        if ref is None:
            go_yes = self.rng.random() < 0.5
            size = self.max_qty // 2
        else:
            edge = b_cents - ref
            if abs(edge) < self.margin:
                return Decision(None, b, f"belief {b:.3f} ~ reference {ref}c, hold")
            go_yes = edge > 0
            size = max(1, min(self.max_qty, abs(edge) // 2 + 1))

        if go_yes:
            price = max(1, b_cents - self.margin)
            side = "buy_yes"
        else:
            price = max(1, (100 - b_cents) - self.margin)
            side = "buy_no"
        qty = clamp_quantity(size, price, view.cash, self.max_qty)
        order = Order(self.agent_id, side, price, qty) if qty else None
        return Decision(order, b, f"belief {b:.3f}, reference {ref}")


class RandomAgent(Agent):
    """Zero-intelligence trader: random side, price and size.

    If the engine and analysis are correct, a market of random agents
    should show no relationship between price and the true probability.
    """

    agent_type = "random"

    def __init__(self, agent_id: str, rng: random.Random, max_qty: int = 10):
        super().__init__(agent_id)
        self.rng = rng
        self.max_qty = max_qty

    def decide(self, view: MarketView) -> Decision:
        side = self.rng.choice(["buy_yes", "buy_no"])
        price = self.rng.randint(1, 99)
        qty = clamp_quantity(self.rng.randint(1, self.max_qty), price, view.cash, self.max_qty)
        return Decision(Order(self.agent_id, side, price, qty) if qty else None, None, "random")
