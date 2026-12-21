"""Binary prediction-market engine.

One contract pays $1 if the event happens (YES) and $0 otherwise.
Following Kalshi, traders can either BUY YES or BUY NO. A YES buyer at
price P and a NO buyer at price (1 - P) are matched to create one new
YES/NO contract pair, so the two payments always add up to $1.

Trading happens in discrete rounds (a "call auction"): every agent submits
at most one limit order per round, then the market finds the single price
that maximises the number of contracts traded. This is simpler and more
reproducible than continuous trading, and it gives every agent the same
information at the same time.

All prices are integers in cents (1..99) to avoid floating-point issues.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

Side = Literal["buy_yes", "buy_no"]

MIN_PRICE = 1
MAX_PRICE = 99


@dataclass
class Order:
    agent_id: str
    side: Side
    price: int  # cents. For buy_yes: max YES price. For buy_no: max NO price.
    quantity: int

    def yes_equivalent_price(self) -> int:
        """Express the order on the YES price scale.

        Buying NO at q cents is the same commitment as being willing to let
        someone else buy YES at (100 - q) cents.
        """
        return self.price if self.side == "buy_yes" else 100 - self.price


@dataclass
class Fill:
    agent_id: str
    side: Side
    quantity: int
    price_paid: int  # cents per contract, on the side the agent bought


@dataclass
class RoundResult:
    clearing_price: int | None  # YES price in cents, None if nothing traded
    volume: int
    fills: list[Fill] = field(default_factory=list)
    best_bid: int | None = None  # highest YES bid submitted this round
    best_ask: int | None = None  # lowest YES-equivalent ask (from NO buyers)


def clear_round(orders: list[Order], rng: random.Random) -> RoundResult:
    """Run one call auction and return who traded at what price.

    Steps:
    1. YES buyers form the demand curve D(P): total quantity willing to buy
       YES at price P or more favourable (bid >= P).
    2. NO buyers form the supply curve S(P): total quantity whose
       YES-equivalent price is <= P.
    3. Choose the P with the largest min(D, S). Ties are broken by the
       smallest imbalance |D - S|, then by taking the middle of the tied range.
    4. The side with less quantity is filled completely. The other side is
       filled by price priority, with random order among equal prices.
    """
    yes = [o for o in orders if o.side == "buy_yes" and o.quantity > 0]
    no = [o for o in orders if o.side == "buy_no" and o.quantity > 0]

    best_bid = max((o.price for o in yes), default=None)
    best_ask = min((o.yes_equivalent_price() for o in no), default=None)

    if not yes or not no or best_bid is None or best_ask is None or best_bid < best_ask:
        return RoundResult(None, 0, [], best_bid, best_ask)

    best = None  # (volume, -imbalance)
    tied_prices: list[int] = []
    for p in range(MIN_PRICE, MAX_PRICE + 1):
        d = sum(o.quantity for o in yes if o.price >= p)
        s = sum(o.quantity for o in no if o.yes_equivalent_price() <= p)
        key = (min(d, s), -abs(d - s))
        if key[0] == 0:
            continue
        if best is None or key > best:
            best, tied_prices = key, [p]
        elif key == best:
            tied_prices.append(p)

    if best is None:
        return RoundResult(None, 0, [], best_bid, best_ask)

    price = tied_prices[len(tied_prices) // 2]
    volume = best[0]

    eligible_yes = [o for o in yes if o.price >= price]
    eligible_no = [o for o in no if o.yes_equivalent_price() <= price]

    def allocate(side_orders: list[Order], key, total: int) -> dict[int, int]:
        # Shuffle first so the stable sort breaks price ties randomly.
        idx = list(range(len(side_orders)))
        rng.shuffle(idx)
        idx.sort(key=lambda i: key(side_orders[i]))
        filled: dict[int, int] = {}
        remaining = total
        for i in idx:
            if remaining == 0:
                break
            q = min(side_orders[i].quantity, remaining)
            filled[i] = q
            remaining -= q
        return filled

    # Most aggressive first: highest YES bids, lowest YES-equivalent asks.
    yes_fill = allocate(eligible_yes, lambda o: -o.price, volume)
    no_fill = allocate(eligible_no, lambda o: o.yes_equivalent_price(), volume)

    fills = [Fill(eligible_yes[i].agent_id, "buy_yes", q, price) for i, q in yes_fill.items()]
    fills += [Fill(eligible_no[i].agent_id, "buy_no", q, 100 - price) for i, q in no_fill.items()]
    return RoundResult(price, volume, fills, best_bid, best_ask)


@dataclass
class Account:
    """Cash is in cents. Holding both YES and NO is allowed (they net to $1)."""

    cash: int
    yes: int = 0
    no: int = 0

    def max_affordable(self, price: int) -> int:
        return self.cash // price if price > 0 else 0

    def apply(self, fill: Fill) -> None:
        self.cash -= fill.quantity * fill.price_paid
        if fill.side == "buy_yes":
            self.yes += fill.quantity
        else:
            self.no += fill.quantity

    def final_value(self, event_happened: bool) -> int:
        """Cash plus contract payoffs at settlement, in cents."""
        return self.cash + 100 * (self.yes if event_happened else self.no)
