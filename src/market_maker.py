"""An uninformed automated market maker that provides liquidity.

Why it is needed: if every trader believes the event is unlikely, they
all want to buy NO and nobody wants to buy YES, so no trade (and no
price) can happen. Real prediction markets solve this with market makers
who stand ready to trade both sides. Ours is deliberately simple and
knows nothing about the event:

- Each round it quotes both sides around a midpoint: it will buy YES at
  (mid - spread) and buy NO at (100 - mid - spread). Equivalently traders
  can buy YES from it at (mid + spread) or NO at (100 - mid + spread).
- After the round it moves its midpoint to the clearing price (if there
  was a trade) and then further in the direction of net trader demand:
  more YES buying pushes the price up, more NO buying pushes it down.
  This is the standard "price impact" idea from Kyle (1985) and
  Glosten-Milgrom (1985): order flow carries information.

Its midpoint starts at 50c. Starting there could itself pull prices
towards 50% if trading stopped early, which would mimic a long-shot bias.
That is why every experiment also runs a crowd of rational agents under
the exact same mechanism: the rational crowd shows how much bias the
mechanism alone creates, and LLM bias is measured against that baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.market import Fill, Order

MM_ID = "mm"


@dataclass
class MarketMaker:
    mid: float = 50.0
    spread: int = 2  # cents on each side of mid
    size: int = 60  # shares offered per side per round
    impact: float = 0.15  # cents of price move per share of net demand

    def quotes(self) -> tuple[int, int]:
        """Prices traders can BUY at right now: (YES price, NO price)."""
        m = round(self.mid)
        yes_ask = min(99, m + self.spread)
        no_ask = min(99, (100 - m) + self.spread)
        return yes_ask, no_ask

    def orders(self) -> list[Order]:
        m = round(self.mid)
        bid_yes = max(1, m - self.spread)
        bid_no = max(1, (100 - m) - self.spread)
        return [Order(MM_ID, "buy_yes", bid_yes, self.size), Order(MM_ID, "buy_no", bid_no, self.size)]

    def update(self, clearing_price: int | None, fills: list[Fill]) -> None:
        net = sum(f.quantity if f.side == "buy_yes" else -f.quantity for f in fills if f.agent_id != MM_ID)
        base = clearing_price if clearing_price is not None else self.mid
        self.mid = min(98.0, max(2.0, base + self.impact * net))
