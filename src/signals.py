"""Private information and the rational (Bayesian) benchmark.

Each agent receives n independent "reports". Each report says YES with
probability p (the true probability set by the experimenter) and NO
otherwise. So an agent's number of YES reports k ~ Binomial(n, p).

With a uniform prior on p, the Bayesian posterior mean after seeing k of n
YES reports is (k + 1) / (n + 2) (Laplace's rule of succession). Pooling
every agent's reports gives the best estimate anyone could form from all
the information in the market. That pooled posterior is the yardstick we
compare market prices against: a market that aggregates information
perfectly should trade near it.

Note why this matters for the long-shot question: with little data, even a
perfectly rational Bayesian is pulled towards 50%, which looks like a
long-shot bias. Comparing prices to the pooled posterior, and not only to
p, separates genuine bias from this mathematically correct shrinkage.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Signal:
    n_reports: int
    yes_reports: int

    @property
    def posterior_mean(self) -> float:
        return (self.yes_reports + 1) / (self.n_reports + 2)


def draw_signals(p: float, n_agents: int, n_reports: int, rng: random.Random) -> list[Signal]:
    return [
        Signal(n_reports, sum(rng.random() < p for _ in range(n_reports)))
        for _ in range(n_agents)
    ]


def pooled_posterior(signals: list[Signal]) -> float:
    n = sum(s.n_reports for s in signals)
    k = sum(s.yes_reports for s in signals)
    return (k + 1) / (n + 2)
