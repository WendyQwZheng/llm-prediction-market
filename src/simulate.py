"""Run one market from start to finish and return a complete record.

A market is defined by a MarketConfig: the true event probability, how
the question is worded, who the traders are, and a random seed. The seed
fixes the private reports, the tie-breaking in the auction, and the
outcome, so the same config always produces the same market (with LLM
responses replayed from the cache).

Framing design: the reports are drawn for the underlying EVENT first.
In the negative frame they are then flipped (k YES-reports about "on
time" become k NO-reports about "late"). So a positive-frame market and a
negative-frame market with the same seed give traders exactly the same
information, only worded differently. This paired design is what makes
the framing test (Experiment 2) clean.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from src.agents.base import Agent, MarketView
from src.agents.llm_agent import LLMAgent
from src.agents.rule_based import RandomAgent, RationalAgent
from src.llm.providers import LLMClient
from src.market import Account, clear_round
from src.market_maker import MM_ID, MarketMaker
from src.scenarios import get_scenario
from src.signals import Signal, draw_signals, pooled_posterior


@dataclass
class MarketConfig:
    experiment: str
    p_event: float  # true probability of the underlying event
    agents: list[str]  # e.g. ["llm:deepseek"] * 6, or ["rational"] * 3 + ["llm:gemini"] * 3
    seed: int
    scenario: str = "shipment"
    frame: str = "positive"
    n_rounds: int = 10
    n_reports: int = 20
    starting_cash: int = 10_000  # cents ($100)
    max_qty: int = 20
    market_maker: bool = True
    mm_spread: int = 2
    mm_size: int = 60
    mm_impact: float = 0.15
    tags: dict = field(default_factory=dict)

    @property
    def market_id(self) -> str:
        comp = self.tags.get("composition") or "+".join(sorted(set(self.agents)))
        return f"{self.experiment}|p={self.p_event}|{self.scenario}|{self.frame}|{comp}|n={len(self.agents)}|seed={self.seed}"


def build_agents(cfg: MarketConfig, clients: dict[str, LLMClient], rng: random.Random) -> list[Agent]:
    agents: list[Agent] = []
    for i, spec in enumerate(cfg.agents):
        aid = f"a{i}"
        if spec == "rational":
            agents.append(RationalAgent(aid, random.Random(rng.random()), max_qty=cfg.max_qty))
        elif spec == "random":
            agents.append(RandomAgent(aid, random.Random(rng.random()), max_qty=cfg.max_qty))
        elif spec.startswith("llm:"):
            alias = spec.split(":", 1)[1]
            # A unique id per market and agent, so identical prompts in
            # different markets still get independent LLM samples.
            sample_id = f"{cfg.market_id}|{aid}"
            agents.append(LLMAgent(aid, clients[alias], sample_id, max_qty=cfg.max_qty))
        else:
            raise ValueError(f"unknown agent spec {spec!r}")
    return agents


def run_market(cfg: MarketConfig, clients: dict[str, LLMClient], workers: int = 6) -> dict:
    rng = random.Random(cfg.seed)
    scenario = get_scenario(cfg.scenario, cfg.frame)

    # Information and outcome are drawn from a separate stream that depends
    # only on (seed, p, n agents, n reports): identical across frames and
    # across agent compositions, so comparisons are paired.
    info_rng = random.Random(f"info|{cfg.seed}|{cfg.p_event}|{len(cfg.agents)}|{cfg.n_reports}")
    event_signals = draw_signals(cfg.p_event, len(cfg.agents), cfg.n_reports, info_rng)
    event_happened = info_rng.random() < cfg.p_event

    if cfg.frame == "positive":
        signals = event_signals
        contract_p = cfg.p_event
        contract_yes = event_happened
    else:
        signals = [Signal(s.n_reports, s.n_reports - s.yes_reports) for s in event_signals]
        contract_p = 1 - cfg.p_event
        contract_yes = not event_happened

    agents = build_agents(cfg, clients, rng)
    accounts = {a.agent_id: Account(cfg.starting_cash) for a in agents}
    price_history: list[int | None] = []
    volume_history: list[int] = []
    mm = MarketMaker(spread=cfg.mm_spread, size=cfg.mm_size, impact=cfg.mm_impact) if cfg.market_maker else None
    mm_account = Account(10_000_000)
    rounds = []

    for r in range(cfg.n_rounds):
        decisions = []
        orders = mm.orders() if mm else []
        quote_yes, quote_no = mm.quotes() if mm else (None, None)
        mm_mid = mm.mid if mm else None
        views = []
        for agent, sig in zip(agents, signals):
            acct = accounts[agent.agent_id]
            views.append(MarketView(
                scenario, r, cfg.n_rounds, sig, acct.cash, acct.yes, acct.no,
                list(price_history), list(volume_history), quote_yes, quote_no,
            ))
        # Agents decide simultaneously and independently, so LLM calls for one
        # round can run in parallel. Results are kept in agent order.
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            ds = list(pool.map(lambda av: av[0].decide(av[1]), zip(agents, views)))
        for agent, sig, d in zip(agents, signals, ds):
            if d.order is not None:
                orders.append(d.order)
            decisions.append({
                "agent_id": agent.agent_id,
                "agent_type": agent.agent_type,
                "model": getattr(agent, "model_alias", None),
                "own_posterior": sig.posterior_mean,
                "probability_estimate": d.probability_estimate,
                "action": d.order.side if d.order else "hold",
                "price": d.order.price if d.order else None,
                "quantity": d.order.quantity if d.order else 0,
                "parse_ok": d.parse_ok,
                "reasoning": d.reasoning,
                "meta": d.meta,
            })

        result = clear_round(orders, rng)
        for fill in result.fills:
            (mm_account if fill.agent_id == MM_ID else accounts[fill.agent_id]).apply(fill)
        if mm:
            mm.update(result.clearing_price, result.fills)
        price_history.append(result.clearing_price)
        volume_history.append(result.volume)
        rounds.append({
            "round": r,
            "mm_mid_before": mm_mid,
            "quote_yes": quote_yes,
            "quote_no": quote_no,
            "clearing_price": result.clearing_price,
            "volume": result.volume,
            "best_bid": result.best_bid,
            "best_ask": result.best_ask,
            "fills": [asdict(f) for f in result.fills],
            "decisions": decisions,
        })

    traded = [(p, v) for p, v in zip(price_history, volume_history) if p is not None]
    final_price = traded[-1][0] if traded else None
    final_mid = mm.mid if mm else None
    half = rounds[cfg.n_rounds // 2:]
    late = [(x["clearing_price"], x["volume"]) for x in half if x["clearing_price"] is not None]
    late_vwap = sum(p * v for p, v in late) / sum(v for _, v in late) if late else None

    agent_types = {a.agent_id: (a.agent_type, getattr(a, "model_alias", None)) for a in agents}
    return {
        "market_id": cfg.market_id,
        "config": asdict(cfg),
        "scenario_question": scenario.question,
        "contract_p": contract_p,
        "signals": [asdict(s) for s in signals],
        "pooled_posterior_contract": pooled_posterior(signals),
        "event_happened": event_happened,
        "contract_resolved_yes": contract_yes,
        "rounds": rounds,
        "summary": {
            "final_price": final_price,
            "final_mm_mid": final_mid,
            "late_vwap": late_vwap,
            "total_volume": sum(volume_history),
            "rounds_with_trade": len(traded),
        },
        "market_maker_profit": (mm_account.final_value(contract_yes) - 10_000_000) if mm else None,
        "payoffs": {
            aid: {
                "type": agent_types[aid][0],
                "model": agent_types[aid][1],
                "final_value": acct.final_value(contract_yes),
                "profit": acct.final_value(contract_yes) - cfg.starting_cash,
                "yes": acct.yes,
                "no": acct.no,
            }
            for aid, acct in accounts.items()
        },
    }
