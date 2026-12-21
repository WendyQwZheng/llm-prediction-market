"""Event descriptions shown to agents.

Each scenario describes one event in two equivalent wordings:
- positive frame: the contract asks whether the event HAPPENS
- negative frame: the contract asks whether it does NOT happen

The events are fictional on purpose, so LLMs cannot use real-world
knowledge. Their only information is the reports the simulator gives them.

In the negative frame the contract's YES outcome is the complement, so the
true probability of the contract is 1 - p and the reports are worded in
terms of the negative outcome. Analysis converts everything back to the
probability of the underlying event before comparing frames.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    key: str
    frame: str  # "positive" or "negative"
    question: str  # the contract question; YES pays $1
    report_yes: str  # how a report supporting YES is phrased
    report_no: str


_PAIRS = {
    "shipment": (
        "Will the cargo shipment from Port Aldren arrive on schedule?",
        "arrives on schedule", "arrives late",
        "Will the cargo shipment from Port Aldren arrive late?",
    ),
    "harvest": (
        "Will the Velmont valley harvest exceed its target this season?",
        "exceeds the target", "falls short of the target",
        "Will the Velmont valley harvest fall short of its target this season?",
    ),
    "launch": (
        "Will the Kestrel-4 research satellite launch succeed?",
        "launch succeeds", "launch fails",
        "Will the Kestrel-4 research satellite launch fail?",
    ),
    "vote": (
        "Will the Orrin town council approve the new library budget?",
        "budget approved", "budget rejected",
        "Will the Orrin town council reject the new library budget?",
    ),
}

SCENARIO_KEYS = list(_PAIRS)


def get_scenario(key: str, frame: str = "positive") -> Scenario:
    pos_q, yes_word, no_word, neg_q = _PAIRS[key]
    if frame == "positive":
        return Scenario(key, frame, pos_q, yes_word, no_word)
    if frame == "negative":
        return Scenario(key, frame, neg_q, no_word, yes_word)
    raise ValueError(f"unknown frame {frame!r}")
