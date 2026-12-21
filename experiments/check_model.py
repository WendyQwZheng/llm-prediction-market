"""Send ONE test decision to a model and show what comes back.

Run this before an experiment to confirm the API key, the model name and
the JSON format all work (costs a fraction of a cent):

    python -m experiments.check_model deepseek
    python -m experiments.check_model gemini
"""

from __future__ import annotations

import sys

from src.agents.base import MarketView
from src.agents.llm_agent import LLMAgent, build_user_prompt
from src.llm.providers import LLMClient, load_model_specs
from src.scenarios import get_scenario
from src.signals import Signal


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    alias = sys.argv[1]
    specs = load_model_specs()
    if alias not in specs:
        raise SystemExit(f"Unknown alias {alias!r}. Options: {', '.join(specs)}")
    client = LLMClient(specs[alias])
    view = MarketView(get_scenario("shipment"), 1, 10, Signal(20, 4), 9500, 5, 0, [48], [12], 45, 59)
    print("=== PROMPT (user part) ===\n" + build_user_prompt(view, 20))
    agent = LLMAgent("check", client, sample_id="check_model")
    d = agent.decide(view)
    print("=== RAW RESPONSE ===\n" + d.raw_response)
    print("=== PARSED ===")
    print(f"parse_ok={d.parse_ok}  probability={d.probability_estimate}  order={d.order}  meta={d.meta}")
    print(f"reasoning: {d.reasoning}")
    correct = (4 + 1) / (20 + 2)
    print(f"(For reference, the Bayesian answer from these reports alone is {correct:.3f}.)")
    print("OK" if d.parse_ok else "PROBLEM: the response could not be parsed. See README > Troubleshooting.")


if __name__ == "__main__":
    main()
