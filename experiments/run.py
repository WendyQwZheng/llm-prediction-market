"""Run an experiment defined in config/experiments.yaml.

Examples
--------
    # Free dry run with the offline mock model (tests the whole pipeline):
    python -m experiments.run e1_calibration --model-a mock

    # Real run:
    python -m experiments.run e1_calibration --model-a deepseek
    python -m experiments.run e3_composition --model-a deepseek --model-b gemini

    # Only print what would run and how many LLM calls it needs:
    python -m experiments.run e1_calibration --model-a deepseek --plan

Each market is saved as one JSON file in results/<experiment>/. Markets
that already have a file are skipped, so an interrupted run can simply be
started again. LLM responses are cached, so nothing is paid for twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

from src.llm.providers import LLMClient, load_model_specs
from src.scenarios import SCENARIO_KEYS
from src.simulate import MarketConfig, run_market

ROOT = Path(__file__).resolve().parents[1]


def expand(agent_list: list[str], a: str, b: str | None) -> list[str]:
    out = []
    for item in agent_list:
        item = item.replace("{A}", a)
        if "{B}" in item:
            if not b:
                raise SystemExit("This experiment needs a second model: add --model-b <alias>.")
            item = item.replace("{B}", b)
        count, _, spec = item.partition("x ")
        out += [spec.strip()] * int(count) if spec else [item]
    return out


def build_configs(name: str, a: str, b: str | None) -> list[tuple[str, MarketConfig]]:
    raw = yaml.safe_load((ROOT / "config" / "experiments.yaml").read_text())
    common, exp = raw["common"], raw[name]
    configs = []
    for comp_name, agent_list in exp["compositions"].items():
        agents = expand(agent_list, a, b)
        for p in exp["p_values"]:
            for frame in exp["frames"]:
                for seed in exp["seeds"]:
                    cfg = MarketConfig(
                        experiment=name, p_event=p, agents=agents, seed=seed,
                        scenario=SCENARIO_KEYS[seed % len(SCENARIO_KEYS)], frame=frame,
                        tags={"composition": comp_name, "model_a": a, "model_b": b},
                        **common,
                    )
                    configs.append((comp_name, cfg))
    return configs


def result_path(name: str, cfg: MarketConfig, out_dir: str = "results") -> Path:
    h = hashlib.sha1(cfg.market_id.encode()).hexdigest()[:12]
    return ROOT / out_dir / name / f"{h}.json"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["e1_calibration", "e2_framing", "e3_composition"])
    ap.add_argument("--model-a", required=True, help="alias from config/models.yaml, e.g. deepseek or mock")
    ap.add_argument("--model-b", help="second model alias (needed for e3_composition)")
    ap.add_argument("--plan", action="store_true", help="only show what would run")
    ap.add_argument("--workers", type=int, default=6, help="parallel LLM calls per round")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--out", default=None, help="results folder (default: results, or results_mock for the mock model)")
    args = ap.parse_args(argv)

    if args.out is None:
        args.out = "results_mock" if args.model_a == "mock" else "results"
    configs = build_configs(args.experiment, args.model_a, args.model_b)
    todo = [(c, cfg) for c, cfg in configs if not result_path(args.experiment, cfg, args.out).exists()]
    calls = sum(cfg.n_rounds * sum(a.startswith("llm:") for a in cfg.agents) for _, cfg in todo)
    print(f"{args.experiment}: {len(configs)} markets, {len(configs) - len(todo)} already done, "
          f"{len(todo)} to run, up to {calls} LLM calls (cached ones are free).")
    if args.plan or not todo:
        return
    real = any(a.startswith("llm:") and a != "llm:mock" for _, cfg in todo for a in cfg.agents)
    if real and not args.yes and input("Start? [y/N] ").strip().lower() != "y":
        return

    specs = load_model_specs()
    aliases = {a.split(":", 1)[1] for _, cfg in todo for a in cfg.agents if a.startswith("llm:")}
    missing = aliases - specs.keys()
    if missing:
        raise SystemExit(f"Unknown model alias(es) {missing}; add them to config/models.yaml.")
    clients = {alias: LLMClient(specs[alias]) for alias in aliases}

    t0 = time.time()
    for i, (comp, cfg) in enumerate(todo, 1):
        for attempt in range(1, 4):
            try:
                record = run_market(cfg, clients, workers=args.workers)
                break
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                if attempt == 3:
                    print(f"\nStopped: {type(exc).__name__}: {exc}\n"
                          "Everything finished so far is saved. Check your internet, then run the same command again.")
                    return
                print(f"Market failed ({type(exc).__name__}); waiting 60s, then retrying it (attempt {attempt + 1}/3). "
                      "Answered calls are cached, so this costs nothing extra.")
                time.sleep(60)
        record["composition"] = comp
        out = result_path(args.experiment, cfg, args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1))
        price = record["summary"]["final_mm_mid"]
        made = sum(c.calls_made for c in clients.values())
        print(f"[{i}/{len(todo)}] {comp:16s} p={cfg.p_event:.2f} {cfg.frame:8s} seed={cfg.seed} "
              f"-> price {price:.1f}c | calls so far {made} | {time.time() - t0:.0f}s", flush=True)

    for alias, c in clients.items():
        print(f"{alias}: {c.calls_made} new API calls, {c.cache_hits} served from cache")


if __name__ == "__main__":
    sys.exit(main())
