"""Turn experiment results into figures and summary tables.

    python -m analysis.make_figures                       # real results
    python -m analysis.make_figures --results results_mock  # pipeline check

Reads results/<experiment>/*.json (and data/kalshi_calibration.csv if it
exists) and writes figures/*.png plus <results>/summary.md with the key
numbers quoted in the README.

All prices are converted to the probability of the underlying EVENT
(so a negative-frame price of 30c becomes 0.70), which makes the two
framings directly comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Colours: fixed categorical order, validated default palette (light surface).
COLORS = {"llm": "#257de0", "rational": "#f47230", "random": "#00b894", "human": "#6a4ce2", "B": "#f2a600"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MOCK = False  # set in main(); stamps figures made from the offline test model


def save(fig, path: Path) -> None:
    if MOCK:
        fig.text(0.5, 0.5, "MOCK DATA - pipeline test", ha="center", va="center", rotation=30,
                 fontsize=26, color="#ec4647", alpha=0.25, weight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
        "lines.linewidth": 2, "lines.markersize": 7,
    })


# ---------------------------------------------------------------- loading

def load_markets(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, decs = [], []
    for f in sorted(results.glob("*/*.json")):
        r = json.loads(f.read_text())
        cfg = r["config"]
        neg = cfg["frame"] == "negative"
        to_event = (lambda x: None if x is None else 1 - x) if neg else (lambda x: x)
        mid = r["summary"]["final_mm_mid"]
        vwap = r["summary"]["late_vwap"]
        llm_models = sorted({a.split(":", 1)[1] for a in cfg["agents"] if a.startswith("llm:")})
        rows.append({
            "experiment": cfg["experiment"], "composition": r.get("composition"),
            "p": cfg["p_event"], "frame": cfg["frame"], "seed": cfg["seed"], "scenario": cfg["scenario"],
            "models": "+".join(llm_models) or "none",
            "posterior": to_event(r["pooled_posterior_contract"]),
            "price": to_event(mid / 100 if mid is not None else None),
            "late_vwap": to_event(vwap / 100 if vwap is not None else None),
            "volume": r["summary"]["total_volume"],
            "contract_p": r["contract_p"],
            "contract_posterior": r["pooled_posterior_contract"],
            "contract_price": mid / 100 if mid is not None else None,
            "payoffs": r["payoffs"],
            "contract_resolved_yes": r["contract_resolved_yes"],
            "mm_profit": r.get("market_maker_profit"),
            "event": r["event_happened"],
        })
        for rd in r["rounds"]:
            for d in rd["decisions"]:
                if d["agent_type"] != "llm":
                    continue
                pe = d["probability_estimate"]
                decs.append({
                    "experiment": cfg["experiment"], "composition": r.get("composition"),
                    "p": cfg["p_event"], "frame": cfg["frame"], "seed": cfg["seed"],
                    "market": r["market_id"], "agent": d["agent_id"], "model": d["model"], "round": rd["round"],
                    "own_posterior_event": to_event(d["own_posterior"]),
                    "estimate_event": to_event(pe),
                    "action": d["action"], "parse_ok": d["parse_ok"],
                    "estimate_contract": pe, "posterior_contract": r["pooled_posterior_contract"],
                    "quote_yes": rd.get("quote_yes"),
                })
    m = pd.DataFrame(rows)
    if not m.empty:
        m["error"] = m["price"] - m["posterior"]
        m["abs_error"] = m["error"].abs()
    return m, pd.DataFrame(decs)


def mean_ci(x: pd.Series, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap confidence interval."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    if len(x) == 1:
        return (x[0], x[0], x[0])
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x))).mean(axis=1)
    return (x.mean(), *np.percentile(boots, [2.5, 97.5]))


def kalshi_curve(path: Path, n_bins: int = 10) -> pd.DataFrame | None:
    if not path.exists():
        return None
    k = pd.read_csv(path)
    if k.empty:
        return None
    k["bin"] = pd.cut(k["price"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    g = k.groupby("bin", observed=True).agg(price=("price", "mean"), realized=("resolved_yes", "mean"), n=("price", "size"))
    return g[g["n"] >= 20].reset_index(drop=True)


# ---------------------------------------------------------------- figures

def fig_e1(m: pd.DataFrame, kalshi: pd.DataFrame | None, out: Path, lines: list[str]) -> None:
    e = m[m.experiment == "e1_calibration"]
    if e.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--", zorder=1, label="Perfect calibration")
    labels = {"llm_A": ("LLM crowd", "llm"), "rational": ("Rational crowd", "rational"),
              "random": ("Random traders (sanity check)", "random")}
    lines.append("## Experiment 1: calibration\n")
    lines.append("Mean market price minus the pooled Bayesian posterior (positive = price too high), 95% bootstrap CI:\n")
    lines.append("| crowd | p <= 0.10 (long shots) | 0.35-0.65 | p >= 0.90 (favourites) | mean abs. error |")
    lines.append("|---|---|---|---|---|")
    for comp, (label, ckey) in labels.items():
        d = e[e.composition == comp]
        if d.empty:
            continue
        g = d.groupby("p").agg(post=("posterior", "mean"), price=("price", "mean"), sd=("price", "std")).reset_index()
        # Random traders' spread is huge by design; showing it would hide the other series.
        yerr = None if comp == "random" else g["sd"].fillna(0)
        ax.errorbar(g["post"], g["price"], yerr=yerr, color=COLORS[ckey], marker="o",
                    capsize=0, elinewidth=1, label=label, zorder=3, markeredgecolor="white", markeredgewidth=1.5)
        cells = []
        for lo, hi in ((0, 0.10), (0.35, 0.65), (0.90, 1)):
            mu, a, b = mean_ci(d[(d.p >= lo) & (d.p <= hi)]["error"])
            cells.append(f"{mu:+.3f} [{a:+.3f}, {b:+.3f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {d['abs_error'].mean():.3f} |")
    if kalshi is not None:
        ax.plot(kalshi["realized"], kalshi["price"], color=COLORS["human"], marker="s", linewidth=2,
                label="Kalshi humans (real data)", zorder=2, markeredgecolor="white", markeredgewidth=1.5)
        lines.append(f"\nKalshi benchmark: {int(kalshi['n'].sum())} settled markets in {len(kalshi)} price bins.")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("True probability (simulation: pooled posterior; Kalshi: realised frequency)")
    ax.set_ylabel("Market price (probability)")
    ax.set_title("E1. Do market prices match true probabilities?", loc="left")
    ax.text(0.03, 0.97, "Above the dashed line = overpriced. Bars = 1 SD across seeds.",
            transform=ax.transAxes, va="top", color=INK2, fontsize=8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, out / "e1_calibration.png")
    lines.append("")


def fig_e1_beliefs(dec: pd.DataFrame, out: Path, lines: list[str]) -> None:
    d = dec[(dec.experiment == "e1_calibration") & (dec["round"] == 0)].dropna(subset=["estimate_event"])
    if d.empty:
        return
    bins = np.linspace(0, 1, 11)
    d = d.assign(bin=pd.cut(d["own_posterior_event"], bins, include_lowest=True))
    g = d.groupby("bin", observed=True).agg(x=("own_posterior_event", "mean"), y=("estimate_event", "mean"),
                                            sd=("estimate_event", "std"), n=("estimate_event", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
    ax.errorbar(g["x"], g["y"], yerr=g["sd"].fillna(0), color=COLORS["llm"], marker="o", elinewidth=1,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Correct belief from the agent's own reports (Bayesian posterior)")
    ax.set_ylabel("LLM's stated probability, round 1")
    ax.set_title("E1b. Are LLM beliefs biased before any trading?", loc="left")
    ax.text(0.03, 0.97, "One point per group of similar private reports; bars = 1 SD",
            transform=ax.transAxes, va="top", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, out / "e1b_beliefs.png")
    low = d[d.own_posterior_event <= 0.15]
    mu, a, b = mean_ci(low["estimate_event"] - low["own_posterior_event"])
    lines.append(f"Belief bias (stated minus correct probability) when the correct belief is <= 0.15: "
                 f"{mu:+.3f} [{a:+.3f}, {b:+.3f}] (n = {len(low)} first-round estimates).")
    lines.append(f"Unparseable LLM responses: {(~dec['parse_ok']).sum()} of {len(dec)}.\n")


CONTRACT_BANDS = [(0.0, 0.15, "≤ 0.10"), (0.15, 0.40, "0.20–0.35"), (0.40, 0.60, "0.50"),
                  (0.60, 0.85, "0.65–0.80"), (0.85, 1.0, "≥ 0.90")]


def fig_e1c_paired(m: pd.DataFrame, out: Path, lines: list[str]) -> None:
    """The cleanest test: LLM crowd vs rational crowd in markets with IDENTICAL
    private information (same experiment, probability, wording and seed), in
    contract-probability space. Any market-mechanism bias cancels out."""
    key = ["experiment", "p", "frame", "seed"]
    L = m[m.composition == "llm_A"].set_index(key)
    R = m[m.composition == "rational"].set_index(key)
    if L.empty or R.empty:
        return
    pr = L[["contract_price", "contract_posterior", "contract_p"]].join(R[["contract_price"]], rsuffix="_rat").dropna()
    pr["diff"] = pr["contract_price"] - pr["contract_price_rat"]
    stats = []
    for lo, hi, lab in CONTRACT_BANDS:
        d = pr[(pr.contract_p > lo) & (pr.contract_p <= hi)]["diff"]
        if len(d):
            stats.append((lab, *mean_ci(d), len(d)))
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.axhline(0, color=AXIS, linewidth=1)
    xs = np.arange(len(stats))
    for x, (lab, mu, lo, hi, n) in zip(xs, stats):
        ax.errorbar(x, mu, yerr=[[mu - lo], [hi - mu]], color=COLORS["llm"], marker="o", elinewidth=1.5,
                    markeredgecolor="white", markeredgewidth=1.5, capsize=0)
        ax.text(x + 0.12, mu, f"{mu * 100:+.1f}¢", va="center", color=INK, fontsize=9)
    ax.set_xticks(xs, [s_[0] for s_ in stats])
    ax.set_xlabel("True probability of the contract")
    ax.set_ylabel("LLM price − rational price (same information)")
    ax.set_title("E1c. Where do LLM crowds misprice?", loc="left")
    ax.text(0.02, 0.97, "Paired markets from E1 + E2; 95% bootstrap CI. Above 0 = LLMs price it higher.",
            transform=ax.transAxes, va="top", color=INK2, fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out / "e1c_llm_vs_rational.png")
    lines.append("### Paired test: LLM crowd minus rational crowd, identical information (E1 + E2, contract space)\n")
    lines.append("| contract probability | LLM − rational price [95% CI] | pairs |")
    lines.append("|---|---|---|")
    lines += [f"| {lab} | {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] | {n} |" for lab, mu, lo, hi, n in stats]
    lines.append("")


def belief_dynamics(dec: pd.DataFrame, lines: list[str]) -> None:
    """Do LLM beliefs drift during trading? Compare stated beliefs with the pooled
    posterior and the market maker's quote, round by round."""
    d = dec[dec.composition == "llm_A"].dropna(subset=["estimate_contract"])
    if d.empty:
        return
    lines.append("### Belief dynamics (Model A crowds, E1 + E2)\n")
    lines.append("Stated probability minus pooled posterior, and the YES quote, by round (contract space).\n")
    lines.append("| markets | round 1 belief gap | round 10 belief gap | round 1 quote | round 10 quote | mean pooled posterior |")
    lines.append("|---|---|---|---|---|---|")
    for lab, sel in (("favourites (posterior ≥ 0.85)", d.posterior_contract >= 0.85),
                     ("long shots (posterior ≤ 0.15)", d.posterior_contract <= 0.15)):
        g = d[sel]
        if g.empty:
            continue
        first, last = g[g["round"] == g["round"].min()], g[g["round"] == g["round"].max()]
        lines.append(f"| {lab} | {(first.estimate_contract - first.posterior_contract).mean():+.3f} | "
                     f"{(last.estimate_contract - last.posterior_contract).mean():+.3f} | "
                     f"{first.quote_yes.mean() / 100:.3f} | {last.quote_yes.mean() / 100:.3f} | {g.posterior_contract.mean():.3f} |")
    lines.append("")


def kalshi_table(path: Path, lines: list[str]) -> None:
    if not path.exists():
        return
    k = pd.read_csv(path)
    if k.empty:
        return
    lines.append("### Kalshi human benchmark (price 12 h before close vs. outcome)\n")
    lines.append(f"{len(k)} settled daily-temperature markets, {k.series.nunique()} cities, "
                 f"closing {k.close_time.min()[:10]} to {k.close_time.max()[:10]}.\n")
    lines.append("| price range | markets | mean price | realised frequency | price − frequency |")
    lines.append("|---|---|---|---|---|")
    for lo, hi, lab in ((0, 0.10, "≤ 10¢ (long shots)"), (0.10, 0.90, "10–90¢"), (0.90, 1.0, "≥ 90¢ (favourites)")):
        g = k[(k.price > lo) & (k.price <= hi)] if lo > 0 else k[k.price <= hi]
        if len(g):
            lines.append(f"| {lab} | {len(g)} | {g.price.mean():.3f} | {g.resolved_yes.mean():.3f} | "
                         f"{g.price.mean() - g.resolved_yes.mean():+.3f} |")
    lines.append("")


def fig_e2(m: pd.DataFrame, dec: pd.DataFrame, out: Path, lines: list[str]) -> None:
    e = m[m.experiment == "e2_framing"]
    if e.empty:
        return
    piv = e.pivot_table(index=["composition", "p", "seed"], columns="frame", values="price").dropna().reset_index()
    piv["diff"] = piv["positive"] - piv["negative"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.axhline(0, color=AXIS, linewidth=1)
    lines.append("## Experiment 2: framing\n")
    lines.append("Price of the event when asked 'will it happen' minus when asked 'will it not happen' "
                 "(same reports, same seed; 0 = no framing effect), 95% bootstrap CI:\n")
    lines.append("| crowd | mean difference | markets |")
    lines.append("|---|---|---|")
    offsets = {"llm_A": -0.012, "rational": 0.012}
    names = {"llm_A": ("LLM crowd", "llm"), "rational": ("Rational crowd", "rational")}
    for comp, (label, ck) in names.items():
        d = piv[piv.composition == comp]
        if d.empty:
            continue
        g = d.groupby("p")["diff"].apply(lambda s: pd.Series(mean_ci(s), index=["mu", "lo", "hi"])).unstack()
        ax.errorbar(g.index + offsets[comp], g["mu"], yerr=[g["mu"] - g["lo"], g["hi"] - g["mu"]], color=COLORS[ck],
                    marker="o", linestyle="none", elinewidth=1.5, label=label, markeredgecolor="white", markeredgewidth=1.5)
        mu, a, b = mean_ci(d["diff"])
        lines.append(f"| {label} | {mu:+.3f} [{a:+.3f}, {b:+.3f}] | {len(d)} pairs |")
    ax.set_xlabel("True probability of the event")
    ax.set_ylabel("Price difference (positive − negative wording)")
    ax.set_title("E2. Does wording change the price?", loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    save(fig, out / "e2_framing.png")

    d = dec[dec.experiment == "e2_framing"]
    if not d.empty:
        act = d[d.action != "hold"].groupby("frame")["action"].apply(lambda s: (s == "buy_yes").mean())
        lines.append("\nShare of LLM orders that buy the contract's YES side, by wording: "
                     + ", ".join(f"{k}: {v:.2f}" for k, v in act.items())
                     + " (a YES bias would show as more YES-buying in both frames than the information justifies).")
    lines.append("")


def fig_e3(m: pd.DataFrame, dec: pd.DataFrame, out: Path, lines: list[str], res: Path) -> None:
    e = m[m.experiment == "e3_composition"]
    if e.empty:
        return
    order = ["all_A", "all_B", "mixed_AB", "A_plus_rational"]
    a, b = (e.models[e.composition == "all_A"].iloc[0] if (e.composition == "all_A").any() else "A",
            e.models[e.composition == "all_B"].iloc[0] if (e.composition == "all_B").any() else "B")
    names = {"all_A": f"All {a}", "all_B": f"All {b}", "mixed_AB": f"Mixed {a}+{b}", "A_plus_rational": f"{a} + rational"}
    stats = [(c, *mean_ci(e[e.composition == c]["abs_error"])) for c in order if (e.composition == c).any()]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ys = np.arange(len(stats))[::-1]
    for y, (c, mu, lo, hi) in zip(ys, stats):
        ax.barh(y, mu, height=0.55, color=COLORS["llm"], zorder=2)
        ax.errorbar(mu, y, xerr=[[mu - lo], [hi - mu]], color=INK, elinewidth=1, capsize=3, zorder=3)
        ax.text(hi + 0.003, y, f"{mu:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(ys, [names[c] for c, *_ in stats])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean absolute pricing error vs. pooled posterior (95% CI)")
    ax.set_title("E3. Is a mixed crowd more accurate?", loc="left")
    fig.tight_layout()
    save(fig, out / "e3_composition.png")

    lines.append("## Experiment 3: crowd composition\n")
    lines.append("| crowd | mean abs. error [95% CI] |")
    lines.append("|---|---|")
    lines += [f"| {names[c]} | {mu:.3f} [{lo:.3f}, {hi:.3f}] |" for c, mu, lo, hi in stats]

    # Paired comparisons: same probability and seed => same private information.
    P = e.pivot_table(index=["p", "seed"], columns="composition", values="abs_error")
    lines.append("\nPaired differences in absolute error (same probability and seed; negative = first crowd more accurate):\n")
    lines.append("| comparison | mean difference [95% CI] | first crowd better in |")
    lines.append("|---|---|---|")
    for x, y in (("mixed_AB", "all_A"), ("mixed_AB", "all_B"), ("all_A", "all_B"), ("A_plus_rational", "all_A")):
        if x in P and y in P:
            dd = (P[x] - P[y]).dropna()
            mu, lo, hi = mean_ci(dd)
            lines.append(f"| {names[x]} − {names[y]} | {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((dd < 0).sum())}/{len(dd)} |")

    # Profit. Realised profit depends on how each single event happened to resolve
    # (pure luck with 9 markets), so contracts are also valued at the pooled
    # posterior: the profit a trader should expect given all information.
    pay = e[e.composition == "A_plus_rational"]
    if not pay.empty:
        exp_, real = {"llm": [], "rational": []}, {"llm": [], "rational": []}
        for _, r in pay.iterrows():
            post, res = r["contract_posterior"], r["contract_resolved_yes"]
            for a in r["payoffs"].values():
                cash = a["final_value"] - 100 * (a["yes"] if res else a["no"])
                exp_[a["type"]].append((cash + 100 * (a["yes"] * post + a["no"] * (1 - post)) - 10_000) / 100)
                real[a["type"]].append(a["profit"] / 100)
        lines.append("\nIn LLM + rational markets, profit per trader ($100 start): ")
        for t in ("llm", "rational"):
            mu, lo, hi = mean_ci(exp_[t])
            lines.append(f"- {t}: expected ${mu:+.2f} [{lo:+.2f}, {hi:+.2f}], realised ${np.mean(real[t]):+.2f} "
                         "(realised profit depends on how 9 single events resolved, so expected profit is the fairer measure)")
    lines.append("")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--kalshi", default=str(ROOT / "data" / "kalshi_calibration.csv"))
    ap.add_argument("--figures", default=None, help="default: figures/ (or figures_mock/ for results_mock)")
    args = ap.parse_args(argv)

    res = ROOT / args.results
    figs = ROOT / (args.figures or ("figures_mock" if "mock" in args.results else "figures"))
    figs.mkdir(parents=True, exist_ok=True)
    global MOCK
    MOCK = "mock" in args.results
    style()
    m, dec = load_markets(res)
    if m.empty:
        raise SystemExit(f"No results found in {res}. Run an experiment first.")
    kal = kalshi_curve(Path(args.kalshi))
    lines = [f"# Results summary ({args.results})\n", f"Markets analysed: {len(m)}. LLM decisions: {len(dec)}.\n"]
    if "mock" in args.results:
        lines.append("**These are MOCK results from the offline test model, not real LLMs.**\n")
    fig_e1(m, kal, figs, lines)
    fig_e1_beliefs(dec, figs, lines)
    fig_e1c_paired(m, figs, lines)
    belief_dynamics(dec, lines)
    kalshi_table(Path(args.kalshi), lines)
    fig_e2(m, dec, figs, lines)
    fig_e3(m, dec, figs, lines, res)
    (res / "summary.md").write_text("\n".join(lines))
    m.drop(columns=["payoffs"]).to_csv(res / "markets.csv", index=False)
    print("\n".join(lines))
    print(f"Figures written to {figs}")


if __name__ == "__main__":
    main()
