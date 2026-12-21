"""Human benchmark: calibration of real Kalshi markets.

For each settled market we need two numbers:
  1. the YES price some hours BEFORE the market closed, and
  2. whether it actually resolved YES.
Grouping markets by price then shows how often "10-cent" events really
happened, i.e. the human calibration curve that the simulated LLM crowds
are compared with.

Why not the last traded price? Right before close the answer is usually
known and prices collapse to ~1c or ~99c, which makes any market look
perfectly calibrated. Taking the price a fixed number of hours before
close (default 12) avoids that look-ahead trap.

Run (on a computer with internet access; no API key is needed):
    python -m src.kalshi --series KXHIGHNY KXHIGHCHI KXHIGHMIA KXHIGHAUS --max-per-series 500
Output: data/kalshi_calibration.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import requests

BASE = "https://external-api.kalshi.com/trade-api/v2"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERIES = ["KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN", "KXHIGHLAX", "KXHIGHPHIL"]


def _get(session: requests.Session, path: str, params: dict | None = None, pause: float = 0.12) -> dict | None:
    for attempt in range(5):
        r = session.get(BASE + path, params=params, timeout=30)
        time.sleep(pause)  # stay well under rate limits
        if r.status_code == 404:
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Kalshi API kept failing for {path}")


def list_settled_markets(session, series: str, limit_total: int) -> list[dict]:
    """Settled markets of one series, from both the historical and live tiers."""
    markets: list[dict] = []
    for path, extra in (("/historical/markets", {}), ("/markets", {"status": "settled"})):
        cursor = ""
        while len(markets) < limit_total:
            params = {"series_ticker": series, "limit": 1000, **extra}
            if cursor:
                params["cursor"] = cursor
            data = _get(session, path, params)
            if not data:
                break
            batch = data.get("markets", [])
            markets += [m | {"_tier": "historical" if "historical" in path else "live"} for m in batch]
            cursor = data.get("cursor") or ""
            if not batch or not cursor:
                break
    seen, unique = set(), []
    for m in markets:
        if m["ticker"] not in seen and m.get("result") in ("yes", "no"):
            seen.add(m["ticker"])
            unique.append(m)
    return unique[:limit_total]


def _iso_to_ts(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def _f(x) -> float | None:
    try:
        return float(x) if x is not None else None
    except (TypeError, ValueError):
        return None


def price_before_close(candles: list[dict], close_ts: int, hours_before: float, max_spread: float = 0.10):
    """Pick the last hourly candle ending at or before (close - hours_before).

    Uses the candle's last trade price; if no trade happened in that hour,
    uses the bid/ask midpoint when the spread is narrow enough to be
    meaningful. Returns (price_in_dollars, source) or (None, reason).
    """
    target = close_ts - int(hours_before * 3600)
    eligible = [c for c in candles if c.get("end_period_ts", 0) <= target]
    if not eligible:
        return None, "no_candle_before_target"
    c = max(eligible, key=lambda c: c["end_period_ts"])
    if target - c["end_period_ts"] > 6 * 3600:
        return None, "nearest_candle_too_old"
    trade = _f((c.get("price") or {}).get("close"))
    if trade is not None:
        return trade, "last_trade"
    bid = _f((c.get("yes_bid") or {}).get("close"))
    ask = _f((c.get("yes_ask") or {}).get("close"))
    if bid is not None and ask is not None and 0 < ask - bid <= max_spread:
        return (bid + ask) / 2, "mid_quote"
    return None, "no_price"


def fetch_candles(session, market: dict, hours_before: float) -> list[dict]:
    close_ts = _iso_to_ts(market["close_time"])
    params = {"start_ts": close_ts - int((hours_before + 48) * 3600), "end_ts": close_ts, "period_interval": 60}
    data = _get(session, f"/historical/markets/{market['ticker']}/candlesticks", params)
    if data is None:  # recent markets are still in the live tier
        series = market.get("series_ticker") or market["event_ticker"].split("-")[0]
        data = _get(session, f"/series/{series}/markets/{market['ticker']}/candlesticks", params)
    return (data or {}).get("candlesticks", [])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", nargs="+", default=DEFAULT_SERIES)
    ap.add_argument("--max-per-series", type=int, default=500)
    ap.add_argument("--hours-before", type=float, default=12.0)
    ap.add_argument("--min-volume", type=float, default=50.0, help="skip markets with fewer contracts traded")
    ap.add_argument("--out", default=str(ROOT / "data" / "kalshi_calibration.csv"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["series", "ticker", "title", "close_time", "volume", "price", "price_source", "resolved_yes", "tier"]
    skipped: dict[str, int] = {}
    n_rows = 0
    with requests.Session() as session, out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for series in args.series:
            markets = list_settled_markets(session, series, args.max_per_series)
            print(f"{series}: {len(markets)} settled markets found")
            for i, m in enumerate(markets, 1):
                vol = _f(m.get("volume_fp")) or 0.0
                if vol < args.min_volume:
                    skipped["low_volume"] = skipped.get("low_volume", 0) + 1
                    continue
                candles = fetch_candles(session, m, args.hours_before)
                price, source = price_before_close(candles, _iso_to_ts(m["close_time"]), args.hours_before)
                if price is None:
                    skipped[source] = skipped.get(source, 0) + 1
                    continue
                writer.writerow({
                    "series": series, "ticker": m["ticker"], "title": m.get("title", ""),
                    "close_time": m["close_time"], "volume": vol, "price": price,
                    "price_source": source, "resolved_yes": int(m["result"] == "yes"), "tier": m["_tier"],
                })
                n_rows += 1
                if i % 50 == 0:
                    print(f"  {i}/{len(markets)} processed, {n_rows} rows written", flush=True)
    print(f"Done: {n_rows} markets written to {out}. Skipped: {skipped}")


if __name__ == "__main__":
    main()
