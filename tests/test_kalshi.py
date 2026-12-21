"""Offline tests for the Kalshi parsing logic, using the documented response format."""

from src.kalshi import _iso_to_ts, price_before_close

CLOSE = _iso_to_ts("2026-08-03T04:59:00Z")


def candle(hours_before_close, trade=None, bid=None, ask=None):
    return {
        "end_period_ts": CLOSE - int(hours_before_close * 3600),
        "price": {"close": None if trade is None else f"{trade:.4f}"},
        "yes_bid": {"close": None if bid is None else f"{bid:.4f}"},
        "yes_ask": {"close": None if ask is None else f"{ask:.4f}"},
    }


def test_uses_price_before_target_not_last_price():
    candles = [candle(20, 0.30), candle(13, 0.35), candle(11, 0.80), candle(1, 0.99)]
    assert price_before_close(candles, CLOSE, 12) == (0.35, "last_trade")


def test_falls_back_to_midquote_when_no_trade():
    candles = [candle(12.5, bid=0.20, ask=0.26)]
    price, src = price_before_close(candles, CLOSE, 12)
    assert src == "mid_quote" and abs(price - 0.23) < 1e-9


def test_rejects_wide_spread_and_stale_candles():
    assert price_before_close([candle(12.5, bid=0.0, ask=1.0)], CLOSE, 12)[0] is None
    assert price_before_close([candle(30, 0.4)], CLOSE, 12) == (None, "nearest_candle_too_old")
    assert price_before_close([candle(2, 0.4)], CLOSE, 12) == (None, "no_candle_before_target")
