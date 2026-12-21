import random

from src.market import Account, Fill, Order, clear_round


def rng():
    return random.Random(0)


def test_no_trade_when_bid_below_ask():
    # YES buyer will pay at most 40; NO buyer needs YES >= 70 (pays at most 30 for NO).
    orders = [Order("a", "buy_yes", 40, 5), Order("b", "buy_no", 30, 5)]
    res = clear_round(orders, rng())
    assert res.clearing_price is None and res.volume == 0


def test_simple_cross_clears_between_limits():
    # YES up to 60, NO up to 50 (i.e. YES-equivalent ask 50): any price 50..60 works.
    orders = [Order("a", "buy_yes", 60, 10), Order("b", "buy_no", 50, 10)]
    res = clear_round(orders, rng())
    assert res.volume == 10
    assert 50 <= res.clearing_price <= 60


def test_payments_sum_to_one_dollar_per_pair():
    orders = [Order("a", "buy_yes", 70, 4), Order("b", "buy_no", 40, 4)]
    res = clear_round(orders, rng())
    yes_paid = sum(f.price_paid * f.quantity for f in res.fills if f.side == "buy_yes")
    no_paid = sum(f.price_paid * f.quantity for f in res.fills if f.side == "buy_no")
    assert yes_paid + no_paid == 100 * res.volume


def test_no_one_pays_more_than_their_limit():
    r = random.Random(1)
    for _ in range(500):
        orders = [Order(f"x{i}", r.choice(["buy_yes", "buy_no"]), r.randint(1, 99), r.randint(1, 10)) for i in range(8)]
        res = clear_round(orders, random.Random(2))
        limits = {o.agent_id: o for o in orders}
        for f in res.fills:
            assert f.price_paid <= limits[f.agent_id].price
            assert f.quantity <= limits[f.agent_id].quantity


def test_volume_balanced_on_both_sides():
    r = random.Random(3)
    for _ in range(500):
        orders = [Order(f"x{i}", r.choice(["buy_yes", "buy_no"]), r.randint(1, 99), r.randint(1, 10)) for i in range(8)]
        res = clear_round(orders, random.Random(4))
        yes_q = sum(f.quantity for f in res.fills if f.side == "buy_yes")
        no_q = sum(f.quantity for f in res.fills if f.side == "buy_no")
        assert yes_q == no_q == res.volume


def test_price_priority_on_long_side():
    # Two YES buyers, one NO seller of 5. The higher YES bid must be filled first.
    orders = [Order("hi", "buy_yes", 80, 5), Order("lo", "buy_yes", 55, 5), Order("n", "buy_no", 50, 5)]
    res = clear_round(orders, rng())
    filled = {f.agent_id: f.quantity for f in res.fills if f.side == "buy_yes"}
    assert filled.get("hi") == 5 and "lo" not in filled


def test_account_settlement():
    acct = Account(cash=1000)
    acct.apply(Fill("a", "buy_yes", 5, 30))
    acct.apply(Fill("a", "buy_no", 2, 60))
    assert acct.cash == 1000 - 150 - 120
    assert acct.final_value(True) == acct.cash + 500
    assert acct.final_value(False) == acct.cash + 200
