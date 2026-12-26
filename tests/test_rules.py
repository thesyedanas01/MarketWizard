"""The rule language: no piece sees the future, every piece computes what it says, and trades add up."""
import time

import numpy as np
import pandas as pd
import pytest

import rules
from market import FILE, SLOTS, load
from rules import DAYS, EARLIER, MAX_PIECES, RECENT, SINCE, WINDOWS, Desk, pieces, random_rule, score, text, unit
from test_market import fake

pytestmark = pytest.mark.no_data
CLOSE = ("close", 0)
MOMENTUM = ("gt", CLOSE, ("add", ("at", ("open", 0), 31),
                          ("day_mean", ("abs", ("sub", CLOSE, ("at", ("open", 0), 31))), 14)))


def market(days=60, seed=0):
    m = fake(days, seed)
    rng = np.random.default_rng(seed + 100)
    shape = m["open"].shape
    return {**m, "volume": rng.lognormal(6, 1, shape).round(), "can": rng.random(shape) > 0.02,
            "cost": np.full(shape, 1e-4)}


def some_rules(n, seed=0):
    rng = np.random.default_rng(seed)
    return [random_rule(rng) for _ in range(n)]


def test_random_rules_fit_together():
    found = some_rules(3000)
    assert all(unit(r) == "yes/no" and pieces(r) <= MAX_PIECES for r in found)
    used = str(found)
    assert all(f"'{op}'" in used for op in [*WINDOWS, "abs", "add", "sub", "mul", "div", "min", "max", "and", "or"])
    assert unit(MOMENTUM) == "yes/no" and pieces(MOMENTUM) <= MAX_PIECES  # a known edge can be written


@pytest.mark.parametrize("wrong", [
    ("gt", CLOSE, ("volume", 0)), ("gt", CLOSE, ("close", 1)), ("add", CLOSE, CLOSE), ("abs", CLOSE),
    ("mean", CLOSE, 0), ("mean", CLOSE, -1), ("ago", CLOSE, -1), ("day_ago", CLOSE, 0), ("at", CLOSE, 44)])
def test_wrong_units_and_windows_are_refused(wrong):
    with pytest.raises(ValueError):
        unit(wrong)


def spoil(m, cut):
    """The same market with every candle from `cut` on replaced."""
    other = market(len(m["open"]), seed=9)
    out = {}
    for k, v in m.items():
        flat = v.reshape(-1, 3).copy()
        flat[cut:] = other[k].reshape(-1, 3)[cut:] + (0.5 if k in ("open", "high", "low", "close") else 0)
        out[k] = flat.reshape(v.shape)
    return out


def positions(desk, rule):
    return desk.trade(rule)[0].reshape(-1, 3)


def leaks(found, m, cuts):
    """Rules whose positions before or at a cut change when everything from the cut on does."""
    desk, bad = Desk(m), set()
    before = [positions(desk, r) for r in found]
    for cut in cuts:
        other = spoil(m, cut)
        other["can"] = m["can"]
        desk = Desk(other)
        bad |= {r for r, p in zip(found, before) if (positions(desk, r)[:cut + 1] != p[:cut + 1]).any()}
    return bad


def test_no_rule_sees_the_future():
    """The position during candle `cut` may use candles before it, and nothing of it or after it."""
    found = [*some_rules(600, seed=1), MOMENTUM]
    m = market()
    active = sum(np.any(positions(Desk(m), r)) for r in found[:100])
    assert active > 60  # the others are always true or never true
    assert not leaks(found, m, (22 * SLOTS, 40 * SLOTS + 17, 59 * SLOTS + 43))


def test_the_future_test_catches_a_cheat(monkeypatch):
    monkeypatch.setattr(rules, "_shift", lambda x, k, out: np.roll(x, 1 - k, 1))
    assert leaks([("gt", CLOSE, ("ago", CLOSE, 3))], market(), (40 * SLOTS + 17,))


def test_every_piece_matches_a_slow_version():
    m = market()
    desk = Desk(m)
    base = ("sub", CLOSE, ("at", ("open", 0), 5))  # has missing values, as real rules do
    for x in (CLOSE, base):
        s = pd.Series(desk.value(x)[0].astype(np.float64))
        grid = pd.DataFrame(s.to_numpy().reshape(-1, SLOTS))
        for n in (1, 3, 44):
            r = s.rolling(n)
            want = [r.mean(), r.max(), r.min(), r.std(ddof=0), s - s.shift(n), s.shift(n)]
            for op, w in zip(RECENT, want):
                assert np.allclose(desk.value((op, x, n))[0], w, atol=2e-6, equal_nan=True), (op, n)
        for n in DAYS[:3]:
            r = grid.shift(1).rolling(n)
            want = [r.mean(), r.max(), r.min(), r.std(ddof=0), grid - grid.shift(n), grid.shift(n)]
            for op, w in zip(EARLIER, want):
                assert np.allclose(desk.value((op, x, n))[0], w.to_numpy().ravel(), atol=2e-6, equal_nan=True), (op, n)
        for start in (7, 43):
            part = grid.iloc[:, start:]
            first = part.apply(lambda row: pd.Series(row.iloc[0], row.index), axis=1)
            e = part.T.expanding()
            for op, w in zip(SINCE, [first, e.mean().T, e.max().T, e.min().T]):
                w = w.reindex(columns=range(SLOTS)).to_numpy().ravel()
                assert np.allclose(desk.value((op, x, start))[0], w, atol=2e-6, equal_nan=True), (op, start)


def test_an_upside_down_market_gives_the_opposite_trades():
    m = market()
    flipped = {**m, "open": -m["open"], "close": -m["close"], "high": -m["low"], "low": -m["high"]}
    a, b = Desk(m), Desk(flipped)
    for r in some_rules(200, seed=2):
        assert (a.trade(r)[0] == -b.trade(r)[0]).all()
        assert np.allclose(a.daily(r), b.daily(r))


def test_units_make_rules_blind_to_the_price_level_and_contract_size():
    m = market()
    moved = {**m, "volume": m["volume"] * np.array([1, 8, 64])}
    for k in ("open", "high", "low", "close"):
        moved[k] = m[k] + np.array([0.25, -0.5, 0.125])
    a, b = Desk(m), Desk(moved)
    same = [(a.trade(r)[0] == b.trade(r)[0]).mean() for r in some_rules(300, seed=3)]
    assert np.mean(same) > 0.999 and np.mean(np.array(same) > 0.99) > 0.98  # rounding decides a few ties


def test_profit_matches_a_slow_count():
    m = market()
    desk = Desk(m)
    for r in [MOMENTUM, *some_rules(15, seed=4)]:
        yes = np.broadcast_to(desk.value(r), desk.time.shape)
        gross, net = np.zeros((60, 3)), np.zeros((60, 3))
        for d in range(60):
            for a in range(3):
                cash, now, paid = 0.0, 0, 0.0
                for t in range(SLOTS):
                    i = d * SLOTS + t
                    want = int(yes[a, i - 1]) - int(yes[a + 3, i - 1]) if i else 0
                    if m["can"][d, t, a] and want != now:
                        cash -= (want - now) * m["open"][d, t, a]
                        paid += abs(want - now) * 0.5e-4
                        now = want
                gross[d, a] = cash + now * m["close"][d, -1, a]
                net[d, a] = gross[d, a] - paid - abs(now) * 0.5e-4
        assert np.allclose(desk.daily(r), gross.mean(1)) and np.allclose(desk.daily(r, costs=True), net.mean(1))


def test_reusing_memory_never_overwrites_a_result_in_use():
    desk = Desk(market())
    found = some_rules(60, seed=6)
    held = [desk.value(r) for r in found]
    copies = [x.copy() for x in held]
    for r in some_rules(200, seed=7):
        desk.daily(r)
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(held, copies))
    fresh = Desk(market())
    assert all(np.array_equal(fresh.value(r), y, equal_nan=True) for r, y in zip(found, copies))


def test_score_prefers_steady_and_short_rules():
    rng = np.random.default_rng(0)
    steady = rng.normal(0.1, 1, 1000)
    lucky = np.concatenate([steady[:750], steady[750:] - 0.3])
    assert score(steady, 5) > score(lucky, 5) and score(steady, 5) > score(steady, 15)
    assert score(np.r_[np.ones(10), np.zeros(990)], 3) == -np.inf


def test_text_is_readable():
    assert text(("gt", CLOSE, ("at", ("open", 0), 31))) == "(close > at(open, 09:30))"
    assert text(("gt", ("time",), ("clock", 31))) == "(time > 10:00)"


@pytest.fixture(scope="module")
def scrambled():
    if not FILE.exists():
        pytest.skip("run src/market.py first")
    return Desk(load(seed=1))


def test_random_rules_find_nothing_in_a_scrambled_market(scrambled):
    """On the full history with real sizes and volumes, luck alone gives Sharpe ratios around zero."""
    start = time.time()
    found = [scrambled.daily(r) for r in some_rules(400, seed=5)]
    print(f"{(time.time() - start) / 400 * 1000:.1f} ms per rule")
    z = np.array([d.mean() / d.std() * np.sqrt(len(d)) for d in found if (d != 0).mean() > 0.05])
    print(f"{len(z)} rules that trade, z mean {z.mean():.2f}, spread {z.std():.2f}, largest {abs(z).max():.2f}")
    assert len(z) > 150 and abs(z.mean()) < 0.5 and 0.6 < z.std() < 1.4
