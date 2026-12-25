"""The discovery engine's data: candles, rolls, and a scrambler that leaves no direction to find."""
import numpy as np
import pytest

import market
from market import FILE, PRICES, SLOTS, load, scramble
from state import M, load_grid


def fake(days=300, seed=0):
    """A made-up market that trends strongly, so direction is easy to find."""
    rng = np.random.default_rng(seed)
    move = np.zeros((days * SLOTS, 3))
    shared = rng.normal(0, 1, len(move))
    for t in range(1, len(move)):
        move[t] = 0.8 * move[t - 1] + shared[t] + rng.normal(0, 0.3, 3)
    close = np.cumsum(move, 0) * 1e-3
    open_ = np.vstack([close[:1], close[:-1]]) + rng.normal(0, 1e-4, close.shape)
    wick = rng.exponential(5e-4, (2, *close.shape))
    x = {"open": open_, "close": close, "high": np.maximum(open_, close) + wick[0],
         "low": np.minimum(open_, close) - wick[1]}
    x = {k: v.reshape(days, SLOTS, 3) for k, v in x.items()}
    return {**x, "volume": np.ones((days, SLOTS, 3))}


def moves(m):
    c = m["close"].reshape(-1, 3)
    return np.diff(c, axis=0)


@pytest.mark.no_data
def test_scrambling_keeps_sizes_and_destroys_direction():
    m = fake()
    s = scramble(m, 1)
    a, b = moves(m), moves(s)
    assert np.allclose(np.abs(a), np.abs(b))  # every move keeps its size
    assert np.allclose(np.sign(a[:, 0] * a[:, 1]), np.sign(b[:, 0] * b[:, 1]))  # the indices still agree
    assert np.allclose(m["high"] - m["low"], s["high"] - s["low"])
    assert (s["high"] >= np.maximum(s["open"], s["close"]) - 1e-12).all()
    assert (s["low"] <= np.minimum(s["open"], s["close"]) + 1e-12).all()
    assert np.corrcoef(a[:-1, 0], a[1:, 0])[0, 1] > 0.6
    assert abs(np.corrcoef(b[:-1, 0], b[1:, 0])[0, 1]) < 0.04


@pytest.mark.no_data
def test_the_real_market_must_be_asked_for():
    for args in ({}, {"seed": 1, "real": True}):
        with pytest.raises(ValueError):
            load(**args)


@pytest.fixture(scope="module")
def m():
    if not FILE.exists():
        pytest.skip("run src/market.py first")
    return load(real=True)


def test_candles_match_the_minute_data(m):
    """2017 on was built by separate code in state.py. Moves inside a day must agree."""
    g = load_grid()
    here = {d: i for i, d in enumerate(m["days"])}
    checked = 0
    for k in range(20, len(g["sessions"]), 97):
        i = here.get(np.datetime64(g["sessions"][k].date()))
        if i is None:
            continue
        part = {f: g[f][k * M:k * M + SLOTS * 30].reshape(SLOTS, 30, 3) - g["offsets"][k] for f in PRICES}
        want = {"high": part["high"].max(1), "low": part["low"].min(1), "close": part["close"][:, -1]}
        base = np.log(want["close"][31])
        for f, v in want.items():
            assert np.allclose(np.log(v[31:38]) - base, m[f][i, 31:38] - m["close"][i, 31], atol=2e-6)
        checked += 1
    assert checked > 10


def test_the_whole_history_is_sound(m):
    assert str(m["days"][0]).startswith("2010-06") and m["days"][-1] < np.datetime64("2024-01-01")
    assert (np.diff(m["days"]).astype(int) > 0).all()
    assert (m["high"] >= np.maximum(m["open"], m["close"])).all()
    assert (m["low"] <= np.minimum(m["open"], m["close"])).all()
    assert m["can"][:, market.MORNING].mean() > 0.99
    assert np.isfinite(m["close"]).all() and (m["cost"] > 0).all()
