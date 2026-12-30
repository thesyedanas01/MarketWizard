"""Large candles deciding small ones: only the past, the right candles, the mirror rule and the promised strength."""
import numpy as np
import pytest

import crossed
import exam
import timeframes as tf
from market import PRICES
from rules import sharpe
from test_timeframes import changed_after, fake

no_data = pytest.mark.no_data


def patterns(n, seed=0):
    rng = np.random.default_rng(seed)
    return [crossed.draw(rng) for _ in range(n)]


@no_data
def test_sides_use_only_the_past():
    m, some = fake(), patterns(80)
    whole = crossed.held(some, m)
    assert (whole != 0).any(0).mean() > 0.7
    for k in (8000, 11111, 13333):  # the block itself must not matter for its own position either
        other = crossed.held(some, changed_after(m, k * tf.STEP))
        assert np.array_equal(other[:k + 1], whole[:k + 1]) and not np.array_equal(other, whole)


@no_data
def test_a_simple_pattern_matches_one_made_by_hand():
    """The last finished 4h candle's colour, for its successor's first hour, from the candles the network sees."""
    m = fake()
    p = dict(large=2, small=0, now=False, large_sign=0, small_sign=0, large_limit=0.0, small_limit=0.0, logic=0, gate=0,
             who=1, a=1, b=0, begin=0, end=12, first=1, last=crossed.BLOCKS, hold=1, direction=-1.0)
    x = tf.Timeframes(m)
    k = np.arange(crossed.WARM, x.count)
    k = k[(k % crossed.BLOCKS > 0)]
    seen = x.whole["4h"][x.which["4h"][k] - 1, 1]  # the candle before the one that holds block k
    since = k - x.first["4h"][x.which["4h"][k]] // tf.STEP
    want = np.where(since < 12, -np.sign(seen[:, 3] - seen[:, 0]), 0)
    assert (crossed.held([p], m)[k, 0] == want).mean() > 0.999 and (want != 0).any()


@no_data
def test_the_fast_way_gives_the_same_sides():
    m, some = fake(), patterns(300, seed=3)
    rng = np.random.default_rng(1)
    m["volume"] = (m["volume"] * np.repeat(rng.choice([0, 0.5, 1, 3], (60 * tf.MINUTES // 60, 3)), 60, 0).reshape(m["volume"].shape)).astype(np.float32)
    slow, follower = crossed.held(some, m), crossed.Follower(tf.Timeframes(m))
    fast = np.stack([follower.side(p) for p in some], 1)
    same = (slow == fast).mean(0)
    assert same.min() > 0.99 and same.mean() > 0.9995 and (slow != 0).any(0).mean() > 0.85


@no_data
def test_an_upside_down_market_turns_the_sides():
    m, some = fake(), patterns(80)
    other = {k: v.copy() for k, v in m.items()}
    tf._turn(*(other[p].reshape(-1, 3) for p in PRICES), -np.ones(m["close"][..., 0].size // tf.STEP), tf.STEP)
    assert (crossed.held(some, m) == -crossed.held(some, other)).mean() > 0.999


@no_data
def test_hiding_changes_only_directions_and_the_answer_is_right():
    m = fake()
    base = crossed.Base(m)
    for i, p in enumerate(patterns(30)):
        other, side = crossed.hide(base, p, 0.3, i)
        a, b = (np.diff(x["close"].reshape(-1, 3), axis=0) for x in (m, other))
        assert np.allclose(np.abs(a), np.abs(b), atol=1e-6)
        assert (crossed.held([p], other)[:, 0] == side).mean() > 0.998, crossed.describe(p)


@no_data
def test_orders_are_filled_after_one_full_minute():
    m = fake()
    m["volume"][30, 5 * 7 + 1] = 0  # no trade in the second minute: the third one counts
    m["volume"][30, 5 * 8 + 1:5 * 9] = 0  # none at all
    x = crossed.trading(m)
    assert np.allclose(x["open"][30, 6], m["open"][30, 31]) and np.allclose(x["open"][30, 7], m["open"][30, 37])
    assert x["can"][30, 7].all() and not x["can"][30, 8].any()
    want = np.zeros(x["open"].shape)
    want[30, 6:8] = 1  # bought in block 6, sold in block 8, which has no trades, so in block 9
    assert np.isclose(exam.daily(want, x)[30], (x["open"][30, 9] - x["open"][30, 6]).mean())


@pytest.mark.skipif(not tf.FILE.exists(), reason="run src/timeframes.py first")
@pytest.mark.parametrize("numbers", [(1, 2), (3, 4), (5, 6)])
def test_hidden_patterns_have_the_promised_strength(numbers):
    found = []
    for number in numbers:
        m, side, p, _ = crossed.crossed_market(number, 2)
        years = exam.splits(m["days"])
        found.append(sharpe(exam.daily(crossed.positions(side, p), crossed.trading(m))[years[0][0]:years[-1][1]]))
    assert 1.3 < np.mean(found) < 2.7  # two markets, each uncertain by 0.3
