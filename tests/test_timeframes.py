"""Eight candle sizes at once: right values, unfinished candles, and nothing from the future."""
import numpy as np
import pytest

import market
import timeframes as tf
from market import PRICES


def fake(days=60, seed=0):
    """A made-up minute market in which a move tends to go on."""
    rng = np.random.default_rng(seed)
    move = np.repeat(rng.normal(0, 1e-4, (days * tf.MINUTES // 40, 3)), 40, 0) + rng.normal(0, 1e-4, (days * tf.MINUTES, 3))
    close = np.cumsum(move, 0)
    open_ = np.vstack([close[:1], close[:-1]]) + rng.normal(0, 2e-5, close.shape)
    wick = rng.exponential(5e-5, (2, *close.shape))
    x = {"open": open_, "high": np.maximum(open_, close) + wick[0], "low": np.minimum(open_, close) - wick[1],
         "close": close, "volume": rng.integers(1, 100, close.shape)}
    every = np.arange("2020-01-06", "2021-01-01", dtype="datetime64[D]")
    return {**{k: v.astype(np.float32).reshape(days, tf.MINUTES, 3) for k, v in x.items()},
            "days": every[np.is_busday(every)][:days]}


def by_hand(m, name, end):
    """The candles of one size in the minutes before `end`, made the slow way from nothing else."""
    flat = {k: m[k].reshape(-1, 3)[:end] for k in (*PRICES, "volume")}
    first = [s for s in tf.starts(m["days"], name) if s < end][-tf.LAST[name]:]
    rows = [[flat["open"][a], flat["high"][a:b].max(0), flat["low"][a:b].min(0), flat["close"][b - 1]]
            for a, b in zip(first, [*first[1:], end])]
    return np.array(rows).transpose(0, 2, 1)


@pytest.mark.no_data
def test_every_size_matches_candles_made_by_hand():
    m = fake()
    x = tf.Timeframes(m)
    for k in (0, 5, 2650, 4003, x.count - 1):
        for name, (seen, passed) in x.at([k]).items():
            want = by_hand(m, name, (k + 1) * tf.STEP)
            size = x.usual[name][x.which[name][k]]
            want = np.clip((want - want[-1:, :, 3:]) / size[:, None], -20, 20)
            assert np.allclose(seen[0, -len(want):, :, :4], want, atol=2e-2), name
            assert (seen[0, :-len(want)] == 0).all() and 0 < passed[0] <= 1


def changed_after(m, end):
    """The same market, with everything after `end` minutes replaced."""
    other = {k: v.copy() for k, v in m.items()}
    for name in PRICES:
        other[name].reshape(-1, 3)[end:] += 0.5
    other["volume"].reshape(-1, 3)[end:] *= 7
    return other


@pytest.mark.no_data
def test_nothing_from_the_future_is_seen():
    m = fake()
    x, checked = tf.Timeframes(m), 0
    for k in (131, 2700, 3333, 5001, 6500):  # inside hours, days and weeks
        y = tf.Timeframes(changed_after(m, (k + 1) * tf.STEP))
        for part in (np.arange(max(0, k - 300), k + 1),):
            for (a, p), (b, q) in zip(x.at(part).values(), y.at(part).values()):
                assert np.array_equal(a, b) and np.array_equal(p, q)
                checked += 1
    assert checked == 5 * len(tf.LAST)


@pytest.mark.no_data
def test_the_check_above_catches_a_finished_candle_shown_too_early():
    m, k = fake(), 3333
    x, y = tf.Timeframes(m), tf.Timeframes(changed_after(m, (k + 1) * tf.STEP))
    for name in ("4h", "6h", "1d", "1w"):
        for one in (x, y):
            one.now[name] = one.whole[name][one.which[name]]  # the mistake: how the open candle will end
        assert not np.array_equal(x.at([k])[name][0], y.at([k])[name][0])


@pytest.mark.no_data
def test_a_candle_opens_at_its_first_trade():
    m = fake()
    at = 20 * tf.MINUTES  # the first minutes of a day and of every other size
    flat = {k: v.reshape(-1, 3) for k, v in m.items() if k != "days"}
    for p in PRICES:
        flat[p][at:at + 3] = flat["close"][at - 1]
        flat[p][at + 3:] += 0.01
    flat["volume"][at:at + 3] = 0
    x = tf.Timeframes(m)
    for name in ("5m", "4h", "6h", "1d", "1w"):
        open_one = x.whole[name][x.which[name][at // tf.STEP]] if x.now[name] is None else x.now[name][at // tf.STEP]
        assert np.array_equal(open_one[:, 0], flat["open"][at + 3]), name


@pytest.mark.no_data
def test_a_week_starts_with_its_first_day_even_after_a_holiday():
    days = np.array(["2020-01-06", "2020-01-10", "2020-01-14", "2020-01-17", "2020-01-20"], "datetime64[D]")
    assert (tf.starts(days, "1w") // tf.MINUTES).tolist() == [0, 2, 4]


@pytest.mark.no_data
def test_scrambling_keeps_sizes_and_destroys_direction_between_blocks():
    m = fake()
    s = tf.scramble(m, 1)
    a, b = (np.diff(x["close"].reshape(-1, 3), axis=0) for x in (m, s))
    assert np.allclose(np.abs(a), np.abs(b), atol=1e-6)
    assert np.allclose(m["high"] - m["low"], s["high"] - s["low"], atol=1e-6)
    assert (s["high"] >= np.maximum(s["open"], s["close"]) - 1e-6).all()
    blocks = [np.diff(x["close"].reshape(-1, 3)[tf.STEP - 1::tf.STEP, 0]) for x in (m, s)]
    follow = [np.corrcoef(b[:-1], b[1:])[0, 1] for b in blocks]
    assert follow[0] > 0.4 and abs(follow[1]) < 0.05


@pytest.mark.no_data
def test_an_upside_down_market_gives_upside_down_candles():
    m = fake()
    other = {k: v.copy() for k, v in m.items()}
    tf._turn(*(other[p].reshape(-1, 3) for p in PRICES), -np.ones(m["close"][..., 0].size), 1)
    some = np.arange(3000, 3050)
    for (a, _), (b, _) in zip(tf.Timeframes(m).at(some).values(), tf.Timeframes(other).at(some).values()):
        assert np.allclose(a[..., :4], -b[..., [0, 2, 1, 3]], atol=3e-2) and np.array_equal(a[..., 4], b[..., 4])


@pytest.mark.no_data
def test_the_real_market_must_be_asked_for():
    for args in ({}, {"seed": 1, "real": True}):
        with pytest.raises(ValueError):
            tf.load(**args)


@pytest.mark.skipif(not tf.FILE.exists(), reason="run src/timeframes.py first")
def test_minutes_agree_with_the_half_hours():
    m, half = tf.load(real=True), market.load(real=True)
    assert np.array_equal(m["days"], half["days"])
    n = len(m["days"])
    parts = {p: m[p].reshape(n, market.SLOTS, market.LENGTH, 3) for p in (*PRICES, "volume")}
    base = half["close"][:, :, :] - parts["close"][:, :, -1]
    assert np.ptp(base.reshape(-1, 3), axis=0).max() < 1e-5  # the same apart from the starting point
    base = base[0, 0]
    flat = [m[p].reshape(-1, 3) for p in (*PRICES, "volume")]
    made = tf._collect(*flat, flat[-1], np.arange(0, len(flat[0]), market.LENGTH), tf.STEP)[0].reshape(n, market.SLOTS, 3, 6)
    for i, p in enumerate(PRICES):
        assert np.allclose(made[..., i] + base, half[p], atol=1e-5), p
    assert np.allclose(made[..., 4], half["volume"])
