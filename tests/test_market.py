"""The discovery engine's data: candles, rolls, and a scrambler that leaves no direction to find."""
import numpy as np
import pandas as pd
import pytest

import market
from build_dataset import PROCESSED, REPORTS
from market import FILE, INDICES, PRICES, SLOTS, load, scramble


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


def minutes(name, kind, day):
    """One session straight from the minute files, by New York wall clock."""
    day = pd.Timestamp(day)
    folder = PROCESSED / "2010" if day.year < 2017 else PROCESSED
    df = pd.read_parquet(folder / f"{name.lower()}_{kind}.parquet", filters=[("session_date", "==", day)])
    clock = (df["ts_ny"].dt.tz_localize(None) - (day - pd.Timedelta(hours=6))) // pd.Timedelta(minutes=30)
    return df.assign(slot=clock)


def test_candles_match_the_minute_data(m):
    for i in range(5, len(m["days"]), 173):
        for a, name in enumerate(INDICES):
            df = minutes(name, "1m", m["days"][i])
            for slot in (0, 20, 31, 37, 41):
                part = df[df["slot"] == slot]
                if part.empty:
                    continue
                want = [part["open"].iloc[0], part["high"].max(), part["low"].min(), part["close"].iloc[-1]]
                got = np.array([m[p][i, slot, a] for p in PRICES])
                assert np.allclose(got - got[0], np.log(want) - np.log(want[0]), atol=1e-9)
                assert m["volume"][i, slot, a] == part["volume"].sum()


def test_a_roll_leaves_no_jump(m):
    """The gap into a new contract must be the new contract's own gap, not the difference between two contracts."""
    rolls = pd.concat(pd.read_csv(REPORTS / f) for f in ("roll_dates_2010.csv", "roll_dates.csv"))
    days, checked = pd.DatetimeIndex(m["days"]), 0
    for day, previous in list(zip(rolls["session_date"], rolls["prev_session"]))[::6]:
        i = days.get_indexer([pd.Timestamp(day)])[0]
        if i < 1 or days[i - 1] != pd.Timestamp(previous):
            continue
        for a, name in enumerate(INDICES):
            before = minutes(name, "roll_context", previous).query("slot < @SLOTS")["close"].iloc[-1]
            after = minutes(name, "1m", day)["open"].iloc[0]
            gap = m["open"][i, 0, a] - m["close"][i - 1, -1, a]
            assert abs(gap - np.log(after / before)) < 5e-4  # the last trades are not always in the same minute
        checked += 1
    assert checked >= 5


def test_the_whole_history_is_sound(m):
    assert str(m["days"][0]).startswith("2010-06") and m["days"][-1] < np.datetime64("2024-01-01")
    assert (np.diff(m["days"]).astype(int) > 0).all()
    assert (m["high"] >= np.maximum(m["open"], m["close"])).all()
    assert (m["low"] <= np.minimum(m["open"], m["close"])).all()
    assert m["can"][:, market.MORNING].mean() > 0.99
    assert np.isfinite(m["close"]).all() and (m["cost"] > 0).all()
