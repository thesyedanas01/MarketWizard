"""No-lookahead and fill tests. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import concepts  # noqa: E402
from labels import TARGETS, outcomes  # noqa: E402
from state import FIELDS, M, load_grid  # noqa: E402

DAYS = slice(700, 730)


@pytest.fixture(scope="module")
def part():
    g = load_grid()
    rows = slice(DAYS.start * M, DAYS.stop * M)
    out = {f: np.array(g[f][rows]) for f in (*FIELDS, "volume", "traded")}
    out["sessions"] = g["sessions"][DAYS]
    return out


def scramble(g, cut):
    """Replace everything from bar `cut` on with nonsense."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in g.items()}
    noise = np.random.default_rng(0).normal(0, 300, (len(g["close"]) - cut, 3))
    base = out["close"][cut - 1] + noise.cumsum(axis=0) / 20
    out["open"][cut:], out["close"][cut:] = base, base + noise / 50
    out["high"][cut:] = np.maximum(out["open"][cut:], out["close"][cut:]) + 5
    out["low"][cut:] = np.minimum(out["open"][cut:], out["close"][cut:]) - 5
    out["volume"][cut:] = 9999
    return out


@pytest.mark.parametrize("cut", [25 * M + 923, 26 * M + 361, 27 * M + 1200, 28 * M])
def test_features_and_setups_ignore_the_future(part, cut):
    q = concepts.quarter_ids(part["sessions"])
    other = scramble(part, cut)
    t = np.r_[np.arange(cut - 400, cut + 1), np.arange(20 * M, cut, 37)]
    for side in (1, -1):
        for index in range(3):
            args = (t, np.full(len(t), index), np.full(len(t), side))
            a, names, _ = concepts.features(part, q, *args)
            b, _, _ = concepts.features(other, q, *args)
            bad = [n for n, x, y in zip(names, a.T, b.T) if not np.array_equal(x, y, equal_nan=True)]
            assert not bad
    a, b = concepts.find_setups(part, q), concepts.find_setups(other, q)
    assert len(a[a["t"] <= cut]) > 0
    assert a[a["t"] <= cut].reset_index(drop=True).equals(b[b["t"] <= cut].reset_index(drop=True))


@pytest.mark.no_data
def test_htf_direction_by_hand():
    """Quarters of three bars. Index 0 sweeps the first quarter's low, the others hold."""
    low = np.full((12, 3), 100.0, np.float32)
    low[4, 0] = 98  # bullish SSMT forms
    low[8, 0] = 99  # next quarter: above the SSMT low, so it still stands
    low[10, 0] = 97  # takes the SSMT low
    q = {"x": np.repeat(np.arange(4), 3)}
    g = {"low": low, "high": np.full((12, 3), 200.0, np.float32)}
    got = concepts.direction(g, q, "x")
    assert got[:4].tolist() == [0] * 4 and got[4:10].tolist() == [1] * 6
    assert got[10] == 1  # index 0 swept again while the others held: a fresh bullish SSMT
    low[10] = 97  # all three take it: failed
    assert concepts.direction(g, q, "x")[10:].tolist() == [0, 0]
    low[10], g["high"][7, 1] = 100, 205  # a newer bearish SSMT takes over
    assert concepts.direction(g, q, "x")[7:].tolist() == [-1] * 5


@pytest.mark.no_data
def test_tcisd_looks_left_when_the_sweep_closed_the_wrong_way():
    o, h, l, c = (np.full((9, 3), x, float) for x in (100, 101, 99, 100))
    q = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1])
    o[2, 0], c[2, 0], l[2, 0] = 100.5, 99.5, 99  # latest bearish candle: the mark, open 100.5
    o[3, 0], l[3, 0], h[3, 0], c[3, 0] = 99.5, 98, 102, 101  # sweeps, closes up and above the mark: valid
    o[4, 0], l[4, 0], h[4, 0], c[4, 0] = 101, 100.2, 103, 102  # retest and rejection: entry
    o[5:, 0], c[5:, 0], l[5:, 0], h[5:, 0] = 101, 101, 100.8, 102
    events = np.empty((20, 10))
    assert concepts._tcisd(o, h, l, c, q, 1, events, np.empty((20, 2), np.int64)) == (1, 1)
    assert events[0, :4].tolist() == [1, 0, 4, 98]
    assert events[0, 5] == 1 and events[0, 8:].tolist() == [100.5, 2]  # valid on candle 3, mark is candle 2


def run(bars, side=1, stop=90.0, limit=100):
    x = np.array(bars, np.float32)
    o, h, l, c = (np.repeat(x[:, [i]], 3, axis=1) for i in range(4))
    code, result = outcomes(o, h, l, c, np.array([0]), np.array([0]), np.array([side]),
                            np.array([stop]), np.array([min(limit, len(x))]), TARGETS)
    return code[0].tolist(), [round(float(r), 3) for r in result[0]]


@pytest.mark.no_data
def test_fills():
    # entry 100, stop 90, so 1R = 10
    assert run([[100, 111, 95, 110], [110, 121, 105, 120], [120, 120, 89, 90]]) == ([1, 1, 2], [1, 2, -1])
    assert run([[100, 125, 89, 100]]) == ([2, 2, 2], [-1, -1, -1])  # same bar: stop
    assert run([[100, 105, 95, 104], [80, 85, 75, 80]])[1] == [-2, -2, -2]  # gap through the stop
    assert run([[100, 105, 95, 104]]) == ([0, 0, 0], [0.4, 0.4, 0.4])  # time limit
    assert run([[100, 105, 79, 80], [80, 81, 70, 75]], side=-1, stop=110.0) == ([1, 1, 1], [1, 2, 3])


@pytest.mark.no_data
def test_tcisd_by_hand():
    """One bullish case: index 0 sweeps, index 1 and 2 hold, validate, then retest."""
    n = 9
    o, h, l, c = (np.zeros((n, 3)) for _ in range(4))
    for a in range(3):
        o[:, a], h[:, a], l[:, a], c[:, a] = 100, 101, 99, 100
    q = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1])
    o[3, 0], h[3, 0], l[3, 0], c[3, 0] = 100, 100, 97, 98  # sweeps 99, closes down: mark open 100
    o[4, 0], h[4, 0], l[4, 0], c[4, 0] = 98, 103, 98, 102  # closes above 100: valid
    o[5, 0], h[5, 0], l[5, 0], c[5, 0] = 102, 103, 99.5, 101  # dips to 99.5, closes above: entry
    o[6:, 0], h[6:, 0], l[6:, 0], c[6:, 0] = 101, 102, 100.5, 101
    events = np.empty((20, 10))
    count = concepts._tcisd(o, h, l, c, q, 1, events, np.empty((20, 2), np.int64))
    assert count == (1, 1)
    side, index, candle, stop = events[0, :4]
    assert (side, index, candle, stop) == (1, 0, 5, 97)
    c[5, 0], l[5, 0] = 97.8, 97.5  # closes beyond the mark's close: failed, and no reverse trade
    assert concepts._tcisd(o, h, l, c, q, 1, events, np.empty((20, 2), np.int64)) == (0, 1)


def test_each_cycle_uses_its_own_timeframe(part):
    """Daily on 15m, 90-minute on 5m, micro on 1m, with candles counted from 18:00."""
    want = {"daily": 15, "90m": 5, "micro": 1}
    assert {name: c[1] for name, c in concepts.CYCLES.items()} == want
    assert {name: concepts.CONTEXT_TF[name] for name in want} == want
    q = concepts.quarter_ids(part["sessions"])
    found = concepts.find_setups(part, q)
    for name, (code, tf, _) in concepts.CYCLES.items():
        quarter = q[name].reshape(-1, tf)
        assert (quarter == quarter[:, :1]).all()  # no candle straddles two quarters
        t = found.loc[found["cycle"] == code, "t"]
        assert len(t) and (t % M % tf == 0).all()  # signals come only on that candle's close
    names = {x[0] for x in concepts.context(part, q)}
    for tf in want.values():
        assert {f"psp_{tf}m_age", f"gap_{tf}m_distance", f"smt_fill_{tf}m"} <= names


def test_quarters_start_on_the_right_clock_time(part):
    q = concepts.quarter_ids(part["sessions"])

    def starts(name):
        ids = q[name][:M]
        minutes = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        return [f"{(18 + m // 60) % 24:02d}:{m % 60:02d}" for m in minutes]

    assert starts("daily") == ["18:00", "00:00", "06:00", "12:00"]
    assert starts("90m")[8:12] == ["06:00", "07:30", "09:00", "10:30"]
    assert starts("micro")[40:44] == ["09:00", "09:23", "09:45", "10:08"]


@pytest.mark.no_data
def test_candles_restart_every_session():
    minute = np.tile(np.arange(M), 3)
    for tf in (1, 5, 15, 60, 240):
        closes = np.flatnonzero(concepts.candle_closes(minute, tf)).reshape(3, -1) % M
        assert (closes == closes[0]).all() and closes[0, 0] == tf - 1 and closes[0, -1] == M - 1
