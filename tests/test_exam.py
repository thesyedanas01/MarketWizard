"""The exam: hidden patterns have the promised strength, nothing leaks, and luck rarely passes."""
import numpy as np
import pytest

import exam
from exam import PATTERNS, SLOTS, cut, daily, edge_for, hide, passes, peeks, splits, walk_forward
from market import FILE, load
from rules import Desk, random_rule, sharpe
from test_market import moves
from test_rules import MOMENTUM, market

no_data = pytest.mark.no_data


def dated(days=3400, seed=0):
    return {**market(days, seed), "days": np.datetime64("2010-06-08") + np.arange(days) * 7 // 5}


def follow(side):
    return np.repeat(side[:, :, None], 3, 2)


@no_data
@pytest.mark.parametrize("pattern", PATTERNS)
def test_hiding_a_pattern_changes_only_directions(pattern):
    m = market(200)
    fake, side = hide(m, pattern, 0.5, 1)
    assert np.allclose(np.abs(moves(m)), np.abs(moves(fake)))
    assert np.allclose(m["high"] - m["low"], fake["high"] - fake["low"])
    assert (fake["volume"] == m["volume"]).all()
    assert 0.005 < (side != 0).mean() < 0.6 and (side[:, 0] == 0).all()
    assert sharpe(daily(follow(side), fake)) > 3


@no_data
@pytest.mark.parametrize("pattern", PATTERNS)
def test_a_pattern_depends_only_on_the_past(pattern):
    m = market(200)
    whole, side = hide(m, pattern, 0.5, 1)
    part, early = hide(cut(m, 120), pattern, 0.5, 1)
    assert (side[:120] == early).all() and np.allclose(whole["close"][:120], part["close"])


@no_data
def test_every_year_learns_only_from_the_days_before_it():
    m = dated()
    seen = []

    def learn(past, seed):
        def decide(now):
            seen.append((past["days"][-1], now["days"][-1]))
            return np.zeros(now["open"].shape)
        return decide

    want = walk_forward(learn, m)
    assert len(want) == sum(e - s for s, e in splits(m["days"])) == len(exam.traded(m)["open"])
    for year, (learned, last) in zip(exam.YEARS, seen):
        assert learned < np.datetime64(f"{year}-01-01") <= last < np.datetime64(f"{year + 1}-01-01")


@no_data
def test_a_method_that_peeks_is_caught():
    m = market(60)

    def honest(x):
        c = x["close"].reshape(-1, 3)
        return np.vstack([np.zeros((2, 3)), np.sign(c[1:-1] - c[:-2])]).reshape(x["close"].shape)

    assert not any(peeks(honest, m, d, t) for d, t in ((20, 0), (40, 17), (59, 43)))
    assert peeks(lambda x: np.sign(x["close"] - x["open"]), m, 40, 17)  # uses the candle it trades


@no_data
def test_profit_agrees_with_the_rule_desk():
    m = market()
    desk = Desk(m)
    rng = np.random.default_rng(0)
    for r in [MOMENTUM, *(random_rule(rng) for _ in range(20))]:
        yes = np.broadcast_to(desk.value(r), desk.time.shape).astype(float)
        want = np.zeros((60 * SLOTS, 3))
        want[1:] = (yes[:3] - yes[3:]).T[:-1]
        for costs in (False, True):
            assert np.allclose(daily(want.reshape(60, SLOTS, 3), m, costs), desk.daily(r, costs))


@no_data
def test_luck_rarely_passes_and_a_real_edge_does():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, (4000, 2800))
    luck = [sharpe(x) for x in noise[:400]]
    assert np.mean([passes(x) for x in noise[400:]]) < 0.02
    good = noise[400:600] + 1.5 / np.sqrt(252)
    assert np.mean([passes(x, luck) for x in good]) > 0.95
    assert not passes(good[0], luck=[0.0] * 10)  # ten runs cannot show a 1 in 40 chance


@pytest.mark.parametrize("pattern", PATTERNS)
def test_hidden_patterns_have_the_promised_strength(pattern):
    if not FILE.exists():
        pytest.skip("run src/market.py first")
    m = load(seed=0)
    edge = edge_for(m, pattern, 2)
    got = [sharpe(daily(follow(side), fake)) for fake, side in (hide(m, pattern, edge, 50 + s) for s in range(12))]
    print(f"{pattern}: coin {50 + 50 * edge:.1f}%, Sharpe {np.mean(got):.2f} +- {np.std(got) / 12 ** .5:.2f}")
    assert abs(np.mean(got) - 2) < 0.35
