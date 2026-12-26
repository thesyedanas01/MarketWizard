"""The exam: hidden patterns have the promised strength, nothing leaks, and luck rarely passes."""
import numpy as np
import pytest

import exam
from exam import (KINDS, PATTERNS, PRACTICE, SLOTS, cut, daily, edge_for, exam_jobs, follow, hide, level, passes, peeks,
                  practice_market, results, settings, splits, traded, walk_forward)
from market import FILE, load
from rules import Desk, random_rule, sharpe
from test_market import moves
from test_rules import MOMENTUM, market

no_data = pytest.mark.no_data


def dated(days=3400, seed=0, first="2010-06-08"):
    return {**market(days, seed), "days": np.datetime64(first) + np.arange(days) * 7 // 5}


@no_data
@pytest.mark.parametrize("pattern", KINDS)
def test_hiding_a_pattern_changes_only_directions(pattern):
    m = dated(200, first="2016-01-04")
    fake, side = hide(m, pattern, 0.5, 1)
    assert np.allclose(np.abs(moves(m)), np.abs(moves(fake)))
    assert np.allclose(m["high"] - m["low"], fake["high"] - fake["low"])
    assert (fake["volume"] == m["volume"]).all()
    assert 0.003 < (side != 0).mean() < 0.8 and (side[:, 0] == 0).all()
    assert sharpe(daily(follow(side), fake)) > 1.5


@no_data
@pytest.mark.parametrize("pattern", KINDS)
def test_a_pattern_depends_only_on_the_past(pattern):
    m = dated(200, first="2016-01-04")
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


@no_data
def test_two_patterns_change_over_the_years():
    days = dated()["days"]
    fades, starts = level("streak", days), level("long_wick", days)
    assert fades[0] == 1 and fades[-1] < 0.1 and (np.diff(fades) <= 0).all()
    assert (starts[days < np.datetime64("2015-01-01")] == 0).all() and starts[-1] == 1
    assert all((level(p, days) == 1).all() for p in KINDS if p not in ("streak", "long_wick"))


@no_data
def test_exam_and_practice_never_mix():
    jobs = exam_jobs()
    numbers = [j[0] for j in jobs]
    assert len(jobs) == len(set(numbers)) == 1200 and min(numbers) >= 10_000
    assert not set(PATTERNS) & set(PRACTICE) and {j[1] for j in jobs} == {"nothing", *PATTERNS}
    assert settings("average", 1) != settings("average", 2) and settings("volume", 1) == settings("volume", 2)
    for number in (0, 10_000):
        with pytest.raises(ValueError):
            practice_market(number, 2)


@no_data
def test_results_judge_every_market(tmp_path):
    rng = np.random.default_rng(0)
    for i in range(80):
        x = rng.normal(0, 1, 2800)
        if i >= 60:
            x += 2 / np.sqrt(252)
        np.savez(tmp_path / f"{10_000 + i}.npz", pattern="nothing" if i < 60 else "volume", strength=0 if i < 60 else 2,
                 profit=x, known=x)
    np.savez(tmp_path / "10099.part.npz", pattern="broken")  # a run that was stopped while saving
    r = results(tmp_path)
    assert len(r) == 80 and r[r.strength == 0].passed.mean() < 0.1 and r[r.strength == 2].passed.mean() > 0.9


@pytest.mark.parametrize("pattern", PATTERNS)
def test_hidden_patterns_have_the_promised_strength(pattern):
    if not FILE.exists():
        pytest.skip("run src/market.py first")
    m = load(seed=0)
    edge = edge_for(m, pattern, 2)
    assert edge_for(m, pattern, 3) < 1
    got, on = [], []
    for s in range(12):
        fake, side = hide(m, pattern, edge, 50 + s)
        got.append(sharpe(daily(follow(side), fake)[-len(traded(m)["open"]):]))
        on.append((side != 0).mean())
    print(f"{pattern}: on {np.mean(on):.1%} of the time, coin {50 + 50 * edge:.1f}%, "
          f"Sharpe {np.mean(got):.2f} +- {np.std(got) / 12 ** .5:.2f}")
    assert abs(np.mean(got) - 2) < 0.35


def test_practice_markets_have_the_promised_strength():
    if not FILE.exists():
        pytest.skip("run src/market.py first")
    got = []
    for number in range(1, 21):
        m, side = practice_market(number, 2)
        got.append(sharpe(daily(follow(side), m)[-len(traded(m)["open"]):]))
    print("practice", np.round(got, 1), round(np.mean(got), 2))
    assert abs(np.mean(got) - 2) < 0.35 and min(got) > 0.8
