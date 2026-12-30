"""Patterns drawn by the computer: only the past, the promised strength, and the mirror rule."""
import numpy as np
import pytest

import drawn
import exam
from market import SLOTS, flip
from rules import sharpe
from test_exam import dated
from test_market import moves

no_data = pytest.mark.no_data


def patterns(n, seed=0):
    rng = np.random.default_rng(seed)
    return [drawn.draw(rng) for _ in range(n)]


@no_data
def test_sides_use_only_the_past():
    m, some = dated(60, first="2016-01-04"), patterns(80)
    whole, part = drawn.held(some, m), drawn.held(some, exam.cut(m, 40))
    assert (whole[:40 * SLOTS] == part).all() and (whole != 0).any(0).mean() > 0.7
    k = 45 * SLOTS + 20
    other = {**m, "close": m["close"].copy()}
    other["close"].reshape(-1, 3)[k:] += 0.01  # the candle itself must not matter for its own position
    assert (drawn.held(some, other)[:k + 1] == whole[:k + 1]).all()


@no_data
def test_the_fast_way_gives_the_same_sides():
    m, some = dated(60, first="2016-01-04"), patterns(120, seed=4)
    x, rows = drawn._views(m), np.arange(0, 60 * SLOTS, 3)
    fast = np.stack([drawn._follow(rows, *x, *p.values(), SLOTS) for p in some], 1)
    assert (fast == drawn.held(some, m)[rows]).mean() > 0.9999


@no_data
def test_an_upside_down_market_turns_the_sides():
    m, some = dated(60, first="2016-01-04"), patterns(80)
    a, b = drawn.held(some, m), drawn.held(some, flip(m, -np.ones(m["close"].size // 3)))
    assert (a == -b).mean() > 0.9999


@no_data
def test_hiding_changes_only_directions_and_the_answer_is_right():
    m = dated(60, first="2016-01-04")
    for i, p in enumerate(patterns(20)):
        fake, side = drawn.hide(m, p, 0.5, i)
        assert np.allclose(np.abs(moves(m)), np.abs(moves(fake)))
        assert (drawn.held([p], fake)[:, 0] == side.ravel()).mean() > 0.999


@no_data
def test_lively_markets_change_only_directions():
    m = dated(200, first="2016-01-04")
    fake = drawn.lively(m, 1)
    assert np.allclose(np.abs(moves(m)), np.abs(moves(fake)))


def test_drawn_markets_have_the_promised_strength():
    found = []
    for number in range(1, 7):
        m, side = drawn.drawn_market(number, 2)
        years = exam.splits(m["days"])
        found.append(sharpe(exam.daily(exam.follow(side), m)[years[0][0]:years[-1][1]]))
    assert 1.6 < np.mean(found) < 2.4
