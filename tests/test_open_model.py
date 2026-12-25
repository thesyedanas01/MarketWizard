"""The 9:30 model: exact prices on a small made-up chart, and no use of the future."""
import numpy as np
import pytest

from open_model import OPEN, WINDOW, confirmation, find_trades, untouched_highs
from state import FIELDS, M, load_grid


@pytest.mark.no_data
def test_confirmation_is_the_open_of_the_falling_run():
    o = np.full(60, 100.0)
    c = o.copy()
    o[40:43], c[40:43] = [100, 99, 98], [99, 98, 97]
    assert confirmation(o, np.maximum(o, c) + 2, np.minimum(o, c) - 2, c, 42) == 100


@pytest.mark.no_data
def test_a_high_that_was_traded_through_is_not_a_target():
    h = np.full(M, 10.0)
    h[400], h[850], h[931] = 20, 30, 25
    assert untouched_highs(h, 940).max() == 30 and 20 not in untouched_highs(h, 940)


def test_trades_do_not_use_the_future():
    g = load_grid()
    days = 60
    g = {k: np.array(v[:days * M]) if k in (*FIELDS, "volume", "traded") else v[:days] for k, v in g.items()}
    before = find_trades(g)
    assert len(before) > 10
    r = before.iloc[len(before) // 2]
    rng, cut = np.random.default_rng(0), int(r["t"])
    for f in FIELDS:
        g[f][cut:] += rng.normal(0, 50, g[f][cut:].shape)
    after = find_trades(g)
    known = before[before["t"] <= cut]
    assert after.iloc[:len(known)].equals(known)
    assert (before["t"] % M).between(OPEN + 1, OPEN + WINDOW).all()
