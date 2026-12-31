"""The rules for firing and closing, and that knowing nothing cannot look like knowing something."""
import numpy as np
import pytest

import signals

pytestmark = pytest.mark.no_data
LEVELS = dict(x1=80, x2=40, y1=50, y2=70, a1=90, a2=30, b1=60, b2=75)


def one_day(long, short, price=None):
    price = np.arange(len(long) + 1.0) if price is None else np.array(price, float)
    return signals.play(np.array([long], float), np.array([short], float), price[None], LEVELS)[:, 1:].tolist()


def test_a_long_needs_both_conditions_to_fire_and_either_one_to_close():
    assert one_day([85, 85, 60, 49, 85], [45, 39, 39, 39, 45]) == [[1, 3, 2, 1]]  # short was too high, fires, fades below y1
    assert one_day([85, 85, 85, 85], [10, 60, 71, 71]) == [[0, 2, 2, 1]]  # closed by the short side rising above y2
    assert one_day([80, 80], [10, 10]) == []  # above, not at


def test_a_short_has_levels_of_its_own():
    assert one_day([10, 10, 10, 10], [85, 91, 61, 59]) == [[1, 3, -2, -1]]
    assert one_day([10, 74, 76, 76], [95, 95, 95, 95]) == [[0, 2, -2, -1]]
    assert one_day([35, 35], [95, 95]) == []


def test_an_open_signal_closes_with_the_day():
    assert one_day([85, 85, 85], [0, 0, 0], [5, 6, 7, 4]) == [[0, 3, -1, 1]]


def random_walk(days=750, blocks=100, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(size=(days, blocks + 1)), 1)


def ranks(x):
    return 100 * x.argsort(axis=None).argsort().reshape(x.shape) / x.size


def test_never_long_and_short_at_once_with_chosen_levels():
    rng = np.random.default_rng(3)
    long, short = (ranks(np.cumsum(rng.normal(size=(750, 100)), 1)) for _ in range(2))
    price = np.cumsum(rng.normal(size=(750, 101)) + np.pad(0.4 * (long > 80) - 0.4 * (short > 80), ((0, 0), (1, 0))), 1)
    levels = signals.choose(long, short, price, 3)
    assert levels["y2"] <= levels["a1"] and levels["b2"] <= levels["x1"] and levels["y1"] < levels["x1"]
    x = signals.play(long, short, price, levels)
    same = x[1:, 0] == x[:-1, 0]
    assert set(x[:, 4]) == {1, -1} and (x[1:, 1] >= x[:-1, 2])[same].all()


def test_small_wins_and_large_losses_are_seen_through():
    """On a random walk, betting against the last moves is right far more than half of the time, and worth nothing."""
    price = random_walk(3000)
    last = np.zeros((3000, 100))
    last[:, 12:] = price[:, 12:100] - price[:, :88]
    levels = dict(zip(signals.NAMES, (80, 90, 55, 100) * 2))
    row = signals.marks(signals.play(ranks(-last), ranks(last), price, levels), price, 12)
    assert row["right"] > 57 and abs(row["share"] - 50) < 3 * row["share_error"] and not signals.honest(row)


@pytest.mark.parametrize("seed", range(5, 9))
def test_finds_levels_for_a_side_that_knows_something(seed):
    """High confidence on the long side is followed by rises. The short side knows nothing."""
    rng = np.random.default_rng(seed)
    long, short = 100 * rng.random((2, 1000, 100))
    move = rng.normal(size=long.shape) + 0.6 * (long > 90)
    price = np.column_stack([np.zeros(1000), np.cumsum(move, 1)])
    levels = signals.choose(long[:500], short[:500], price[:500], 2)
    x = signals.play(long[500:], short[500:], price[500:], levels)
    row = signals.marks(x[x[:, 4] > 0], price[500:], 2)
    assert levels["x1"] >= 90 and row["right"] > 65 and signals.honest(row)


def test_a_side_without_knowledge_mostly_stays_silent():
    silent = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        long, short = 100 * rng.random((2, 500, 100))
        levels = signals.choose(long, short, random_walk(500, 100, seed), 2)
        silent += (levels["x1"] == 100) + (levels["a1"] == 100)
    assert silent >= 10


def test_confidence_compares_with_the_past_only():
    raw = np.random.default_rng(1).normal(size=(40, 10))
    out = signals.confidence(raw, 20)
    later = raw.copy()
    later[31:] += 5
    assert np.array_equal(signals.confidence(later, 20)[:11], out[:11])
    assert out[5, 3] == pytest.approx(100 * (raw[:25] < raw[25, 3]).mean())


def test_always_long_is_no_knowledge():
    price = np.cumsum(np.random.default_rng(2).normal(0.1, 1, (1500, 101)), 1)
    rng = np.random.default_rng(4)
    levels = dict(zip(signals.NAMES, (95, 101, 50, 101, 101, 0, 0, 101)))
    row = signals.marks(signals.play(100 * rng.random((1500, 100)), np.zeros((1500, 100)), price, levels), price, 6)
    assert row["right"] > 51 and abs(row["right"] - row["drift"]) < 3 * row["right_error"] and not signals.honest(row)


def test_levels_with_large_losses_and_small_wins_are_not_allowed():
    price = random_walk(1000, seed=11)
    last = np.zeros((1000, 100))
    last[:, 12:] = price[:, 12:100] - price[:, :88]
    long, short = ranks(-last), ranks(last)
    grids = [np.array(x, float) for x in ((80, 90), (90,), (0, 30, 50, 65), (90, 97))]
    free, held = (signals._grid(long, short, price, *grids, 1.0, 50, worst) for worst in (1e18, 1.2))
    ruled_out = 0
    for i, j, k, q in np.argwhere(~np.isnan(free)):
        levels = dict(x1=grids[0][i], x2=grids[1][j], y1=grids[2][k], y2=grids[3][q], a1=100, a2=0, b1=0, b2=100)
        move = signals.play(long, short, price, levels)[:, 3]
        allowed = -move[move < 0].mean() <= 1.2 * move[move > 0].mean()
        assert np.isnan(held[i, j, k, q]) != allowed
        ruled_out += not allowed
    assert 0 < ruled_out < (~np.isnan(free)).sum()


def test_luck_is_what_knowing_nothing_gives_with_the_same_wins_and_losses():
    price = random_walk(3000)
    last = np.zeros((3000, 100))
    last[:, 12:] = price[:, 12:100] - price[:, :88]
    levels = dict(zip(signals.NAMES, (80, 90, 55, 100) * 2))
    row = signals.marks(signals.play(ranks(-last), ranks(last), price, levels), price, 12)
    assert row["luck"] > 57 and abs(row["right"] - row["luck"]) < 3
