"""Learning a market directly: nothing from the future, nothing from the sealed years, and two separate sides."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import direction
import signals
import timeframes as tf
from crossed import BLOCKS
from market import PRICES
from seven import Eyes, Seven
from test_timeframes import changed_after, fake

pytestmark = pytest.mark.no_data


def dated(days, first="2012-01-02", last="2016-01-01"):
    """A made-up market whose days are spread over these years."""
    x = fake(60)
    every = np.arange(first, last, dtype="datetime64[D]")
    every = every[np.is_busday(every)]
    return {**{k: np.tile(v, (days // 60 + 1, 1, 1))[:days] for k, v in x.items() if k != "days"},
            "days": every[np.linspace(0, len(every) - 1, days).astype(int)]}


def test_the_sealed_years_cannot_be_reached(monkeypatch):
    m = dated(100, "2020-01-01", "2024-01-01")
    monkeypatch.setattr(tf, "load", lambda seed=None, real=False: m)
    for name in ("real", "n1"):
        got = direction.market(name)[0]
        assert got["days"][-1] < np.datetime64("2022-01-01") and len(got["close"]) == len(got["days"]) == 50
        assert got["close"].base is None
    assert max(direction.YEARS) < 2022


def test_the_expected_move_uses_only_what_was_known():
    m = fake()
    size = direction.expected(m, direction.prices(m))
    for k in (8000, 11111, 13333):
        later = changed_after(m, k * tf.STEP)
        other = direction.expected(later, direction.prices(later))
        same = size.reshape(-1, 5)[:k + 1], other.reshape(-1, 5)[:k + 1]
        assert np.allclose(*same) and not np.allclose(size, other)


def test_goals_are_what_happened_next_and_never_cross_the_night():
    m = fake()
    price = direction.prices(m)
    clear, counts, _ = (x.reshape(60, BLOCKS, *x.shape[1:]) for x in direction.goals(m))
    size = direction.expected(m, price)
    for d, t, h in ((30, 100, 3), (45, 7, 0), (40, 60, 2), (35, 200, 1), (50, 250, 4)):
        move = price[d, min(t + direction.AHEAD[h], BLOCKS)] - price[d, t]
        assert clear[d, t, h].tolist() == [move > 0.5 * size[d, t, h], move < -0.5 * size[d, t, h]]
    assert not (clear[..., 0] * clear[..., 1]).any()
    assert counts[0, BLOCKS - 4].tolist() == [1, 1, 0, 0, 0]
    assert counts[0, 0].tolist() == [1] * 5 and counts[0, -1].tolist() == [0] * 5


def test_turning_the_picture_is_the_same_as_turning_the_market():
    m = fake()
    other = {k: v.copy() for k, v in m.items()}
    tf._turn(*(other[p].reshape(-1, 3) for p in PRICES), -np.ones(m["close"][..., 0].size), 1)
    at = np.arange(12000, 12050)
    a, b = (Eyes(tf.Timeframes(x), "cpu").at(at) for x in (m, other))
    for x, y in zip(direction.turned(a), b):
        assert np.allclose(x, y, atol=0.03)


def test_no_confidence_changes_when_the_future_does():
    """The whole way: learning, stopping, scores and confidences. Only the last year of the market is replaced."""
    m = dated(200)
    start = direction.folds(m["days"])[2015][1]
    later = changed_after(m, start * tf.MINUTES)
    quick = dict(steps=6, every=3, batch=64)
    (*a, _), (*b, _) = (direction.confidences(x, "small", 1, None, "cpu", (2014, 2015), lambda *_, **__: None, **quick) for x in (m, later))
    days = direction.folds(m["days"])[2014]
    first = days[2] - days[1]
    for x, y in zip(a, b):
        assert np.array_equal(x[:first], y[:first]) and not np.array_equal(x[first:], y[first:])
    assert 0 <= a[0].min() and a[0].max() <= 100
    assert np.abs(a[0] + a[1] - 100).mean() > 1  # the short side is not just the long side turned around


def test_a_taught_reader_sees_only_the_past_and_turns_with_the_market(tmp_path):
    torch.manual_seed(0)
    net = Seven(hidden=16, layers=1, tasks=5, width=6)
    torch.save(dict(net=net.state_dict(), shape=net.shape), tmp_path / "x.pt")
    m, k = dated(200, "2010-06-08"), 40000
    turned = {a: v.copy() for a, v in m.items()}
    tf._turn(*(turned[p].reshape(-1, 3) for p in PRICES), -np.ones(m["close"][..., 0].size), 1)
    one, two, other = (direction.Taught(x, "cpu", tmp_path / "x.pt") for x in (m, changed_after(m, k * tf.STEP), turned))
    assert np.allclose(one.x[:k + 1], two.x[:k + 1], atol=1e-4) and not np.allclose(one.x, two.x, atol=1e-2)
    some = torch.arange(20000, 20100)
    assert np.allclose(one.at(some, True)[0][1], other.at(some)[0][0], atol=0.15)


def test_levels_of_a_year_come_from_the_years_before():
    rng = np.random.default_rng(0)
    years = np.repeat(np.arange(2013, 2022), 60)
    long, short = 100 * rng.random((2, len(years), BLOCKS))
    price = np.cumsum(rng.normal(size=(len(years), BLOCKS + 1)) + np.pad(0.5 * (long > 90) - 0.5 * (short > 90), ((0, 0), (1, 0))), 1)
    found, levels = direction.judge(long, short, price, years)
    changed = price.copy()
    changed[years >= 2018] *= -1
    other = direction.judge(long, short, changed, years)[1]
    assert all(levels[y] == other[y] for y in (2015, 2016, 2017, 2018)) and any(levels[y] != other[y] for y in (2019, 2020, 2021))
    assert set(years[found[:, 0].astype(int)]) == set(direction.JUDGED)


def test_a_whole_run_keeps_results_and_networks_and_shows_what_was_learned(tmp_path, monkeypatch):
    """Late in the day the made-up market does what it did just before, so there is something to learn."""
    monkeypatch.setattr(tf, "load", lambda seed=None, real=False: dated(480, "2010-06-08", "2024-01-01"))
    direction.run(tmp_path, 2, ["real"], ["linear"], steps=40, every=20, batch=256)
    got = json.loads((tmp_path / "real_linear.json").read_text())
    assert list(got["learned"]) == [str(y) for y in direction.YEARS] and set(got["next"]) == set(signals.NAMES)
    assert np.mean([x["new"] for x in got["learned"].values()]) > 0
    saved = torch.load(tmp_path / "real_linear.pt", weights_only=True)
    net = direction.Direction(saved["inputs"], **direction.VERSIONS["linear"], drop=0)
    net.load_state_dict(saved["nets"][1])
    assert len(saved["nets"]) == 2 and saved["before"].shape[1:] == (BLOCKS, 2)
    with np.load(tmp_path / "real_linear.npz") as f:
        assert f["days"][-1] < direction.SEAL and f["long"].shape == f["short"].shape


def test_knowing_only_that_the_market_is_lively_is_no_skill():
    clear = torch.zeros(1000, 3, 2)
    clear[torch.arange(1000), :, torch.arange(1000) % 2] = 1
    counts = torch.ones(1000, 3, 1)
    sure = torch.full((1000, 3, 2), 3.0)
    assert float(direction.astray(sure, clear, counts)) == pytest.approx(np.log(2))
    assert float(direction.astray(torch.where(clear > 0, 3.0, -3.0), clear, counts)) < 0.1


@pytest.mark.parametrize("knows", [0, 1])
def test_beyond_ignores_a_rising_market_and_sees_knowledge(knows):
    """The market rises, most of all in some hours in which the long confidence is always high. That alone is worth nothing."""
    rng = np.random.default_rng(knows)
    days, years = 1000, np.repeat(np.arange(2015, 2019), 250)
    busy = np.arange(BLOCKS) % 88 < 30
    long, short = 80 * rng.random((2, days, BLOCKS)) + 20 * busy
    step = rng.normal(0.05 + 0.1 * busy, 1, (days, BLOCKS)) + knows * (0.4 * (long > 90) - 0.4 * (short > 90))
    price = np.column_stack([np.zeros(days), np.cumsum(step, 1)])
    got = direction.beyond(long, short, price, years)
    for side in ("long", "short"):
        for what in ("right", "move"):
            sure = got[f"{side}_{what}"] / got[f"{side}_{what}_error"]
            assert sure > 3 if knows else abs(sure) < 3
