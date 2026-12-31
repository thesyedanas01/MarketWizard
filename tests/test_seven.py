"""The reader of all candle sizes: only the past, the mirror rule, and a last layer that finds what is there."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import crossed
import exam
import seven
import timeframes as tf
from market import PRICES
from test_timeframes import changed_after, fake

no_data = pytest.mark.no_data
SMALL = dict(hidden=16, layers=1, tasks=5, width=6)


@pytest.fixture(scope="module")
def m():
    return fake()


@pytest.fixture(scope="module", params=[False, True])
def net(request):
    torch.manual_seed(0)
    return seven.Seven(**SMALL, steps_through=request.param).to(seven.DEVICE).eval()


@no_data
def test_sees_the_same_as_the_slow_way(m):
    tables, d = tf.Timeframes(m), np.arange(12000, 12100)
    candles, passed, clock, _ = seven.Eyes(tables).at(d)
    at = 0
    for i, (name, (want, far)) in enumerate(tables.at(d).items()):
        got = candles[:, at:at + tf.LAST[name]].unflatten(2, (3, 5)).cpu().numpy()
        assert np.allclose(got, want, atol=1e-5) and np.allclose(passed[:, i].cpu(), far), name
        at += tf.LAST[name]
    assert (clock.cpu().numpy() == (d + 1) % crossed.BLOCKS).all()


@no_data
def test_earlier_days_are_the_right_ones(m):
    tables, d = tf.Timeframes(m), 12345
    eyes = seven.Eyes(tables)
    close, k = tables.whole["5m"][:, :, 3], d + 1
    past = eyes.at([d])[3].cpu().numpy().reshape(5, 2, 3) * eyes.usual[d].cpu().numpy()
    start = k // 6 * 6
    for day in range(1, 6):
        a, b = k - day * crossed.BLOCKS, start - day * crossed.BLOCKS
        assert np.allclose(past[day - 1, 0], close[a] - close[a - 1], atol=1e-6)
        assert np.allclose(past[day - 1, 1], close[b + 5] - close[b - 1], atol=1e-6)


@no_data
def test_cannot_see_the_future(m, net):
    before = seven.features(net, seven.Eyes(tf.Timeframes(m))).cpu().numpy()
    for k in (8000, 11111, 13333):
        after = seven.features(net, seven.Eyes(tf.Timeframes(changed_after(m, k * tf.STEP)))).cpu().numpy()
        assert np.allclose(before[:k + 1], after[:k + 1], atol=1e-5) and np.abs(before[k + 1:] - after[k + 1:]).max() > 1e-3


@no_data
def test_an_upside_down_market_gets_the_opposite(m, net):
    other = {k: v.copy() for k, v in m.items()}
    tf._turn(*(other[p].reshape(-1, 3) for p in PRICES), -np.ones(m["close"][..., 0].size), 1)
    a, b = (seven.features(net, seven.Eyes(tf.Timeframes(x))).cpu().numpy() for x in (m, other))
    assert np.abs(a).max() > 1e-3 and np.abs(a + b).max() < 0.02 * np.abs(a).max()


@no_data
def test_half_hours_and_goals_use_only_what_was_known(m):
    half = seven.halves(m)
    assert np.allclose(half["close"][:, :, 0], m["close"].reshape(60, 44, 30, 3)[:, :, -1, 0])
    trade = crossed.trading(m)
    pays, limit = seven.goals(trade)
    assert np.abs(limit).max() == 1 and np.allclose(limit[crossed.BLOCKS:, 1:].reshape(-1, 3).shape, (59 * crossed.BLOCKS, 3))
    later = {k: v.copy() for k, v in trade.items()}
    later["open"][40:] *= 3
    later["close"][40:] *= 3
    assert np.array_equal(seven.goals(later)[1][:40 * crossed.BLOCKS], limit[:40 * crossed.BLOCKS])


def dated(days, seed=0):
    x = fake(60, seed)
    every = np.arange("2011-01-01", "2024-01-01", dtype="datetime64[D]")
    picked = every[np.is_busday(every)][::len(every) // days][:days]
    return {**{k: np.tile(v, (days // 60 + 1, 1, 1))[:days] for k, v in x.items() if k != "days"}, "days": picked}


@no_data
@pytest.mark.parametrize("legs", [(1, 1, 1), (1, 0, -1)])
def test_the_last_layer_finds_a_pattern_in_all_indices_and_in_one_against_another(legs):
    """Numbers of which one is right 60% of the time. The other part of the last layer must then hardly count."""
    rng, days = np.random.default_rng(0), 230
    x = dated(days)
    n = days * crossed.BLOCKS
    side = rng.choice([-1.0, 1.0], n)
    right = np.where(rng.random(n) < 0.6, side, -side)
    move = 1e-3 * (right[:, None] * np.array(legs) + 0.1 * rng.normal(size=(n, 3)))
    price = np.cumsum(move, 0).reshape(days, crossed.BLOCKS, 3)
    trade = dict(open=price - move.reshape(price.shape), close=price, can=np.ones(price.shape, bool), days=x["days"])
    seen = torch.as_tensor(np.column_stack([side, rng.normal(size=(n, 5))]), dtype=torch.float32)
    old, crossed.trading = crossed.trading, lambda _: trade
    try:
        s = seven.summary(seen, x, side)
        row = seven.test(seen, x, side, np.array(legs), s)
        assert row["passed"] and row["finds"] > 0.8 * row["sees"] > 0
        if sum(legs) == 0:
            assert row["finds"] > row["finds_together"] + 1
        want = seven.decide(seen, s)
        later = torch.cat([seen[:-crossed.BLOCKS * 5], -seen[-crossed.BLOCKS * 5:]])
        assert np.array_equal(seven.decide(later, s)[:-5], want[:-5])
    finally:
        crossed.trading = old


@no_data
def test_a_stopped_training_goes_on_the_same_way(tmp_path):
    rng = np.random.default_rng(0)
    for seed in range(3):
        folder = tmp_path / "ex" / str(seed)
        folder.mkdir(parents=True)
        n, last = 400, sum(tf.LAST.values())
        candles = rng.normal(size=(n, last, 15)).astype(np.float16)
        np.save(folder / "candles.npy", candles)
        np.save(folder / "passed.npy", rng.random((n, len(tf.LAST))).astype(np.float16))
        np.save(folder / "clock.npy", rng.integers(0, crossed.BLOCKS, n))
        np.save(folder / "past.npy", rng.normal(size=(n, 30)).astype(np.float16))
        np.save(folder / "held.npy", np.sign(candles[:, -9:-4, 0]).astype(np.int8))
    seven.SIZES["test"] = dict(hidden=16, layers=1)
    args = dict(steps=24, batch=64, some=4)
    seven.imitate("test", tmp_path / "ex", tmp_path / "whole.pt", None, **args)
    whole = torch.load(tmp_path / "whole.pt", weights_only=True)
    assert whole["step"] == 24 and whole["log"][-1][0] == 24

    class Stop(Exception):
        pass
    saved, count = torch.save, []

    def stop(x, path):
        saved(x, path)
        count.append(1)
        if len(count) == 5:
            raise Stop
    torch.save = stop
    try:
        with pytest.raises(Stop):
            seven.imitate("test", tmp_path / "ex", tmp_path / "parts.pt", None, **args)
    finally:
        torch.save = saved
    seven.imitate("test", tmp_path / "ex", tmp_path / "parts.pt", None, **args)
    again = torch.load(tmp_path / "parts.pt", weights_only=True)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(whole["net"].values(), again["net"].values()))
