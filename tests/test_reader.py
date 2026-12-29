"""The reader cannot see the future, answers upside-down markets with the opposite, and continues after a stop."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import exam
import reader
from market import SLOTS, flip
from test_exam import dated

no_data = pytest.mark.no_data
TINY = dict(hidden=8, layers=2)


@pytest.fixture(scope="module", params=[False, True])
def net(request):
    torch.manual_seed(0)
    return reader.Reader(**TINY, rules=5, look_back=request.param, width=6).to(reader.DEVICE).eval()


@no_data
def test_cannot_see_the_future(net):
    m = dated(90)

    def answers(x, ahead=0):
        return np.roll(reader.features(net, x)[0].cpu().numpy()[:, :3].round(4), -ahead, 0)
    for day, candle in ((50, 0), (61, 17), (70, SLOTS - 1)):
        assert not exam.peeks(answers, m, day, candle)
        assert exam.peeks(lambda x: answers(x, ahead=1), m, day, candle)  # the check itself works


@no_data
def test_an_upside_down_market_gets_the_opposite(net):
    m = dated(60)
    a, b = (reader.features(net, x)[0].cpu().numpy() for x in (m, flip(m, -np.ones(m["close"].size // 3))))
    assert np.abs(a).max() > 1e-3
    np.testing.assert_allclose(a, -b, atol=1e-4)


@no_data
def test_the_last_layer_learns_only_from_earlier_days():
    rng = np.random.default_rng(0)
    seen, goal = torch.as_tensor(rng.normal(size=(100 * SLOTS, 6)), dtype=torch.float32), rng.normal(size=100 * SLOTS)
    other = goal.copy()
    other[60 * SLOTS:] = 5
    years = [(40, 60), (60, 80), (80, 100)]
    a, b = reader.decide(seen, goal, years), reader.decide(seen, other, years)
    assert (a[:40] == 0).all() and (a[:80] == b[:80]).all() and (a[80:] != b[80:]).any()


@no_data
def test_the_last_layer_finds_what_pays():
    rng = np.random.default_rng(0)
    seen = rng.normal(size=(200 * SLOTS, 6))
    goal = 0.1 * seen[:, 2] + rng.normal(size=len(seen))
    want = reader.decide(torch.as_tensor(seen, dtype=torch.float32), goal, [(100, 200)])
    assert np.corrcoef(want[100:].ravel(), seen[100 * SLOTS:, 2])[0, 1] > 0.8


@no_data
def test_a_stopped_run_ends_the_same(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for seed in (1, reader.HELD_OUT, reader.HELD_OUT + reader.LIVELY):
        reader.write_held(tmp_path / f"{seed}.npz", rng.integers(-1, 2, (80 * SLOTS, 5)).astype(np.int8))
    monkeypatch.setitem(reader.SIZES, "test", TINY)
    monkeypatch.setattr(reader, "fake", lambda seed: dated(80, seed % 1000))
    small = dict(markets=(1,), steps=4, batch=2, days=2, warm=1, device="cpu")
    assert reader.imitate("test-days", tmp_path, tmp_path / "whole.pt", **small)
    while not reader.imitate("test-days", tmp_path, tmp_path / "parts.pt", minutes=0, **small):
        pass
    a, b = (reader.open_reader(tmp_path / f"{x}.pt", "cpu").state_dict() for x in ("whole", "parts"))
    assert all(torch.equal(a[k], b[k]) for k in a)


@no_data
def test_positions_survive_being_packed(tmp_path):
    held = np.random.default_rng(0).integers(-1, 2, (101, 7)).astype(np.int8)
    reader.write_held(tmp_path / "x.npz", held)
    assert (reader.read_held(tmp_path / "x.npz") == held).all()


def test_exercises_are_the_same_every_time(tmp_path):
    for name, workers in (("a", 1), ("b", 2), ("c", 3)):
        reader.exercises(tmp_path / name, count=24, markets=(), workers=workers)
    a, b, c = (reader.read_held(tmp_path / name / f"{reader.HELD_OUT}.npz") for name in "abc")
    assert a.shape[1] == 24 and (a == b).all() and (a == c).all()


@no_data
def test_limited_profits_use_only_earlier_days_and_have_a_limit():
    m = dated(60)
    x = reader.limited(m)
    other = {k: v.copy() if k in ("open", "high", "low", "close") else v for k, v in m.items()}
    for name in ("open", "high", "low", "close"):
        other[name][40:] = other[name][40:] * 3 - 1
    assert np.array_equal(reader.limited(other)[:40 * SLOTS - 1], x[:40 * SLOTS - 1])
    assert np.abs(x).max() == 1 and (np.abs(x) < 1).mean() > 0.3
    assert np.allclose(reader.limited(flip(m, -np.ones(m["close"].size // 3)))[SLOTS:], -x[SLOTS:], atol=1e-6)


@no_data
def test_habits_that_treat_all_directions_alike_change_nothing():
    rng = np.random.default_rng(0)
    seen, goal = torch.as_tensor(rng.normal(size=(200 * SLOTS, 6)), dtype=torch.float32), rng.normal(size=200 * SLOTS)
    plain = reader.decide(seen, goal, [(100, 200)])
    assert np.allclose(plain, reader.decide(seen, goal, [(100, 200)], habit=3 * torch.eye(6, dtype=torch.float64)), atol=1e-6)
