import numpy as np
import pytest

torch = pytest.importorskip("torch")
import exam
import network
from market import SLOTS, flip
from test_rules import market

pytestmark = pytest.mark.no_data


@pytest.fixture(scope="module")
def made_up():
    return market(60, 0)


def nets(n=1):
    torch.manual_seed(0)
    return [network.Network(**network.SMALL).eval() for _ in range(n)]


def test_cannot_see_the_future(made_up):
    for day, candle in ((30, 0), (31, 17), (40, SLOTS - 1)):
        assert not exam.peeks(lambda m: network.decide(nets(), m).round(5), made_up, day, candle)


def test_an_upside_down_market_gets_the_opposite_answer(made_up):
    other = flip(made_up, -np.ones(made_up["close"].size // 3))
    a, b = (network.decide(nets(), m) for m in (made_up, other))
    assert np.abs(a).max() > 1e-3
    np.testing.assert_allclose(a, -b, atol=1e-5)


def test_answers_are_confidences(made_up):
    want = network.decide(nets(2), made_up)
    assert want.shape == made_up["close"].shape and np.abs(want).max() <= 1
