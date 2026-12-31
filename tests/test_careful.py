"""The slow training: nothing from the future, confident moments count more, and several epochs that can be looked at."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import careful
import direction
import signals
import timeframes as tf
from crossed import BLOCKS
from market import PRICES
from test_direction import dated
from test_timeframes import changed_after, fake

pytestmark = pytest.mark.no_data
QUICK = dict(epochs=2, checks=2, batch=2048)
SILENT = dict(say=lambda *_, **__: None, look=careful.look, teach=careful.learn)


def test_the_three_networks_have_the_sizes_that_are_written_down():
    size = {v: sum(p.numel() for p in careful.build(338 if v == "few" else 3308, v).parameters()) for v in careful.VERSIONS}
    assert size["same"] == 684_111 and size["tiny"] < 60_000 and size["few"] < 32_000


def test_few_is_the_mean_of_the_indices_over_the_last_candles():
    m = fake()
    k = torch.arange(12000, 12010)
    few, whole = careful.look(m, "cpu", "few"), direction.Candles(m, "cpu")
    (rows, _), (full, _) = few.at(k), whole.at(k)
    assert rows[0].shape == (10, few.inputs)
    end = sum(tf.LAST.values())
    week = full[0][:, :end * 15].reshape(10, end, 3, 5)
    assert torch.allclose(rows[0][:, 7 * 40:8 * 40], week[:, end - 8:].mean(2).flatten(1), atol=1e-6)
    first = tf.LAST["1m"]
    assert torch.allclose(rows[0][:, :40], week[:, first - 8:first].mean(2).flatten(1), atol=1e-6)


def test_few_sees_no_future_and_turns_with_the_market():
    m, k = fake(), torch.arange(11900, 12000)
    one, two = (careful.look(x, "cpu", "few").at(k)[0][0] for x in (m, changed_after(m, 12000 * tf.STEP)))
    assert torch.equal(one, two)
    other = {a: v.copy() for a, v in m.items()}
    tf._turn(*(other[p].reshape(-1, 3) for p in PRICES), -np.ones(m["close"][..., 0].size), 1)
    assert torch.allclose(careful.look(m, "cpu", "few").at(k, True)[0][1], careful.look(other, "cpu", "few").at(k)[0][0], atol=0.03)


def test_only_the_most_confident_moments_count_more():
    answer = torch.zeros(1000, 5, 2)
    answer[:, :, 0] = torch.arange(1000.0)[:, None]
    answer[:, :, 1] = -torch.arange(1000.0)[:, None]
    much = careful.importance(answer, 0.1, 8.0)
    assert (much[:100] == 9).all() and (much[-100:] == 9).all() and (much[100:900] == 1).all()
    assert (careful.importance(answer, 0.1, 0.0) == 1).all()


def test_no_confidence_changes_when_the_future_does():
    m = dated(200)
    start = direction.folds(m["days"])[2015][1]
    later = changed_after(m, start * tf.MINUTES)
    (*a, _), (*b, _) = (direction.confidences(x, "few", 1, None, "cpu", (2014, 2015), **SILENT, **QUICK) for x in (m, later))
    days = direction.folds(m["days"])[2014]
    first = days[2] - days[1]
    for x, y in zip(a, b):
        assert np.array_equal(x[:first], y[:first]) and not np.array_equal(x[first:], y[first:])


def test_the_new_year_decides_nothing():
    """With another new year the networks are the same to the last digit, only the curve differs."""
    m = dated(200)
    fold = direction.folds(m["days"])[2014]
    got = []
    for x in (m, changed_after(m, fold[1] * tf.MINUTES)):
        aims = [torch.as_tensor(a) for a in direction.goals(x)]
        got.append(careful.learn(careful.look(x, "cpu", "few"), aims, fold, "few", 1, **QUICK))
    for x, y in zip(got[0][0][0].state_dict().values(), got[1][0][0].state_dict().values()):
        assert torch.equal(x, y)
    a, b = (x[2]["curve"] for x in got)
    assert [x[1:3] for x in a] == [x[1:3] for x in b] and [x[3] for x in a] != [x[3] for x in b]


def test_a_whole_run_learns_several_epochs_and_writes_the_curve(tmp_path, monkeypatch):
    monkeypatch.setattr(tf, "load", lambda seed=None, real=False: dated(480, "2010-06-08", "2024-01-01"))
    direction.run(tmp_path, 2, ["real"], ["few"], worst=1.2, look=careful.look, teach=careful.learn, epochs=3, checks=2, batch=4096, rate=3e-3)
    got = json.loads((tmp_path / "real_few.json").read_text())
    for x in got["learned"].values():
        assert x["until"] == pytest.approx(3, abs=0.1) and len(x["curve"]) == 6 and len(x["curve"][0]) == 4
    assert np.mean([x["new"] for x in got["learned"].values()]) > 0  # late in the day this market repeats itself
    saved = torch.load(tmp_path / "real_few.pt", weights_only=True)
    careful.build(saved["inputs"], "few").load_state_dict(saved["nets"][1])
    assert max(x for level in got["levels"].values() for x in level.values()) <= 100 and set(got["next"]) == set(signals.NAMES)
    assert saved["before"].shape[1:] == (BLOCKS, 2)
