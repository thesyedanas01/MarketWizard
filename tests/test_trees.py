"""The decision trees and the average: nothing from the future, and they find what can be found."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightgbm")
import careful
import direction
import timeframes as tf
import trees
from crossed import BLOCKS
from test_direction import dated
from test_timeframes import changed_after

pytestmark = pytest.mark.no_data
QUICK = dict(most=30, wait=10, learning_rate=0.1, min_data_in_leaf=100, num_threads=2)
quiet = lambda *_, **__: None


def test_the_rows_on_disk_are_what_the_network_few_saw(tmp_path):
    m = dated(60)
    x, k = trees.inputs(m, tmp_path / "x.npy"), np.arange(9000, 9100)
    assert np.allclose(x[k][:, :-1], careful.Few(m, "cpu").x[k]) and (x[k, -1] == k % BLOCKS).all()


def test_no_confidence_changes_when_the_future_does(tmp_path):
    m = dated(200)
    start = direction.folds(m["days"])[2015][1]
    got = []
    for i, z in enumerate((m, changed_after(m, start * tf.MINUTES))):
        got.append(trees.confidences(z, trees.inputs(z, tmp_path / f"{i}.npy"), 1, (2014, 2015), say=quiet, **QUICK)[:2])
    days = direction.folds(m["days"])[2014]
    first = days[2] - days[1]
    for a, b in zip(*got):
        assert np.array_equal(a[:first], b[:first]) and not np.array_equal(a[first:], b[first:])


def test_trees_find_what_repeats_and_keep_themselves(tmp_path):
    """Late in the day the made-up market does what it did just before, so there is something to learn."""
    m = dated(300, "2010-06-08", "2022-01-01")
    *_, learned = trees.confidences(m, trees.inputs(m, tmp_path / "x.npy"), 1, (2018, 2020), tmp_path / "kept.models", quiet, **QUICK)
    assert all(x["new_right"] > x["up"] + 3 for x in learned.values())
    assert len(json.loads((tmp_path / "kept.models").read_text())) == 1 and np.load(tmp_path / "kept.npy").shape[1:] == (BLOCKS, 2)


def test_only_the_best_are_averaged_and_only_the_past_decides_who_they_are(tmp_path):
    """Two of five models know something, a third one only in the last year. That must not count before it is over."""
    rng = np.random.default_rng(0)
    days = np.arange("2013-01-01", "2017-01-01", dtype="datetime64[D]")
    years = days.astype("datetime64[Y]").astype(int) + 1970
    shape = (len(days), BLOCKS)
    step = rng.normal(size=shape)
    price = np.column_stack([np.zeros(len(days)), np.cumsum(step, 1)])
    ahead = direction.ahead(price, 24)
    files = []

    def rank(x):
        return 100 * x.argsort(axis=None).argsort().reshape(x.shape) / x.size
    for i, knows in enumerate((0, 1, 0, 0.8, 0)):
        x = rng.normal(size=shape) * 5 + knows * ahead
        if i == 4:
            x[years == 2016] = ahead[years == 2016]
        (tmp_path / str(i)).mkdir()
        files.append(tmp_path / str(i) / "m.npz")
        np.savez(files[-1], long=rank(x), short=rank(-x), price=price, days=days)
    long, short, *_, chosen = trees.average(files)
    assert all({"1/m", "3/m"} < set(chosen[y]) for y in (2014, 2015, 2016)) and len(chosen[2013]) == 5
    assert "4/m" in chosen["next"] and all(len(chosen[y]) == 3 for y in (2014, 2015, 2016, "next"))
    assert abs((long[years > 2013] > 90).mean() - 0.1) < 0.02 and long.shape == short.shape == shape
    with np.load(files[0]) as f:  # another last year changes nothing before it
        other = {k: f[k].copy() for k in f.files}
    other["long"][years == 2016] = 50
    np.savez(files[0], **other)
    again, *_ = trees.average(files)
    assert np.array_equal(long[years < 2016], again[years < 2016])
