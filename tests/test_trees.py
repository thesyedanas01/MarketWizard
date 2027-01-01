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


def test_the_average_is_a_confidence_and_sees_only_the_past(tmp_path):
    rng = np.random.default_rng(0)
    long, short = 100 * rng.random((2, 2, 700, 50))
    price, days = rng.normal(size=(700, 51)), np.arange(700)

    def mean(x):
        for i in range(2):
            np.savez(tmp_path / f"{i}.npz", long=x[i], short=short[i], price=price, days=days)
        return trees.average([tmp_path / "0.npz", tmp_path / "1.npz"])[0]
    one, later = mean(long), long.copy()
    later[:, 500:] = 100 - later[:, 500:] ** 2 / 100
    two = mean(later)
    assert np.array_equal(one[:500], two[:500]) and not np.array_equal(one[500:], two[500:])
    assert abs((one[300:] > 90).mean() - 0.1) < 0.01  # a tenth is above 90 again, which a plain mean would not give
