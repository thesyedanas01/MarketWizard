"""The any-time tool must see exactly what training saw. Needs data/events/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from concepts import features, find_setups, quarter_ids  # noqa: E402
from make_examples import EVENTS  # noqa: E402
from predict import live_state  # noqa: E402
from state import load_grid  # noqa: E402


@pytest.mark.parametrize("seed", range(6))
def test_replay_matches_training(seed):
    g = load_grid()
    meta = pd.read_parquet(EVENTS / "read.parquet")
    X = np.load(EVENTS / "read_X.npy", mmap_mode="r")
    names = pd.read_csv(EVENTS / "read_features.csv")["name"]
    row = int(np.random.default_rng(seed).integers(len(meta) // 2, len(meta)))
    r = meta.iloc[row]
    s, now = live_state(g, int(r["t"]))
    live, _, _ = features(s, quarter_ids(s["sessions"]), [now], [r["index"]], [r["side"]])
    same = np.isclose(live[0], X[row], rtol=1e-3, atol=2e-3, equal_nan=True)
    # ages are capped by the shorter history, so very old events may differ
    old = np.array(["age" in n for n in names]) & (X[row] > 1000)
    assert not list(names[~same & ~old])


def test_replay_finds_the_same_setups():
    g = load_grid()
    meta = pd.read_parquet(EVENTS / "setups.parquet")
    for t in meta["t"].drop_duplicates().sample(8, random_state=1):
        s, now = live_state(g, int(t))
        live = find_setups(s, quarter_ids(s["sessions"]))
        live = live[live["t"] == now]
        want = meta[meta["t"] == t]
        for _, r in want.iterrows():
            hit = live[(live["index"] == r["index"]) & (live["side"] == r["side"])
                       & (live["cycle"] == r["cycle"])]
            assert np.isclose(hit["stop"], r["stop"], atol=0.01).any()
