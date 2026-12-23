"""The network must not see the future, and must be asked the same question as gradient boosting."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import neural_report  # noqa: E402
import pretrain  # noqa: E402
from concepts import find_setups, quarter_ids  # noqa: E402
from make_examples import EVENTS  # noqa: E402
from model import Encoder  # noqa: E402
from neural_inputs import build  # noqa: E402
from state import FIELDS, M, load_grid  # noqa: E402

FIRST, DAY, CUT = 700, 25, 700
CPU = torch.device("cpu")


def small(change=None):
    g, rows = load_grid(), slice(FIRST * M, (FIRST + DAY + 1) * M)
    out = {f: np.array(g[f][rows]) for f in (*FIELDS, "volume", "traded")}
    out["sessions"] = g["sessions"][FIRST:FIRST + DAY + 1]
    if change == "future":
        noise = np.random.default_rng(0).normal(0, 40, (M - CUT, 3)).cumsum(0) / 5
        for f in FIELDS:
            out[f][DAY * M + CUT:] += noise
        out["high"] = np.maximum.reduce([out[f] for f in FIELDS])
        out["low"] = np.minimum.reduce([out[f] for f in FIELDS])
        out["volume"][DAY * M + CUT:] = 9
    if change == "flip":
        out.update({f: 40000 - out[s] for f, s in zip(FIELDS, ("open", "low", "high", "close"))})
    return out


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    made = {}
    for change in (None, "future", "flip"):
        folder = tmp_path_factory.mktemp("inputs")
        build(small(change), folder, np.arange(DAY - 2, DAY + 1))
        made[change] = pretrain.Data(folder, "concepts")
    return made


def test_inputs_and_network_ignore_the_future(data):
    a, b = data[None].batch(np.array([2]), CPU), data["future"].batch(np.array([2]), CPU)
    changed = (a[0][:, :, :CUT] != b[0][:, :, :CUT]).flatten(0, 2).any(0)
    assert not [data[None].about["names"][i] for i in torch.nonzero(changed).ravel()]
    assert (a[0][:, :, CUT:] != b[0][:, :, CUT:]).any()
    torch.manual_seed(0)
    model = Encoder(data[None].inputs, 13, width=32, layers=2).eval()
    for block in model.blocks:
        torch.nn.init.normal_(block.phase.weight, std=0.1)
    with torch.no_grad():
        x, y = model(*a[:2]), model(*b[:2])
    assert torch.allclose(x[:, :, :CUT], y[:, :, :CUT], atol=1e-5)
    assert not torch.allclose(x[:, :, CUT:], y[:, :, CUT:], atol=1e-2)


def test_upside_down_inputs_match_an_upside_down_market(data):
    x, _, y = data[None].batch(np.arange(3), CPU, upside_down=True)
    x2, _, y2 = data["flip"].batch(np.arange(3), CPU)
    share = (torch.abs(x - x2) < 0.05).float().mean((0, 1, 2))
    names = data[None].about["names"]
    assert not {names[i]: round(float(s), 3) for i, s in enumerate(share) if s < 0.99}
    assert (y == y2).float().mean() > 0.999


def test_tcisd_entries_appear_on_the_minute_they_are_known(data):
    names, g = data[None].about["names"], small()
    found = find_setups(g, quarter_ids(g["sessions"]))
    found = found[found["t"] // M >= DAY - 2]
    x = data[None].batch(np.arange(3), CPU)[0]
    marked = sum(int((x[..., names.index(f"tcisd_entry_{c}{s}")] > 0).sum()) for c in ("micro", "90m", "daily") for s in "+-")
    assert marked == len(found) > 50
    for _, r in found.iterrows():
        channel = names.index(f"tcisd_entry_{('micro', '90m', 'daily')[int(r['cycle'])]}{'+' if r['side'] > 0 else '-'}")
        assert x[int(r["t"]) // M - DAY + 2, int(r["index"]), int(r["t"]) % M - 1, channel] > 0


def test_labels_match_the_read_table(data):
    code = data[None].y[2]
    meta = pd.read_parquet(EVENTS / "read.parquet")
    meta = meta[(meta["t"] // M == FIRST + DAY) & (meta["t"] % M < M - 30)]
    side = (meta["side"] < 0).astype(int)
    for k, r in enumerate(("1R", "2R", "3R")):
        assert (code[meta["index"], meta["t"] % M - 1, side, k] == meta[f"code_{r}"]).all()
    assert len(meta) > 200


@pytest.mark.no_data
def test_training_code_runs_and_resumes_on_made_up_numbers(tmp_path, monkeypatch, capsys):
    """Random inputs, tiny network. Checks the code path only, never real prices."""
    rng = np.random.default_rng(0)
    np.save(tmp_path / "x.npy", rng.normal(size=(6, 3, M, 17)).astype(np.float16))
    np.save(tmp_path / "y.npy", rng.integers(-1, 3, (6, 3, M, 2, 3)).astype(np.int8))
    about = {"names": [str(i) for i in range(17)], "price": 15, "swap": list(range(17)), "sign": [1] * 17,
             "sessions": [str(d.date()) for d in pd.bdate_range("2020-01-06", periods=6)], "grid_day": list(range(6))}
    (tmp_path / "about.json").write_text(json.dumps(about))
    data, keep = pretrain.Data(tmp_path, "concepts"), tmp_path / "c.pt"
    assert pretrain.Data(tmp_path, "price").inputs == 15

    def fresh():
        torch.manual_seed(0)
        return Encoder(17, 13, width=8, layers=1, heads=2, drop=0.1)

    def go(path):
        return pretrain.train(fresh(), data, np.arange(4), np.arange(4, 6), CPU, path, epochs=2, size=2).state_dict()

    whole = go(tmp_path / "whole.pt")
    real, calls = pretrain.check_loss, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(pretrain, "check_loss", interrupted)
    with pytest.raises(KeyboardInterrupt):
        go(keep)
    monkeypatch.setattr(pretrain, "check_loss", real)
    resumed = go(keep)
    assert "continuing after epoch 1" in capsys.readouterr().out
    assert all(torch.allclose(whole[k], resumed[k], atol=1e-6) for k in whole)


@pytest.mark.no_data
def test_training_stops_once_it_stops_improving(monkeypatch, tmp_path):
    class Made:
        def batch(self, days, device, upside_down=False):
            return torch.zeros(1, 3, 4, 2), torch.zeros(1, 4, 13), torch.zeros(1, 3, 4, 2, 3, dtype=torch.long)

    losses, seen = iter([0.9, 0.8, 0.7] + [0.75] * 50), []

    def check(model, *_):
        seen.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(losses)

    monkeypatch.setattr(pretrain, "check_loss", check)
    model = pretrain.train(Encoder(2, 13, width=8, layers=1, heads=2), Made(), np.arange(2), None, CPU, tmp_path / "c.pt")
    assert len(seen) == 3 + pretrain.STOP
    assert all(torch.equal(v, seen[2][k]) for k, v in model.state_dict().items())  # the best epoch, not the last


def test_report_reads_what_training_writes(tmp_path):
    rows = pd.read_parquet(EVENTS / "read_predictions.parquet")
    rows = rows[rows["session"].dt.year == 2020].reset_index(drop=True)
    for see, source in (("price", "price"), ("concepts", "base")):
        p = rows[["t", "index", "side"]].copy()
        p[["p0", "p1", "p2"]] = rows[[f"p{k}_{source}" for k in range(3)]].to_numpy()
        for seed in range(2):
            p.to_parquet(tmp_path / f"{see}_2020_seed{seed}.parquet", index=False)
    p.to_parquet(tmp_path / "price_2020_seed2.parquet", index=False)  # the other network lacks it: left out
    text = neural_report.report(neural_report.collect(tmp_path))
    assert "Do the concepts help the network? **no, it is worse**" in text and "2020" in text
