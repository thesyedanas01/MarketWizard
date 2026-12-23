"""The replay page must hide the future and agree with training and predict.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from concepts import context, quarter_ids  # noqa: E402
from make_examples import EVENTS  # noqa: E402
from predict import live_state, load_models, ranked, read_market  # noqa: E402
from replay import Day  # noqa: E402
from state import FIELDS, INDICES, M, load_grid  # noqa: E402

SESSION = pd.Timestamp("2021-09-14")


@pytest.fixture(scope="module")
def world():
    g, models = load_grid(), load_models(2021)
    return g, models, Day(g, SESSION, models)


def test_page_matches_predict(world):
    g, models, day = world
    start = g["sessions"].get_loc(SESSION) * M
    for now in (45, 400, 1105, 1300):
        want = ranked(read_market(g, start + now, models))
        got = pd.DataFrame(day.view(now)["answer"]["rows"])
        assert len(want) == len(got)
        for column in ("entry", "stop", "target", "hit", "expected"):
            assert np.allclose(np.sort(want[column]), np.sort(got[column]), atol=1e-3)
        assert got["htf"][0] >= 0 and want["htf"].iloc[0] >= 0


def test_setups_against_the_htf_are_never_offered(world):
    _, _, day = world
    parent = {"micro": "90m", "90m": "daily", "daily": "weekly"}
    assert {x["htf"] for x in day.setups} == {-1, 0, 1}
    for x in day.setups:
        points = day.view(x["minute"])["directions"][parent[x["cycle"]]]
        assert x["htf"] == points * (1 if x["side"] == "LONG" else -1)
        if x["htf"] < 0:
            same = [y for y in day.setups if y["minute"] == x["minute"] and y["cycle"] == x["cycle"] and y["htf"] >= 0]
            assert same or day.next_setup(x["minute"] - 1, x["cycle"]) != x["minute"]


@pytest.mark.parametrize("now", [500, 1105])
def test_view_ignores_the_future(world, now):
    g, models, day = world
    first = g["sessions"].get_loc(SESSION) - 25
    part = {f: np.array(g[f][first * M:(first + 27) * M]) for f in (*FIELDS, "volume", "traded")}
    part["sessions"], part["offsets"] = g["sessions"][first:first + 27], g["offsets"][first:first + 27]
    cut = 25 * M + now
    for f in FIELDS:
        part[f][cut:] += np.linspace(5, 900, len(part[f]) - cut)[:, None]
    other = Day(part, SESSION, models)
    a, b = ({**d.view(now), "bars": d.bars(-M, now)} for d in (day, other))
    assert json.dumps(a) == json.dumps(b)
    assert a["bars"][-1][0] == now - 1


def test_outcomes_match_training_labels(world):
    _, _, day = world
    meta = pd.read_parquet(EVENTS / "setups.parquet")
    meta = meta[meta["session"] == SESSION]
    ended = {(x["minute"], x["index"], x["side"], x["cycle"]): x["exit"] for x in day.view(M)["setups"]}
    assert len(meta) > 10
    for _, r in meta.iterrows():
        key = (r["t"] % M, INDICES[r["index"]], "LONG" if r["side"] > 0 else "SHORT",
               ("micro", "90m", "daily")[r["cycle"]])
        assert ended[key]["result"] == ("time", "target", "stop")[r["code_2R"]]
        assert np.isclose(ended[key]["r"], r["result_2R"] - r["cost"], atol=2e-3)


def test_drawn_true_opens_match_the_model(world):
    g, _, day = world
    s, now = live_state(g, g["sessions"].get_loc(SESSION) * M + 1040)
    values = {x[0]: x[3] for x in context(s, quarter_ids(s["sessions"])) if x[0].startswith("true_open")}
    close = day.prices["close"][now - 1]
    for name in ("day", "90m", "micro", "week"):
        shown = [x for x in day.view(1040)["opens"] if x["cycle"] == name and x["until"] > 1039][-1]
        assert (np.sign(close - np.array(shown["prices"])) == np.sign(values[f"true_open_{name}"][now - 1])).all()


def test_server_saves_reviews_and_keeps_later_years_locked(tmp_path, monkeypatch):
    import server
    from fastapi.testclient import TestClient
    monkeypatch.setattr(server, "REVIEWS", tmp_path / "r.csv")
    client = TestClient(server.app, base_url="http://127.0.0.1")
    review = {"session": "2021-09-14", "id": "940-NQ-SHORT-90m", "verdict": "take", "note": 'a, "b"'}
    assert client.post("/api/reviews", json=review).status_code == 200
    client.post("/api/reviews", json={**review, "verdict": "wrong"})
    saved = client.get("/api/reviews", params={"session": "2021-09-14"}).json()
    assert [(r["verdict"], r["note"]) for r in saved] == [("wrong", 'a, "b"')]
    step = {"session": "2021-09-14", "after": 930, "now": 1000, "pause": "90m"}
    step |= {"after": 1, "now": M}
    due = client.get("/api/next", params={"session": "2021-09-14", "now": 1, "cycle": "90m"}).json()["minute"]
    body = client.get("/api/step", params=step).json()
    assert body["now"] == due < M and body["bars"][-1][0] == due - 1  # stopped at the setup, nothing later sent
    assert client.get("/api/step", params={**step, "session": "2025-03-04"}).status_code == 404
    assert max(client.get("/api/sessions").json()) < "2024"
    assert TestClient(server.app, base_url="http://evil.example").get("/api/sessions").status_code == 400
