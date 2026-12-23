"""Replay page. python src/server.py, then open http://127.0.0.1:8000

The browser is only ever sent minutes that have already been replayed.
"""
import argparse
import csv
import threading
from collections import OrderedDict
from datetime import datetime
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from predict import load_models
from replay import Day
from state import M, ROOT, load_grid
from train import YEARS

REVIEWS = ROOT / "reports" / "trader_review.csv"
COLUMNS = ["saved_at", "session", "id", "verdict", "note"]
Cycle = Literal["daily", "90m", "micro"]

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
grid = load_grid()
SESSIONS = [str(s.date()) for s in grid["sessions"] if s.year in YEARS]
models, days, lock, review_lock = {}, OrderedDict(), threading.Lock(), threading.Lock()


def get_day(session):
    if session not in SESSIONS:
        raise HTTPException(404, "Not a trading day in 2020-2023. Later years are locked.")
    with lock:
        if session not in days:
            year = int(session[:4])
            if year not in models:
                models[year] = load_models(year)
            days[session] = Day(grid, session, models[year])
            while len(days) > 4:
                days.popitem(last=False)
        days.move_to_end(session)
        return days[session]


@app.get("/api/sessions")
def sessions():
    return SESSIONS


@app.get("/api/step")
def step(session: str, after: int, now: int, pause: Cycle | None = None):
    """Bars from `after` up to `now`. With pause, stop early at that cycle's next setup."""
    day = get_day(session)
    now = max(1, min(now, M))
    if pause:
        found = day.next_setup(max(after, 0), pause)
        now = min(now, found) if found else now
    return {**day.view(now), "bars": day.bars(after, now)}


@app.get("/api/next")
def next_setup(session: str, now: int, cycle: Cycle):
    return {"minute": get_day(session).next_setup(now, cycle)}


class Review(BaseModel):
    session: str
    id: str = Field(max_length=60)
    verdict: Literal["take", "skip", "wrong", "missed"]
    note: str = Field("", max_length=500)


@app.get("/api/reviews")
def reviews(session: str):
    if not REVIEWS.exists():
        return []
    with REVIEWS.open(newline="", encoding="utf-8") as f:
        latest = {r["id"]: r for r in csv.DictReader(f) if r["session"] == session}
    return list(latest.values())


@app.post("/api/reviews")
def save_review(r: Review):
    if r.session not in SESSIONS:
        raise HTTPException(404, "Unknown session")
    with review_lock:
        new = not REVIEWS.exists()
        with REVIEWS.open("a", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            if new:
                out.writerow(COLUMNS)
            out.writerow([datetime.now().isoformat(timespec="seconds"), r.session, r.id, r.verdict, r.note])
    return {"saved": True}


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="127.0.0.1", port=parser.parse_args().port, log_level="warning")
