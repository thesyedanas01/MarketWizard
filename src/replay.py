"""One past session, prepared for minute-by-minute replay.

`now` is the number of closed minutes since 18:00. Everything returned by Day.view(now)
could have been known at that moment.
"""
import numpy as np
import pandas as pd

from concepts import CYCLES, direction, divergence, quarter_ids, segments
from evaluate import MARGIN
from labels import cost_ticks
from predict import judge, live_state, load_models, ranked
from state import FIELDS, INDICES, M, TICK
from train import TARGET

NAMES = {code: name for name, (code, _, _) in CYCLES.items()}
# (cycle, minute of its first true open, minutes between them)
TRUE_OPENS = (("day", 360, M), ("90m", 90, 360), ("micro", 23, 90))


def follow(o, h, l, c, begin, side, stop, limit):
    """When and how a trade ended: (exit bar, code, R before costs). Same rules as labels.outcomes."""
    entry = o[begin]
    risk = (entry - stop) * side
    if risk <= 0:
        return None
    end = min(begin + limit, (begin // M + 1) * M)
    for b in range(begin, end):
        worst, best = (l[b], h[b]) if side > 0 else (h[b], l[b])
        if (worst - stop) * side <= 0:
            return b, 2, min((o[b] - stop) * side, 0.0) / risk - 1
        if (best - entry) * side >= TARGET * risk:
            return b, 1, float(TARGET)
    return end - 1, 0, (c[end - 1] - entry) * side / risk


class Day:
    def __init__(self, g, session, models=None):
        self.session = pd.Timestamp(session)
        day = g["sessions"].get_loc(self.session)
        s, last = live_state(g, day * M + M - 1)
        self.base = base = int(last) - (M - 1)  # this session's first bar inside s
        # The final bar is real but no decision ever reads it: it is only drawn, and can end a trade.
        for f in FIELDS:
            s[f][last] = g[f][day * M + M - 1]
        offset = g["offsets"][day]
        self.prices = {f: s[f].astype(np.float64) - offset for f in FIELDS}
        traded = np.asarray(g["traded"][day * M - 5:day * M + M]).any(axis=1)
        self.open_at = {m for m in range(1, M) if traded[m:m + 5].any()}
        rows = judge(s, base + np.array(sorted(self.open_at)), offset,
                     models or load_models(self.session.year))
        rows["minute"] = rows["t"] - base
        self.reads = rows[rows["source"] == "read"].set_index("minute").sort_index()
        self.setups = [self._setup(r, offset) for r in
                       rows[rows["source"] == "tCISD"].sort_values("t").to_dict("records")]
        self.ssmts = self._ssmts(s)
        self.opens = self._opens(s)
        q = quarter_ids(s["sessions"])
        self.directions = {n: direction(s, q, n)[base:].astype(int).tolist()
                           for n in ("weekly", "daily", "90m")}

    def _setup(self, r, offset):
        a, side = INDICES.index(r["index"]), 1 if r["side"] == "LONG" else -1
        path = [self.prices[f][:, a] for f in FIELDS]
        stop = r["grid_stop"] - offset[a]
        done = follow(*path, r["t"], side, stop, int(r["limit"]))
        out = {k: r[k] for k in ("index", "side", "minute", "entry", "stop", "target",
                                 "hit", "stopped", "expected")}
        out["htf"] = int(r["htf"])
        out["cycle"] = NAMES[int(r["cycle"])]
        out["id"] = f"{r['minute']}-{r['index']}-{r['side']}-{out['cycle']}"
        out["mark"] = r["mark_open"] - offset[a]
        out["mark_minute"] = int(r["mark_t"]) - self.base
        out["_fill"] = path[0][r["t"]]
        if done:
            risk = (out["_fill"] - stop) * side
            out["_exit"] = {"minute": int(done[0]) - self.base, "result": ("time", "target", "stop")[done[1]],
                            "r": done[2] - cost_ticks(a) * TICK[a] / risk}
            out["_target"] = out["_fill"] + side * TARGET * risk
        return out

    def _ssmts(self, s):
        q, out = quarter_ids(s["sessions"]), []
        for name in CYCLES:
            start, seg = segments(q[name])
            for side, x in (("low", s["low"]), ("high", -s["high"])):
                on, swept = divergence(x, seg, start)
                for k in range(seg[self.base], seg[self.base + M - 1] + 1):
                    b, e = int(start[k]), int(start[k + 1])
                    live = np.flatnonzero(on[b:e])
                    if len(live):
                        broke = [int(np.argmax(swept[b:e, a])) + b - self.base if swept[b:e, a].any()
                                 else None for a in range(3)]
                        out.append({"cycle": name, "side": side, "previous": int(start[k - 1] - self.base),
                                    "start": int(b - self.base), "end": int(e - self.base),
                                    "onset": int(live[0] + b - self.base), "broke": broke})
        return out

    def _opens(self, s):
        out = []
        for name, first, every in TRUE_OPENS:
            out += [{"cycle": name, "minute": m, "until": min(m - first + every, M),
                     "prices": self.prices["open"][self.base + m].tolist()}
                    for m in range(first, M, every)]
        tuesday = self.session - pd.Timedelta(days=self.session.dayofweek - 1)
        if tuesday <= self.session and tuesday in s["sessions"]:
            row = s["sessions"].get_loc(tuesday) * M
            out.append({"cycle": "week", "minute": 0, "until": M,
                        "prices": self.prices["open"][row].tolist()})
        return out

    def next_setup(self, now, cycle):
        """The next setup that is not against the higher cycle's SSMT."""
        return next((x["minute"] for x in self.setups
                     if x["cycle"] == cycle and x["minute"] > now and x["htf"] >= 0), None)

    def bars(self, after, now):
        """Closed bars [minute, NQ ohlc, ES ohlc, YM ohlc]. The previous session is -1380 to -1."""
        m = np.arange(max(after, -M), now)
        x = np.stack([self.prices[f][self.base + m] for f in FIELDS], axis=2).reshape(len(m), 12)
        return [[int(i), *row] for i, row in zip(m, x.round(2).tolist())]

    def view(self, now):
        setups = []
        for x in self.setups:
            if x["minute"] > now:
                continue
            seen = {k: v for k, v in x.items() if k[0] != "_"}
            if now > x["minute"]:  # the entry bar has closed, so the real fill is known
                seen["entry"] = x["_fill"]
                seen["target"] = x.get("_target", x["target"])
                done = x.get("_exit")
                seen["exit"] = done if done and done["minute"] < now else None
                seen["filled"] = done is not None
            setups.append(seen)
        ssmts = []
        for x in self.ssmts:
            if x["onset"] < now:
                broke = [b if b is not None and b < now else None for b in x["broke"]]
                ssmts.append({**x, "broke": broke, "failed": None not in broke})
        answer = None
        if now in self.open_at:
            rows = self.reads.loc[now]
            rows = rows[["index", "side", "entry", "stop", "target", "hit", "stopped", "expected", "htf"]]
            rows = rows.assign(source="any time", htf=rows["htf"].astype(int)).to_dict("records")
            rows += [{**{k: x[k] for k in rows[0] if k != "source"}, "source": f"tCISD {x['cycle']}"}
                     for x in self.setups if x["minute"] == now]
            rows = ranked(pd.DataFrame(rows)).to_dict("records")
            answer = {"rows": rows, "trade": bool(rows[0]["expected"] > MARGIN)}
        return {"now": now, "directions": {n: x[now - 1] for n, x in self.directions.items()}, "answer": answer, "setups": setups, "ssmts": ssmts,
                "opens": [x for x in self.opens if x["minute"] < now]}
