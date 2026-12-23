"""Quarterly Theory concepts as exact code. Definitions and choices: STRATEGY.md.

Everything is indexed by bar, and a value at bar b uses only bars up to and including b.
A decision at minute t reads bar t-1, the last closed one.
"""
import numba as nb
import numpy as np
import pandas as pd

from state import M

# cycle: (code, candle length in minutes used to read it, trade time limit in minutes)
CYCLES = {"micro": (0, 1, 90), "90m": (1, 5, 360), "daily": (2, 15, M)}
CONTEXT_TF = {"micro": 1, "90m": 5, "daily": 15, "weekly": 60, "monthly": 240}
PARENT = {"micro": "90m", "90m": "daily", "daily": "weekly"}  # whose SSMT a cycle's trades must respect
READ_PARENT = "daily"  # the any-time read holds for hours, like a 90-minute trade
SSMT_LIFE = 10 * M  # bars an SSMT can keep setting the direction
WARMUP_DAYS = 15  # enough history for weekly levels and average ranges


# ---------------------------------------------------------------- time
def quarter_ids(sessions):
    """Global, increasing id of the quarter (or candle) each bar belongs to."""
    n = len(sessions)
    day = np.repeat(np.arange(n), M)
    minute = np.tile(np.arange(M), n)
    monday = sessions - pd.to_timedelta(sessions.dayofweek, unit="D")
    week = np.unique(monday, return_inverse=True)[1]

    def intraday(length):
        per_day = int(np.ceil(M / length))
        return day * per_day + np.floor(minute / length).astype(np.int64)

    return {"micro": intraday(22.5), "90m": intraday(90), "daily": intraday(360),
            "4h": intraday(240), "weekly": day, "monthly": week[day],
            "day": day, "minute": minute}


def candle_closes(minute, tf):
    """True on the last bar of each candle. Candles restart at 18:00, so a session's last may be short."""
    return ((minute + 1) % tf == 0) | (minute == M - 1)


def segments(q):
    """Start index of every segment, and each bar's segment number."""
    start = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    seg = np.cumsum(np.r_[False, q[1:] != q[:-1]])
    return start, seg


def candles(g, q):
    start, seg = segments(q)
    end = np.r_[start[1:], len(q)] - 1
    o, c = g["open"][start], g["close"][end]
    h = np.maximum.reduceat(g["high"], start, axis=0)
    low = np.minimum.reduceat(g["low"], start, axis=0)
    return {"o": o, "h": h, "l": low, "c": c, "seg": seg, "start": start, "end": end}


def last_closed(cd, values):
    """Per-candle values -> per-bar values of the most recent completed candle."""
    seg = cd["seg"]
    k = seg - 1
    k[cd["end"]] += 1  # on its final bar the candle is complete
    out = np.asarray(values, np.float32)[np.maximum(k, 0)]
    out[k < 0] = np.nan
    return out


@nb.njit(cache=True)
def running_min(x, seg):
    out = x.copy()
    for t in range(1, x.shape[0]):
        if seg[t] == seg[t - 1]:
            for a in range(x.shape[1]):
                if out[t - 1, a] < out[t, a]:
                    out[t, a] = out[t - 1, a]
    return out


@nb.njit(cache=True)
def age_since(flag):
    """Bars since the flag was last true, capped at 5,000."""
    out = np.empty(flag.shape[0], np.float32)
    age = 5000
    for t in range(flag.shape[0]):
        age = 0 if flag[t] else min(age + 1, 5000)
        out[t] = age
    return out


# ---------------------------------------------------------------- SSMT
def divergence(low, seg, start):
    """Bullish side: at least one index is below its previous-quarter low, another is not."""
    previous = np.minimum.reduceat(low, start, axis=0)
    previous = np.vstack([np.full((1, 3), -np.inf, np.float32), previous[:-1]])[seg]
    swept = running_min(low, seg) < previous
    return swept.any(axis=1) & ~swept.all(axis=1), swept


@nb.njit(cache=True)
def _standing(low, seg, on, swept):
    """Bullish side: start bar of the latest SSMT if it still stands, else -1.

    It ends when all three sweep in its own quarter, or when, later on, an index that made
    it trades below the low it made there.
    """
    out = np.full(len(seg), -1)
    since, quarter = -1, -1
    extreme, made = np.zeros(3), np.zeros(3, np.bool_)
    for t in range(len(seg)):
        if since >= 0 and seg[t] != quarter:
            for a in range(3):
                if made[a] and low[t, a] < extreme[a]:
                    since = -1
                    break
        elif since >= 0 and not on[t]:
            since = -1
        if on[t]:
            if since < 0 or seg[t] != quarter:
                since, quarter = t, seg[t]
                extreme[:] = np.inf
            for a in range(3):
                made[a] = swept[t, a]
                extreme[a] = min(extreme[a], low[t, a])
        if since >= 0 and t - since > SSMT_LIFE:
            since = -1
        out[t] = since
    return out


def direction(g, q, name):
    """Per bar, the way a cycle's SSMT points: 1 bullish, -1 bearish, 0 none. The newest one wins."""
    start, seg = segments(q[name])
    since = []
    for x in (np.asarray(g["low"]), -np.asarray(g["high"])):
        since.append(_standing(x, seg, *divergence(x, seg, start)))
    return np.sign(since[0] - since[1]).astype(np.float32)


@nb.njit(cache=True)
def _tcisd(o, h, l, c, q, sign, events, valids):
    """Bullish logic. Bearish is run on negated prices with sign = -1.

    Fills events (entries) and valids (candle, index of every validation, entered or not).
    """
    n, count, validated = len(q), 0, 0
    bounds = [0]
    for t in range(1, n):
        if q[t] != q[t - 1]:
            bounds.append(t)
    bounds.append(n)
    for s in range(1, len(bounds) - 1):
        p, b, e = bounds[s - 1], bounds[s], bounds[s + 1]
        horizon = bounds[min(s + 2, len(bounds) - 1)]
        first = np.full(3, n)
        level = np.empty(3)
        for a in range(3):
            level[a] = l[p:b, a].min()
            for t in range(b, e):
                if l[t, a] < level[a]:
                    first[a] = t
                    break
        for a in range(3):
            i = first[a]
            if i == n:
                continue
            others = max(first[(a + 1) % 3], first[(a + 2) % 3])  # last partner to break
            mark = i
            while mark > 0 and not c[mark, a] < o[mark, a]:
                mark -= 1
            if not c[mark, a] < o[mark, a]:
                continue
            low, j = l[i, a], i  # the candle that made the SSMT may validate it too
            valid = False
            while j < horizon:
                low = min(low, l[j, a])
                if others <= j:
                    break  # all three broke the level: the SSMT failed
                if c[j, a] > o[mark, a]:
                    valid = True
                    break
                j += 1
            if not valid:
                continue
            valids[validated, 0], valids[validated, 1] = j, a
            validated += 1
            for k in range(j + 1, horizon):
                if c[k, a] < c[mark, a] or l[k, a] < low:
                    break  # the setup failed before giving an entry
                if l[k, a] <= o[mark, a] and c[k, a] > o[mark, a]:  # retest with rejection
                    events[count, :] = np.array([
                        float(sign), float(a), float(k), low * sign,
                        float(k - i), float(k - j), abs(c[j, a] - o[j, a]), level[a] - low,
                        o[mark, a] * sign, float(mark)])
                    count += 1
                    break
    return count, validated


def scan_tcisd(g, q):
    """Yield (cycle, side, entries, validations) for the micro, 90-minute and daily cycles."""
    for name, (_, tf, _) in CYCLES.items():
        T = len(q["day"])
        start = np.arange(0, T, tf)
        o = g["open"][start].astype(np.float64)
        h = np.maximum.reduceat(g["high"], start, axis=0).astype(np.float64)
        low = np.minimum.reduceat(g["low"], start, axis=0).astype(np.float64)
        c = g["close"][start + tf - 1].astype(np.float64)
        cq = q[name][start]
        for sign, data in ((1, (o, h, low, c)), (-1, (-o, -low, -h, -c))):
            events = np.empty((len(cq) // 2 * 3 + 10, 10))
            valids = np.empty((len(events), 2), np.int64)
            count, validated = _tcisd(*data, cq, sign, events, valids)
            yield name, sign, events[:count], valids[:validated]


def find_setups(g, q):
    """Every tCISD entry, one row each."""
    frames, trends = [], {name: direction(g, q, PARENT[name]) for name in CYCLES}
    for name, _, events, _ in scan_tcisd(g, q):
        code, tf, limit = CYCLES[name]
        df = pd.DataFrame(events, columns=[
            "side", "index", "candle", "stop", "since_sweep", "since_valid",
            "displacement", "sweep_depth", "mark_open", "mark_t"])
        df["mark_t"] = (df["mark_t"] * tf).astype(int)
        df["t"] = ((df.pop("candle") + 1) * tf).astype(int)  # first minute after the close
        df["since_sweep"] *= tf
        df["since_valid"] *= tf
        df["cycle"], df["limit"] = code, limit
        df["htf"] = trends[name][df["t"] - 1] * df["side"]  # 1 with the parent SSMT, 0 none, -1 against
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.astype({"side": int, "index": int})
    df = df[(df["t"] < len(q["day"])) & (df["t"] % M != 0)]  # not across the daily close
    return df.sort_values(["t", "index", "cycle", "side"], ignore_index=True)


# ---------------------------------------------------------------- gaps
@nb.njit(cache=True)
def _gaps(h, l, sign):
    """Latest bullish gap per index, and SMT fill of the latest gap shared by two or more.

    Bearish is run on negated prices. Columns: top, age, filled share, then the SMT flag.
    """
    n = len(h)
    out = np.full((n, 3, 3), np.nan, np.float32)
    smt = np.zeros(n, np.bool_)
    top, bottom, age, deepest = np.full(3, np.nan), np.zeros(3), np.zeros(3), np.zeros(3)
    shared = np.zeros(3, np.bool_)
    s_top, s_bottom, s_low, s_age = np.zeros(3), np.zeros(3), np.zeros(3), 999
    for k in range(2, n):
        new = l[k] > h[k - 2]
        for a in range(3):
            if new[a]:
                top[a], bottom[a], age[a], deepest[a] = l[k, a], h[k - 2, a], 0, l[k, a]
            elif top[a] == top[a]:
                age[a] += 1
                deepest[a] = min(deepest[a], l[k, a])
                if deepest[a] <= bottom[a]:
                    top[a] = np.nan  # fully filled: gone
            if top[a] == top[a]:
                out[k, a, 0] = top[a] * sign
                out[k, a, 1] = age[a]
                out[k, a, 2] = (top[a] - deepest[a]) / (top[a] - bottom[a])
        if new.sum() >= 2:
            shared[:] = new
            s_top[:], s_bottom[:], s_low[:], s_age = l[k], h[k - 2], l[k], 0
        elif s_age < 24:
            s_age += 1
            lowest, highest = 9, -1
            for a in range(3):
                if shared[a]:
                    s_low[a] = min(s_low[a], l[k, a])
                    fill = (s_top[a] - s_low[a]) / (s_top[a] - s_bottom[a])
                    stage = 0 if fill <= 0 else 1 if fill < 0.5 else 2 if fill < 1 else 3
                    lowest, highest = min(lowest, stage), max(highest, stage)
            smt[k] = highest > lowest
    return out, smt


def psp(cd):
    """Three-candle swing whose middle candle closed up on one index and down on another."""
    o, h, l, c = cd["o"], cd["h"], cd["l"], cd["c"]
    mixed = (c > o).any(axis=1) & (c < o).any(axis=1)
    low = np.zeros(len(c), bool)
    high = np.zeros(len(c), bool)
    low[2:] = ((l[1:-1] < l[:-2]) & (l[1:-1] < l[2:])).any(axis=1) & mixed[1:-1]
    high[2:] = ((h[1:-1] > h[:-2]) & (h[1:-1] > h[2:])).any(axis=1) & mixed[1:-1]
    return low, high  # flagged on candle 3, when the swing is known


def signature(cd):
    """Candle closure against the previous candle: direction, and 1 continuation / 2 reversal."""
    h, l, c = cd["h"], cd["l"], cd["c"]
    side, kind = np.zeros_like(c), np.zeros_like(c)
    ph, pl = h[:-1], l[:-1]
    up, down = c[1:] > ph, c[1:] < pl
    rev_up = (l[1:] < pl) & (h[1:] <= ph) & ~down
    rev_down = (h[1:] > ph) & (l[1:] >= pl) & ~up
    side[1:] = up * 1.0 + rev_up - down - rev_down
    kind[1:] = np.where(up | down, 1, np.where(rev_up | rev_down, 2, 0))
    return side, kind


# ---------------------------------------------------------------- features
def context(g, q):
    """Yield (name, group, kind, values).

    kind  signed: multiplied by the trade side
          position: 0-1 place in a range, mirrored for shorts
          pair: (value for longs, value for shorts)
          plain: same for both
    """
    o, h, l, c = (np.asarray(g[f]) for f in ("open", "high", "low", "close"))
    T = len(c)
    minute, day = q["minute"], q["day"]
    dow = g["sessions"].dayofweek.to_numpy()
    kernel = pd.DataFrame(h - l).rolling(60, min_periods=30).mean().to_numpy(np.float32)
    unit = np.maximum(kernel, 1e-6)
    neg_h = -h

    # --- price only: the comparison model gets just this group
    dc = candles(g, day)
    day_range = pd.DataFrame(dc["h"] - dc["l"]).rolling(10, min_periods=5).mean()
    atr = last_closed(dc, day_range)
    yield "volatility", "price", "plain", unit / atr
    for n in (5, 15, 60, 240):
        r = np.full_like(c, np.nan)
        r[n:] = (c[n:] - c[:-n]) / unit[n:]
        yield f"return_{n}", "price", "signed", r
        yield f"relative_{n}", "price", "signed", r - r.mean(axis=1, keepdims=True)
        del r
    volume = pd.DataFrame(np.asarray(g["volume"]))
    yield "volume", "price", "plain", (
        volume.rolling(15).mean() / (volume.rolling(1380, min_periods=200).mean() + 1)
    ).to_numpy(np.float32)
    lo, hi = running_min(l, day), -running_min(neg_h, day)
    yield "range_today", "price", "plain", (hi - lo) / atr
    yield "place_today", "price", "position", (c - lo) / np.maximum(hi - lo, 1e-6)
    yield "minute", "price", "plain", minute.astype(np.float32)
    yield "weekday", "price", "plain", dow[day].astype(np.float32)

    # --- quarters
    q_day, q_90, q_micro = minute // 360, (minute % 360) // 90, ((minute % 90) / 22.5).astype(int)
    week_q = dow[day]
    yield "quarter_day", "qt", "plain", q_day.astype(np.float32)
    yield "quarter_90", "qt", "plain", q_90.astype(np.float32)
    yield "quarter_micro", "qt", "plain", q_micro.astype(np.float32)
    yield "minute_in_90", "qt", "plain", (minute % 90).astype(np.float32)
    aligned = (q_90 == q_day).astype(np.float32) + (week_q == q_day) + (q_micro == q_day)
    yield "quarters_aligned", "qt", "plain", aligned

    # --- true opens: the open of quarter 2 of each cycle
    opens = {}
    for name, offset, length in (("day", 360, M), ("90m", 90, 360), ("micro", 23, 90)):
        begin = np.arange(T) - minute + minute // length * length + offset
        value = np.full_like(c, np.nan)
        ok = begin <= np.arange(T)
        value[ok] = o[begin[ok]]
        opens[name] = value
    tuesday = np.full((len(dow), 3), np.nan, np.float32)
    current, monday_week = np.full(3, np.nan), None
    for d in range(len(dow)):
        week = q["monthly"][d * M]
        if week != monday_week:
            current, monday_week = np.full(3, np.nan), week
        if dow[d] == 1:
            current = o[d * M]
        tuesday[d] = current
    opens["week"] = tuesday[day]
    for name, value in opens.items():
        yield f"true_open_{name}", "qt", "signed", (c - value) / unit
    below = (c < opens["day"]) & (c < opens["90m"]) & (opens["90m"] < opens["day"])
    above = (c > opens["day"]) & (c > opens["90m"]) & (opens["90m"] > opens["day"])
    yield "stacked_opens", "qt", "pair", (below, above)
    start90, seg90 = segments(q["90m"])
    yield "revolving_open", "qt", "signed", (c - o[start90][seg90]) / unit

    # --- SSMT on five cycles, wick and hidden (body), current and previous quarter
    total = np.zeros(T, np.float32)
    for name, tf in CONTEXT_TF.items():
        start, seg = segments(q[name])
        end = np.r_[start[1:], T] - 1
        bull, swept_low = divergence(l, seg, start)
        bear, swept_high = divergence(neg_h, seg, start)
        yield f"ssmt_{name}", "qt", "pair", (bull, bear)
        yield f"ssmt_{name}_against", "qt", "pair", (bear, bull)
        yield f"swept_{name}", "qt", "pair", (swept_low, swept_high)
        yield f"swept_{name}_against", "qt", "pair", (swept_high, swept_low)
        last_bull = np.r_[False, bull[end][:-1]][seg]
        last_bear = np.r_[False, bear[end][:-1]][seg]
        yield f"ssmt_{name}_last", "qt", "signed", last_bull.astype(np.float32) - last_bear
        if name in CYCLES:
            onset_bull = bull & ~np.r_[False, bull[:-1]]
            onset_bear = bear & ~np.r_[False, bear[:-1]]
            a, b = age_since(onset_bull), age_since(onset_bear)
            yield f"ssmt_{name}_age", "qt", "pair", (a, b)
            yield f"ssmt_{name}_age_against", "qt", "pair", (b, a)
            total += onset_bull.astype(np.float32) + onset_bear
        closes = candle_closes(minute, tf)
        body = np.where(closes[:, None], c, np.inf).astype(np.float32)
        hidden_bull = divergence(body, seg, start)[0] & ~bull
        body = np.where(closes[:, None], -c, np.inf).astype(np.float32)
        hidden_bear = divergence(body, seg, start)[0] & ~bear
        yield f"hidden_{name}", "qt", "signed", hidden_bull.astype(np.float32) - hidden_bear
    for name in ("90m", "daily", "weekly"):
        yield f"direction_{name}", "qt", "signed", direction(g, q, name)
    # many cracks in both directions in a short time means consolidation
    yield "ssmt_count_90min", "qt", "plain", (
        pd.Series(total).rolling(90, min_periods=1).sum().to_numpy(np.float32))

    # --- draws on liquidity, premium/discount, closure signatures
    for name in ("90m", "4h", "daily", "weekly", "monthly"):
        cd = candles(g, q[name])
        ph, pl = last_closed(cd, cd["h"]), last_closed(cd, cd["l"])
        up, down = (ph - c) / unit, (c - pl) / unit
        yield f"draw_{name}", "qt", "pair", (up, down)
        yield f"draw_{name}_against", "qt", "pair", (down, up)
        yield f"premium_{name}", "qt", "position", (c - pl) / np.maximum(ph - pl, 1e-6)
        if name in ("4h", "weekly", "monthly"):
            side, kind = signature(cd)
            yield f"closure_{name}", "qt", "signed", last_closed(cd, side)
            yield f"closure_{name}_kind", "qt", "plain", last_closed(cd, kind)
            yield f"closure_{name}_triad", "qt", "signed", last_closed(cd, side.sum(axis=1))
        if name in ("daily", "weekly"):
            low, high = psp(cd)
            yield f"psp_{name}", "qt", "signed", last_closed(cd, low.astype(float) - high)

    # --- PSP and gaps on each trading cycle's own candles: micro 1m, 90-minute 5m, daily 15m
    for _, tf, _ in CYCLES.values():
        cd = candles(g, np.arange(T) // tf)
        low, high = psp(cd)
        a, b = last_closed(cd, age_since(low)), last_closed(cd, age_since(high))
        yield f"psp_{tf}m_age", "qt", "pair", (a, b)
        yield f"psp_{tf}m_age_against", "qt", "pair", (b, a)
        bull_gap, bull_smt = _gaps(cd["h"], cd["l"], 1)
        bear_gap, bear_smt = _gaps(-cd["l"], -cd["h"], -1)
        for i, part in enumerate(("distance", "age", "filled")):
            a, b = last_closed(cd, bull_gap[:, :, i]), last_closed(cd, bear_gap[:, :, i])
            if part == "distance":
                a, b = (c - a) / unit, (b - c) / unit
            yield f"gap_{tf}m_{part}", "qt", "pair", (a, b)
        yield f"smt_fill_{tf}m", "qt", "signed", (
            last_closed(cd, bull_smt.astype(float) - bear_smt))

    # --- defining range: 20:00 to midnight, known from midnight
    span = np.arange(T).reshape(-1, M)[:, 120:360]
    top, bottom = h[span].max(axis=1)[day], l[span].min(axis=1)[day]
    size = np.maximum(top - bottom, 1e-6)
    position = (c - (top + bottom) / 2) / size
    position[minute < 359] = np.nan
    yield "defining_range", "qt", "signed", position


def gather(kind, values, bar, index, side):
    """Pick one feature's values for rows of (bar, index, side)."""
    def pick(x):
        x = np.asarray(x)
        return (x[bar] if x.ndim == 1 else x[bar, index]).astype(np.float32)

    if kind == "pair":
        return np.where(side > 0, pick(values[0]), pick(values[1]))
    x = pick(values)
    if kind == "signed":
        return x * side
    if kind == "position":
        return np.where(side > 0, x, 1 - x)
    return x


def features(g, q, t, index, side):
    """Feature matrix for decisions at minute t. Reads bar t-1 and earlier."""
    bar = np.asarray(t) - 1
    index, side = np.asarray(index), np.asarray(side, np.float32)
    names, groups, columns = ["index"], ["price"], [index.astype(np.float32)]
    for name, group, kind, values in context(g, q):
        names.append(name)
        groups.append(group)
        columns.append(gather(kind, values, bar, index, side))
    return np.column_stack(columns), names, groups


def bar_unit(g):
    """Average 1-minute range of the last hour, per bar."""
    spread = pd.DataFrame(np.asarray(g["high"]) - np.asarray(g["low"]))
    return np.maximum(spread.rolling(60, min_periods=30).mean().to_numpy(np.float32), 1e-6)
