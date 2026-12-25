"""Raw Databento OHLCV-1m CSVs -> one Parquet file each for NQ, ES and YM.

The rules are in DISCOVERY.md, section 3. Run from anywhere:

python src/build_dataset.py            2017 onwards: data/raw -> data/processed
python src/build_dataset.py --early    2010 to 2016: data/raw_2010 -> data/processed/2010
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
EARLY = (ROOT / "data" / "raw_2010", PROCESSED / "2010")

INSTRUMENTS = ("NQ", "ES", "YM")
ROLL_SOURCE = "ES"  # roll dates come from ES and are shared by all three
OUTRIGHT = re.compile(r"^(NQ|ES|YM)[HMUZ]\d{1,2}$")
MONTHS = {"H": 3, "M": 6, "U": 9, "Z": 12}
PRICES = ["open", "high", "low", "close"]
COLUMNS = ["ts_utc", "ts_ny", "session_date", "contract", *PRICES, "volume", "is_roll"]


def third_friday(year, month):
    first = pd.Timestamp(year, month, 1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def resolve_contract(symbol, session_date):
    """'ESH7' + session date -> 'ES-2017-03': first matching expiry on or after it."""
    root, month, digits = symbol[:2], MONTHS[symbol[2]], symbol[3:]
    year = session_date.year
    while year % 10 ** len(digits) != int(digits) or third_friday(year, month) < session_date:
        year += 1
    return f"{root}-{year}-{month:02d}"


def load_instrument(root, raw=RAW):
    """All outright rows for one instrument, with session date and full contract name."""
    frames = []
    for path in sorted(raw.glob("*.ohlcv-1m.*.csv")):
        symbol = path.name.split("ohlcv-1m.")[1].removesuffix(".csv")
        if not OUTRIGHT.match(symbol) or symbol[:2] != root:
            continue
        df = pd.read_csv(
            path, usecols=["ts_event", "instrument_id", *PRICES, "volume", "symbol"]
        )
        if not (df["symbol"] == symbol).all():
            raise ValueError(f"{path.name} contains rows for another symbol")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df["ts_utc"] = pd.to_datetime(df["ts_event"], utc=True, format="ISO8601")
    df["ts_ny"] = df["ts_utc"].dt.tz_convert("America/New_York")
    # Add 6 hours to the wall clock (tz removed), so 18:00 is always midnight, DST or not.
    wall_clock = df["ts_ny"].dt.tz_localize(None)
    df["session_date"] = (wall_clock + pd.Timedelta(hours=6)).dt.normalize()
    # Sunday evening belongs to Monday, even for a bar stamped just before 18:00
    # (2018-08-05 has one at 17:59, which would otherwise form a one-bar Sunday session).
    sunday = df["session_date"].dt.dayofweek == 6
    df.loc[sunday, "session_date"] += pd.Timedelta(days=1)

    keys = df[["symbol", "session_date"]].drop_duplicates()
    keys["contract"] = [resolve_contract(s, d) for s, d in keys.itertuples(index=False)]
    df = df.merge(keys, on=["symbol", "session_date"], how="left", validate="many_to_one")

    # An exchange instrument_id within one symbol must never span two resolved expiries.
    if df.groupby(["symbol", "instrument_id"])["contract"].nunique().max() != 1:
        raise ValueError(f"{root}: contract year resolution splits an instrument_id")
    return df


def choose_contracts(df):
    """One contract per session: the previous session's volume leader, never rolling back."""
    # Contract names sort by expiry, so string comparison orders them correctly.
    volume = df.pivot_table(
        index="session_date", columns="contract", values="volume", aggfunc="sum"
    ).sort_index()
    sessions, leaders = volume.index, volume.idxmax(axis=1)
    rows, current = [], None
    for previous, session in zip(sessions[:-1], sessions[1:]):
        leader = leaders[previous]
        is_roll = current is not None and leader > current
        old = current
        if current is None or is_roll:
            current = leader
        rows.append((session, previous, current[3:], is_roll, old[3:] if is_roll else None))
    return pd.DataFrame(
        rows, columns=["session_date", "prev_session", "expiry", "is_roll", "old_expiry"]
    )


def build(root, df, schedule):
    """Return (continuous rows, roll-context rows) for one instrument."""
    plan = schedule.assign(contract=root + "-" + schedule["expiry"])
    main = df.merge(
        plan[["session_date", "contract", "is_roll"]], on=["session_date", "contract"]
    )
    rolls = plan[plan["is_roll"]]
    context = df.merge(
        rolls[["prev_session", "contract"]].rename(columns={"prev_session": "session_date"}),
        on=["session_date", "contract"],
    )
    context["is_roll"] = False  # these rows precede the roll
    return tuple(
        part.sort_values("ts_utc", ignore_index=True)[COLUMNS] for part in (main, context)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--early", action="store_true", help="2010 to 2016 instead of 2017 onwards")
    early = parser.parse_args().early
    raw, processed = EARLY if early else (RAW, PROCESSED)
    processed.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    schedule = choose_contracts(load_instrument(ROLL_SOURCE, raw))

    rolls = schedule[schedule["is_roll"]].drop(columns="is_roll")
    rolls = rolls.rename(columns={"expiry": "new_expiry"})
    rolls[["session_date", "prev_session", "old_expiry", "new_expiry"]].to_csv(
        REPORTS / ("roll_dates_2010.csv" if early else "roll_dates.csv"), index=False
    )
    print(f"{len(schedule)} sessions, {len(rolls)} rolls")

    for root in INSTRUMENTS:  # one at a time, to fit in memory
        df = load_instrument(root, raw)
        continuous, context = build(root, df, schedule)
        missing = set(schedule["session_date"]) - set(continuous["session_date"])
        extra = set(df["session_date"]) - set(schedule["session_date"])
        continuous.to_parquet(processed / f"{root.lower()}_1m.parquet", index=False)
        context.to_parquet(processed / f"{root.lower()}_roll_context.parquet", index=False)
        print(
            f"{root}: {len(df):,} raw outright rows -> {len(continuous):,} kept, "
            f"{len(context):,} roll-context rows; "
            f"ES sessions with no rows: {sorted(str(d.date()) for d in missing)}; "
            f"sessions dropped: {sorted(str(d.date()) for d in extra)}"
        )


if __name__ == "__main__":
    main()
