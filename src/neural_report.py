"""Compare the trained networks with gradient boosting on the same any-time rows.

python src/neural_report.py --out FOLDER      the folder pretrain.py wrote to
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import MARGIN, by_day
from make_examples import EVENTS
from train import TARGET, YEARS

NAMES = {"base": "Guess the average", "gb_price": "Small model, price", "gb_concepts": "Small model, concepts",
         "price": "Neural, price", "concepts": "Neural, concepts"}


def collect(out):
    """Rows of every year both networks have finished. Seeds finished by both are averaged."""
    boosted = pd.read_parquet(EVENTS / "read_predictions.parquet")
    read = pd.read_parquet(EVENTS / "read.parquet", columns=["session", f"code_{TARGET}R", f"result_{TARGET}R"])
    flat = read[read[f"code_{TARGET}R"] == 0]
    boosted = boosted.rename(columns={f"p{k}_{a}": f"p{k}_{b}" for k in range(3)
                                      for a, b in (("price", "gb_price"), ("full", "gb_concepts"))})
    parts = []
    for year in YEARS:
        found = {see: {f.stem.split("_")[-1] for f in Path(out).glob(f"{see}_{year}_seed*.parquet")}
                 for see in ("price", "concepts")}
        seeds = sorted(found["price"] & found["concepts"])
        if not seeds:
            continue
        print(year, "averages", ", ".join(seeds))
        rows = boosted[boosted["session"].dt.year == year].reset_index(drop=True)
        rows["neither"] = flat.loc[flat["session"].dt.year < year, f"result_{TARGET}R"].mean()
        for see in found:
            runs = [pd.read_parquet(Path(out) / f"{see}_{year}_{seed}.parquet") for seed in seeds]
            for p in runs:
                assert (p[["t", "index", "side"]].to_numpy() == rows[["t", "index", "side"]].to_numpy()).all()
            for k in range(3):
                rows[f"p{k}_{see}"] = np.mean([p[f"p{k}"] for p in runs], axis=0)
        parts.append(rows)
    return pd.concat(parts, ignore_index=True) if parts else None


def report(rows):
    rng, loss, table = np.random.default_rng(0), {}, []
    code = rows[f"code_{TARGET}R"].to_numpy()
    net, session = (rows[f"result_{TARGET}R"] - rows["cost"]).to_numpy(), rows["session"]
    for name, title in NAMES.items():
        p = rows[[f"p{k}_{name}" for k in range(3)]].to_numpy()
        loss[name] = -np.log(np.clip(p[np.arange(len(p)), code], 1e-6, 1))
        expected = p[:, 1] * TARGET - p[:, 2] + p[:, 0] * rows["neither"].to_numpy() - rows["cost"].to_numpy()
        take = (expected > MARGIN) & (rows["htf"] >= 0).to_numpy()  # the trader's HTF rule
        text = "too few" if take.sum() < 30 else "{:+.3f} ({:+.3f} to {:+.3f})".format(
            *by_day(net[take], session[take], rng))
        table.append(f"| {title} | {loss[name].mean():.4f} | {take.sum():,} | {text} |")
    lines = [f"# Neural model against the small model, {', '.join(map(str, sorted(session.dt.year.unique())))}", "",
             "Lower log loss is better. Trades are those the model likes that are not against the daily SSMT.", "",
             "| Model | Log loss | Trades | Average R after costs (95% range) |", "|---|---|---|---|", *table, ""]
    for better, than, question in (("concepts", "price", "Do the concepts help the network?"),
                                   ("concepts", "gb_price", "Does the network beat the small model?")):
        mean, low, high = by_day(loss[than] - loss[better], session, rng)
        verdict = "yes" if low > 0 else "no, it is worse" if high < 0 else "cannot tell"
        lines.append(f"- {question} **{verdict}**: log loss gain {mean:+.5f} ({low:+.5f} to {high:+.5f})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    out = parser.parse_args().out
    rows = collect(out)
    if rows is None:
        raise SystemExit("No year has both networks finished yet.")
    text = report(rows)
    (Path(out) / "neural_results.md").write_text(text, encoding="utf-8")
    print(text)
