"""Judge the year-ahead predictions. python src/evaluate.py setups   or   read

Ranges are 95%, from resampling whole sessions, because trades on one day are related.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from make_examples import EVENTS
from state import M, ROOT
from train import TARGET

MARGIN = 0.05  # R. Take a trade only if expected R after costs is above this


def by_day(values, session, rng, draws=1000):
    """Mean and 95% range, resampling sessions."""
    g = pd.DataFrame({"v": np.asarray(values), "s": np.asarray(session)}).groupby("s")["v"]
    total, count = g.sum().to_numpy(), g.size().to_numpy()
    pick = rng.integers(0, len(total), (draws, len(total)))
    means = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return total.sum() / count.sum(), *np.percentile(means, [2.5, 97.5])


def main(table):
    rng = np.random.default_rng(0)
    d = pd.read_parquet(EVENTS / f"{table}_predictions.parquet")
    code = d[f"code_{TARGET}R"].to_numpy()
    net = (d[f"result_{TARGET}R"] - d["cost"]).to_numpy()
    lines = [f"# {table}: judged on 2020-2023, each year unseen by its model", ""]

    def show(name, mask, days=d["session"].nunique()):
        if mask.sum() < 30:
            lines.append(f"| {name} | {mask.sum()} | too few | | |")
            return
        mean, low, high = by_day(net[mask], d["session"][mask], rng)
        per_day = mask.sum() / days
        lines.append(f"| {name} | {mask.sum():,} | {per_day:.2f} | {(code[mask] == 1).mean():.1%} | "
                     f"{mean:+.3f} ({low:+.3f} to {high:+.3f}) |")

    loss = {}
    for name in ("base", "price", "full"):
        p = d[[f"p{k}_{name}" for k in range(3)]].to_numpy()
        loss[name] = -np.log(np.clip(p[np.arange(len(d)), code], 1e-6, 1))
    lines += ["## Prediction quality (log loss, lower is better)", "",
              "| Model | Log loss | Ranking score for target hit (0.5 = guessing) |", "|---|---|---|"]
    for name in loss:
        auc = roc_auc_score(code == 1, d[f"p1_{name}"])
        lines.append(f"| {name} | {loss[name].mean():.4f} | {auc:.3f} |")
    for a, b in (("base", "full"), ("price", "full")):
        mean, low, high = by_day(loss[a] - loss[b], d["session"], rng)
        lines.append(f"\nImprovement of {b} over {a}: {mean:+.5f} ({low:+.5f} to {high:+.5f})")

    lines += ["", "## Results after costs", "",
              "| Rule | Trades | Per session | Target hit | Average R (95% range) |", "|---|---|---|---|---|"]
    everything = np.ones(len(d), bool)
    show("Take everything", everything)
    info = pd.read_csv(EVENTS / f"{table}_features.csv")["name"].tolist()
    if table == "setups":
        X = np.load(EVENTS / "setups_X.npy", mmap_mode="r")
        every = pd.read_parquet(EVENTS / "setups.parquet")
        judged = every["session"].dt.year.isin(d["session"].dt.year.unique())
        X = X[np.flatnonzero(judged & (every["htf"] >= 0))]
        every = every[judged]
        every_net = every[f"result_{TARGET}R"] - every["cost"]
        for text, k in (("with the HTF SSMT", 1), ("no HTF SSMT", 0), ("against the HTF SSMT (ignored)", -1)):
            m = every["htf"] == k
            mean, low, high = by_day(every_net[m], every["session"][m], rng)
            lines.append(f"| tCISD {text} | {m.sum():,} | {m.sum() / d['session'].nunique():.2f} | "
                         f"{(every.loc[m, f'code_{TARGET}R'] == 1).mean():.1%} | "
                         f"{mean:+.3f} ({low:+.3f} to {high:+.3f}) |")
        f = {n: X[:, info.index(n)] for n in ("closure_weekly", "true_open_day", "minute")}
        bias, cheap = f["closure_weekly"] > 0, f["true_open_day"] < 0
        window = (f["minute"] >= 899) & (f["minute"] < 989)  # last closed bar 08:59 to 10:28
        show("Guide: tCISD with daily bias", bias)
        show("Guide: + right side of the true day open", bias & cheap)
        show("Guide: + 9:00-10:30 (Freedom Model)", bias & cheap & window)
    for name in ("price", "full"):
        e = d[f"expected_{name}"].to_numpy()
        show(f"Model ({name}): top 10% by expected R", e >= np.quantile(e, 0.9))
        show(f"Model ({name}): expected R above {MARGIN}", e > MARGIN)
    e = d["expected_full"].to_numpy()
    show(f"Model (full), above {MARGIN}, with the HTF SSMT", (e > MARGIN) & (d["htf"] == 1).to_numpy())
    if table == "read":
        show(f"Model (full), above {MARGIN}, not against it", (e > MARGIN) & (d["htf"] >= 0).to_numpy())
    for y in sorted(d["session"].dt.year.unique()):
        this = (d["session"].dt.year == y).to_numpy()
        show(f"Model (full), above {MARGIN}, {y}", (e > MARGIN) & this, d["session"][this].nunique())

    lines += ["", "## Is the confidence score honest?", "",
              "| Model says target chance | Rows | Actually hit |", "|---|---|---|"]
    p = d["p1_full"].to_numpy()
    edges = [0, .1, .15, .2, .25, .3, .35, .4, .5, 1]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum() >= 50:
            lines.append(f"| {p[m].mean():.1%} | {m.sum():,} | {(code[m] == 1).mean():.1%} |")

    if table == "read":
        side = d.pivot_table(index=["t", "index"], columns="side", values=["p1_full", "result_2R"]).dropna()
        lean = np.where(side[("p1_full", 1)] > side[("p1_full", -1)], 1, -1)
        better = np.sign(side[("result_2R", 1)] - side[("result_2R", -1)])
        decided = (better != 0).to_numpy()
        session = side.index.get_level_values("t").to_numpy()[decided] // M
        right = (lean == better)[decided]
        mean, low, high = by_day(right.astype(float), session, rng)
        lines += ["", f"Long-or-short lean was right {mean:.1%} of the time ({low:.1%} to {high:.1%})."]
    text = "\n".join(lines) + "\n"
    (ROOT / "reports" / f"{table}_results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
