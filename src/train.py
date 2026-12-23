"""Gradient boosting, trained on the past and judged on the next year.

python src/train.py setups      or  read
Settings were fixed before the first run and have not been tuned.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from make_examples import EVENTS
from state import ROOT

MODELS = ROOT / "models"
YEARS = (2020, 2021, 2022, 2023)  # development years. 2024 on is locked
TARGET = 2  # R. The guide's minimum target
SETTINGS = dict(learning_rate=0.06, max_iter=100, max_leaf_nodes=15, min_samples_leaf=500,
                l2_regularization=10.0, early_stopping=False, random_state=0)


def fit(X, meta, columns):
    """Classes: 0 neither, 1 target, 2 stop."""
    model = HistGradientBoostingClassifier(**SETTINGS).fit(X[:, columns], meta[f"code_{TARGET}R"])
    neither = meta.loc[meta[f"code_{TARGET}R"] == 0, f"result_{TARGET}R"].mean()
    return {"model": model, "columns": columns, "neither": float(neither)}


def predict(bundle, X, cost):
    p = bundle["model"].predict_proba(X[:, bundle["columns"]]).astype(np.float32)
    expected = p[:, 1] * TARGET - p[:, 2] + p[:, 0] * bundle["neither"] - np.asarray(cost)
    return p, expected


def main(table):
    MODELS.mkdir(exist_ok=True)
    X = np.load(EVENTS / f"{table}_X.npy", mmap_mode="r")
    meta = pd.read_parquet(EVENTS / f"{table}.parquet")
    if table == "setups":  # the trader ignores setups against the parent cycle's SSMT
        keep = (meta["htf"] >= 0).to_numpy()
        X, meta = X[keep], meta[keep].reset_index(drop=True)
    info = pd.read_csv(EVENTS / f"{table}_features.csv")
    year = meta["session"].dt.year.to_numpy()  # rows are in time order
    variants = {"full": np.arange(len(info)), "price": np.flatnonzero(info["group"] == "price")}
    if table == "setups":  # the price-only rival still knows the trade's shape and costs
        shape = info["name"].isin(["risk_units", "cost", "limit"])
        variants["price"] = np.flatnonzero((info["group"] == "price") | shape)
    parts = []
    for y in YEARS:
        past, now = year < y, year == y
        n = past.sum()
        out = meta[now].copy()
        base = meta.loc[past, f"code_{TARGET}R"].value_counts(normalize=True)
        for k in range(3):
            out[f"p{k}_base"] = base[k]
        for name, columns in variants.items():
            bundle = fit(X[:n], meta[past], columns)
            p, expected = predict(bundle, X[n:n + now.sum()], out["cost"])
            for k in range(3):
                out[f"p{k}_{name}"] = p[:, k]
            out[f"expected_{name}"] = expected
            if name == "full":
                joblib.dump(bundle, MODELS / f"{table}_{y}.joblib")
        parts.append(out)
        print(table, y, "trained on", n, "judged on", int(now.sum()), flush=True)
    pd.concat(parts).to_parquet(EVENTS / f"{table}_predictions.parquet", index=False)
    joblib.dump(fit(X, meta, variants["full"]), MODELS / f"{table}_final.joblib")
    print(table, "final model trained on 2017-2023")


if __name__ == "__main__":
    main(sys.argv[1])
