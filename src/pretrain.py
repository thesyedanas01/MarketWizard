"""Train the neural model for one judged year. Meant for a GPU: see notebooks/colab_train.ipynb.

python src/pretrain.py --size full --seed 0 --year 2020 --see concepts --inputs FOLDER --out FOLDER

For every minute, index and side: is the target hit first, the stop, or neither? `--see price` is
the same network without the strategy, so the difference shows what the concepts add.
Trains only on years before the judged one. The last six months of those are not trained on;
they decide when to slow down, when to stop, and which epoch to keep. The judged year is never used.
Safe to stop: running the same command again continues from the last finished epoch.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from make_examples import EVENTS
from model import Encoder
from neural_inputs import phase_table
from state import M

YEARS, TARGET_COLUMN = (2020, 2021, 2022, 2023), 1  # columns are 1R, 2R, 3R. 2R is the target used
SIZES = {"small": dict(width=128, layers=4, heads=4, drop=0.1),  # 1.5M weights
         "full": dict(width=192, layers=6, heads=6, drop=0.1)}  # about 5M. Nothing else differs
EPOCHS, BATCH, RATE, DECAY = 60, 8, 1e-3, 0.05  # 60 is only a safety limit
SLOWER, STOP = 2, 6  # epochs without improvement before halving the learning rate, and before stopping


class Data:
    def __init__(self, folder, see):
        folder = Path(folder)
        self.about = json.loads((folder / "about.json").read_text())
        self.x, self.y = np.load(folder / "x.npy", mmap_mode="r"), np.load(folder / "y.npy", mmap_mode="r")
        self.inputs = self.x.shape[-1] if see == "concepts" else self.about["price"]
        self.swap = torch.tensor(self.about["swap"][:self.inputs])
        self.sign = torch.tensor(self.about["sign"][:self.inputs], dtype=torch.float32)
        self.sessions = pd.DatetimeIndex(self.about["sessions"])
        self.phase = phase_table()

    def batch(self, days, device, upside_down=False):
        days = np.sort(days)
        x = torch.from_numpy(np.array(self.x[days][..., :self.inputs])).to(device).float()
        y = torch.from_numpy(np.array(self.y[days])).to(device).long()
        phase = torch.from_numpy(self.phase[np.minimum(self.sessions[days].dayofweek, 4)]).to(device)
        if upside_down:  # longs become shorts, so the model cannot just memorise a rising market
            x = x[..., self.swap.to(device)] * self.sign.to(device)
            y = y.flip(3)
        return x, phase, y


def loss_of(scores, y):
    return F.cross_entropy(scores.float().flatten(0, 4), y.flatten(), ignore_index=-1)


def cast(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def chunks(days, size):
    return [days[i:i + size] for i in range(0, len(days), size)]


def train(model, data, days, check, device, keep, epochs=EPOCHS, size=BATCH, seed=0):
    """Returns the model at its best epoch. `keep` is the checkpoint file."""
    optimizer = torch.optim.AdamW(model.parameters(), RATE, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=SLOWER - 1, threshold=0.0)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    parts = {"model": model, "optimizer": optimizer, "schedule": schedule, "scaler": scaler}
    begin, best, kept, stale, warmup = 0, np.inf, None, 0, len(chunks(days, size))
    if keep.exists():
        saved = torch.load(keep, map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        begin, best, kept, stale = saved["epoch"], saved["best"], saved["kept"], saved["stale"]
        print(f"continuing after epoch {begin}", flush=True)
    for epoch in range(begin, epochs):
        if stale >= STOP:
            print(f"stopped improving: keeping epoch {epoch - stale}", flush=True)
            break
        rng, began, total = np.random.default_rng(1000 * seed + epoch), time.time(), []
        torch.manual_seed(1000 * seed + epoch)
        model.train()
        for step, some in enumerate(chunks(rng.permutation(days), size)):
            if epoch == 0:  # start gently
                optimizer.param_groups[0]["lr"] = RATE * (step + 1) / warmup
            x, phase, y = data.batch(some, device, upside_down=rng.random() < 0.5)
            with cast(device):
                scores = model(x, phase)
            loss = loss_of(scores, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total.append(loss.item())
        checked = check_loss(model, data, check, device, size)
        print(f"epoch {epoch + 1}: train {np.mean(total):.4f}  check {checked:.4f}  "
              f"{time.time() - began:.0f}s", flush=True)
        schedule.step(checked)
        stale += 1
        if checked < best:
            stale, best, kept = 0, checked, {k: v.detach().clone() for k, v in model.state_dict().items()}
        state = {name: part.state_dict() for name, part in parts.items()}
        torch.save({**state, "epoch": epoch + 1, "best": best, "kept": kept, "stale": stale}, keep.with_suffix(".tmp"))
        keep.with_suffix(".tmp").replace(keep)  # a crash while saving cannot ruin the last good file
    model.load_state_dict(kept)
    return model


@torch.no_grad()
def check_loss(model, data, days, device, size):
    model.eval()
    total = []
    for some in chunks(days, size):
        x, phase, y = data.batch(some, device)
        with cast(device):
            scores = model(x, phase)
        total.append(loss_of(scores, y).item())
    return float(np.mean(total))


@torch.no_grad()
def answer(model, data, rows, device):
    """Probabilities (neither, target, stop) at 2R for the any-time rows gradient boosting was judged on."""
    model.eval()
    place = {d: i for i, d in enumerate(data.about["grid_day"])}
    day, p = (rows["t"] // M).to_numpy(), np.zeros((len(rows), 3), np.float32)
    for d in np.unique(day):
        x, phase, _ = data.batch(np.array([place[d]]), device)
        with cast(device):
            scores = model(x, phase)
        out = scores[0, :, :, :, TARGET_COLUMN].float().softmax(-1).cpu().numpy()
        m = day == d
        p[m] = out[rows["index"][m], rows["t"][m] % M - 1, (rows["side"][m] < 0).astype(int)]
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True, choices=YEARS)
    parser.add_argument("--see", choices=("concepts", "price"), required=True)
    parser.add_argument("--size", choices=SIZES, default="full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device, out = torch.device("cuda" if torch.cuda.is_available() else "cpu"), Path(args.out)
    if device.type == "cpu":
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    name, settings = f"{args.see}_{args.year}_seed{args.seed}", SIZES[args.size]
    data = Data(args.inputs, args.see)
    cut = pd.Timestamp(args.year - 1, 7, 1)
    days = np.flatnonzero(data.sessions < cut)
    check = np.flatnonzero((data.sessions >= cut) & (data.sessions.year < args.year))
    model = Encoder(data.inputs, data.phase.shape[-1], **settings).to(device)
    print(f"{args.see}, judged on {args.year}, seed {args.seed}: {sum(p.numel() for p in model.parameters()):,} weights, "
          f"{data.inputs} channels, {len(days)} training sessions, {len(check)} to pick the epoch", flush=True)
    model = train(model, data, days, check, device, out / f"{name}_checkpoint.pt", seed=args.seed)
    torch.save({"weights": model.state_dict(), "settings": settings, "names": data.about["names"][:data.inputs]},
               out / f"{name}.pt")
    rows = pd.read_parquet(EVENTS / "read_predictions.parquet")
    rows = rows[rows["session"].dt.year == args.year].reset_index(drop=True)
    done = rows[["t", "index", "side"]].copy()
    done[["p0", "p1", "p2"]] = answer(model, data, rows, device)
    done.to_parquet(out / f"{name}.parquet", index=False)
    (out / f"{name}_checkpoint.pt").unlink()  # finished, so the large resume file can go
    print("saved", flush=True)


if __name__ == "__main__":
    main()
