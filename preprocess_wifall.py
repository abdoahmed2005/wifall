#!/usr/bin/env python3
"""WiFall CSV -> binary fall-detection arrays for KNN-MMD (target domain: ID0).

Usage:
  python preprocess_wifall.py --data-root data/WiFall/WiFall/WiFall

Fixes compared with the earlier notebook:
  * Complex layout follows the dataset card: (a[2i], a[2i+1]).
  * Lost packets are found from local_timestamp. `seq` is only a row number,
    so it never shows a gap.
  * Lost packets are linearly interpolated (--fill zero keeps zeros + mask).
  * ID2 has 20x more recordings than others; by default it is subsampled.
  * No global z-score: the model normalizes each window over time.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

ACTIONS = ["fall", "jump", "sit", "stand", "walk"]
TARGET = "ID0"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True, help="folder holding ID0..ID9")
    p.add_argument("--out", type=Path, default=Path("processed_fixed"))
    p.add_argument("--layout", choices=["interleaved", "author"], default="interleaved")
    p.add_argument("--fill", choices=["linear", "zero"], default="linear")
    p.add_argument("--id2", choices=["balance", "all", "exclude"], default="balance")
    p.add_argument("--protocol", choices=["heldout", "paper"], default="heldout",
                   help="heldout: test recordings never used for adaptation. "
                        "paper: adapt on and test on all non-support windows")
    p.add_argument("--adapt-per-class", type=int, default=5, help="recordings (heldout only)")
    p.add_argument("--packet-gap", type=float, default=10000.0, help="local_timestamp units")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def amplitude(cell, layout):
    v = np.asarray(ast.literal_eval(cell), dtype=np.float64)
    if v.shape != (104,):
        raise ValueError(f"expected 104 CSI values, got {v.shape}")
    if layout == "interleaved":
        a, b = v[0::2], v[1::2]
    else:  # indexing used by the official process1.py
        i = np.arange(52)
        a, b = v[2 * i], v[2 * i - 1]
    return np.hypot(a, b).astype(np.float32)


def make_window(slots, amps, fill):
    """slots: positions (0..99) of the received packets; amps: [n, 52]."""
    x = np.zeros((100, 52), np.float32)
    mask = np.zeros(100, np.float32)
    x[slots] = amps
    mask[slots] = 1
    if fill == "linear":
        grid = np.arange(100)
        for c in range(52):
            # np.interp also repeats the edge values over leading/trailing padding
            x[:, c] = np.interp(grid, slots, amps[:, c])
        mask[:] = 1
    return x, mask


def read_recording(path, layout, fill, gap):
    df = pd.read_csv(path, usecols=["timestamp", "local_timestamp", "data"]).dropna()
    t = pd.to_datetime(df["timestamp"])
    seconds = (t - t.iloc[0]).dt.total_seconds().to_numpy()
    local = df["local_timestamp"].to_numpy(dtype=np.float64)
    amps = np.stack([amplitude(c, layout) for c in df["data"]])

    windows, slots, idx = [], [], []
    start, pos = seconds[0], 0

    def flush():
        keep = [(s, i) for s, i in zip(slots, idx) if s < 100]
        if keep:
            s, i = map(list, zip(*keep))
            windows.append(make_window(s, amps[i], fill))

    for k in range(len(df)):
        if idx and seconds[k] - start > 1.0:
            flush()
            slots, idx, start, pos = [], [], seconds[k], 0
        elif idx:
            lost = max(0, int(round((local[k] - local[k - 1] - gap) / gap)))
            pos += 1 + lost
        slots.append(pos)
        idx.append(k)
    flush()
    return windows


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    files = {}  # (participant, action) -> list of csv paths
    for n in range(10):
        pid = f"ID{n}"
        folder = args.data_root / pid
        if not folder.is_dir():
            raise SystemExit(f"Missing folder: {folder}")
        for sub in sorted(folder.iterdir()):
            if sub.is_dir() and sub.name.lower() in ACTIONS:
                files[pid, sub.name.lower()] = sorted(sub.glob("*.csv"))
        for a in ACTIONS:
            if not files.get((pid, a)):
                raise SystemExit(f"No CSV files for {pid}/{a}")

    if args.id2 == "exclude":
        files = {k: v for k, v in files.items() if k[0] != "ID2"}
    elif args.id2 == "balance":
        for a in ACTIONS:
            paths = files["ID2", a]
            n = 16 if a == "fall" else 4  # same count as every other participant
            chosen = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
            files["ID2", a] = [paths[i] for i in sorted(chosen)]

    records = []
    for (pid, action), paths in files.items():
        for path in paths:
            records.append({
                "pid": pid, "y": int(action == "fall"),
                "rid": f"{pid}/{action}/{path.name}",
                "windows": read_recording(path, args.layout, args.fill, args.packet_gap),
            })

    def rows(recs):
        return [(w, m, r["y"], r["rid"]) for r in recs for w, m in r["windows"]]

    source = rows([r for r in records if r["pid"] != TARGET])
    support, adapt, test = [], [], []
    for label in (0, 1):
        ids = [r for r in records if r["pid"] == TARGET and r["y"] == label]
        ids = [ids[i] for i in rng.permutation(len(ids))]
        first = rows(ids[:1])
        support.append(first[int(rng.integers(len(first)))])  # one shot per class
        if args.protocol == "heldout":
            k = args.adapt_per_class
            if len(ids) <= 1 + k:
                raise SystemExit("--adapt-per-class leaves no test recordings")
            adapt += rows(ids[1:1 + k])
            test += rows(ids[1 + k:])
        else:
            used = support[-1]
            rest = [r for r in rows(ids) if r[0] is not used[0]]
            adapt += rest
            test += rest

    args.out.mkdir(parents=True, exist_ok=True)

    def save(name, data, labels):
        out = {"x": np.stack([d[0] for d in data]),
               "mask": np.stack([d[1] for d in data]),
               "recording_id": np.array([d[3] for d in data])}
        if labels:
            out["y"] = np.array([d[2] for d in data], np.int64)
        np.savez_compressed(args.out / f"{name}.npz", **out)

    save("source", source, True)
    save("support", support, True)
    save("adaptation", adapt, False)
    save("test", test, False)
    # Kept apart; train_knn_mmd.py opens these only after training has finished.
    np.savez(args.out / "test_labels.npz", y=np.array([d[2] for d in test]))
    np.savez(args.out / "adaptation_labels.npz", y=np.array([d[2] for d in adapt]))

    summary = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    for name, data in [("source", source), ("support", support),
                       ("adaptation", adapt), ("test", test)]:
        y = [d[2] for d in data]
        summary[name] = {"non_fall": y.count(0), "fall": y.count(1)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
