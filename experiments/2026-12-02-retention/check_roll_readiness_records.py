"""Find recorded empty-wrist holds and departures near the trained roll readiness registers."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from train_camera_feedback import save
from train_roll_readiness import TARGETS

from sim.retention_env import DATA


def first_axis(values):
    return values[:, 0] if values.ndim == 2 else values


def main(out):
    holds = []
    departures = []
    for file in sorted(DATA.glob("*empty.npz")):
        with np.load(file) as z:
            if not {"t", "goal"} <= set(z.files) or "pitch-empty" in file.name:
                continue
            goal = first_axis(z["goal"])
            if not set(goal.tolist()).intersection(TARGETS):
                continue
            encoder = first_axis(z["present"] if "present" in z else z["encoder"])
            time = z["t"]
            seq = z["sequence"] if "sequence" in z else np.zeros(len(time), dtype=int)
        for name in np.unique(seq):
            ix = seq == name
            t, g, y = time[ix], goal[ix], encoder[ix]
            for level, ids in groupby(range(len(t)), key=lambda j: g[j]):
                ids = list(ids)
                if level not in TARGETS:
                    continue
                i, j = ids[0], ids[-1]
                span = t[j] - t[i]
                holds.append(
                    {
                        "file": file.stem,
                        "sequence": int(name),
                        "goal": int(level),
                        "samples": len(ids),
                        "span_s": float(span),
                    }
                )
                if (
                    span < 0.10
                    or j + 3 >= len(t)
                    or np.ptp(y[max(i, j - 3) : j + 1]) > 0
                    or y[j] not in (2089, 2090)
                ):
                    continue
                changes = np.diff(g[j : j + 4])
                direction = int(np.sign(changes[0]))
                if not direction or not np.all(
                    (direction * changes > 0) & (direction * changes <= 2)
                ):
                    continue
                end = j + 1
                while (
                    end + 1 < len(t)
                    and t[end + 1] - t[j + 1] <= 0.45
                    and 0 <= direction * (g[end + 1] - g[end]) <= 2
                ):
                    end += 1
                got = np.flatnonzero(direction * (y[j + 1 : end + 1] - y[j]) >= 1)
                departures.append(
                    {
                        "file": file.stem,
                        "sequence": int(name),
                        "goal": int(level),
                        "encoder": int(y[j]),
                        "direction": direction,
                        "observed_s": float(t[end] - t[j + 1]),
                        "first_count_s": float(t[j + 1 + got[0]] - t[j + 1])
                        if len(got)
                        else None,
                    }
                )
    save(out / "rollgap-records.json", {"holds": holds, "departures": departures})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
