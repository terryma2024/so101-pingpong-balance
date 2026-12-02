"""Fit a separate empty-tray pitch response for sensitivity to measured return errors."""

import itertools
import json

import numpy as np
from qualify_wrists import DATA, step


def traces():
    for name in (
        "nov30-middle-visual-empty",
        "nov30-countergrade-empty",
        "nov30-pitch-travel-empty",
    ):
        with np.load(DATA / (name + ".npz")) as z:
            if "sequence" in z:
                for s in np.unique(z["sequence"]):
                    k = z["sequence"] == s
                    yield (
                        name,
                        str(s),
                        z["t"][k],
                        z["pitch_goal"][k],
                        z["pitch_present"][k],
                    )
            else:
                for k in z.files:
                    if k.endswith("_encoder"):
                        p = k[:-8]
                        yield name, p, z[p + "_t"], z[p + "_goal"][:, 1], z[k][:, 1]


def losses(t, goal, actual, grid):
    pos = plateau = np.full(grid.shape[1], actual[0], dtype=float)
    mse = np.zeros_like(pos)
    for j in range(1, len(t)):
        pos, plateau = step(pos, plateau, goal[j], t[j] - t[j - 1], grid)
        mse += (pos - actual[j]) ** 2
    return mse / (len(t) - 1), np.abs(pos - actual[-1])


def fit():
    original = np.asarray(
        json.loads((DATA / "servo-brake-transfer.json").read_bytes())["pitch"][
            "parameter"
        ]
    )
    grid = np.asarray(
        list(
            itertools.product(
                (2, 3, 4, 5),
                (28, 30, 32, 34),
                (0, 1, 2),
                (25, 27, 29, 31),
                (0.4, 0.65, 0.85),
            )
        )
    ).T
    grid = grid[:, (grid[0] > grid[2]) & (grid[1] > grid[3])]
    subsets, metrics = {}, []
    for name, s, t, g, y in traces():
        mse, end = losses(t, g, y, grid)
        train = name == "nov30-middle-visual-empty" or (
            name == "nov30-pitch-travel-empty" and s in ("1", "3", "5")
        )
        metrics.append((name, s, train, mse, end))
        if train:
            subsets.setdefault(name, []).append(mse + end**2)
    best = int(
        np.argmin(np.mean([np.mean(rows, axis=0) for rows in subsets.values()], axis=0))
    )
    reference = int(np.flatnonzero(np.all(grid == original[:, None], axis=0))[0])
    rows = [
        {
            "source": n,
            "sequence": s,
            "fit": fit,
            "rmse_original": float(np.sqrt(m[reference])),
            "rmse_empty": float(np.sqrt(m[best])),
            "end_original": float(e[reference]),
            "end_empty": float(e[best]),
        }
        for n, s, fit, m, e in metrics
    ]
    return {
        "parameters": grid[:, best].tolist(),
        "original": original.tolist(),
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(fit(), indent=2, allow_nan=False))
