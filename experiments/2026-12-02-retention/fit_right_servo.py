"""Fit roll lag and deadband on two archived empty traces, then score two held loaded traces."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from qualify_wrists import step
from rolling_video import DATA, RAW, STUDY
from train_camera_feedback import save


def traces():
    rows = {}
    for n in ("probe", "plateau"):
        with np.load(RAW / "center-countergrade-jU6WLf" / (n + ".npz")) as z:
            rows[n] = [z["t"], z["goal"], z["present"]]
    for n in ("center-early-real", "center-step-real"):
        with np.load(DATA / (n + ".npz")) as z:
            t = z["host_s"] - z["action_start_host_s"]
            keep = (t >= -0.1) & (t <= 1.6)
            rows[n] = [t[keep], z["goal"][keep], z["present"][keep]]
    return rows


def predict(data, params):
    t, g, actual = data
    y = plateau = np.full(params.shape[1], float(actual[0]))
    pred = [np.rint(y)]
    for j in range(1, len(t)):
        y, plateau = step(y, plateau, g[j], t[j] - t[j - 1], params)
        pred.append(np.rint(y))
    return np.stack(pred)


def main(out):
    data = traces()
    params = np.array(
        list(
            itertools.product(
                range(8, 18),
                range(7, 17),
                range(2, 8),
                range(5, 11),
                (0.3, 0.45, 0.6, 0.8, 0.95),
            )
        ),
        dtype=float,
    ).T
    scores = []
    for n in ("probe", "plateau"):
        _t, _g, m = data[n]
        pred = predict(data[n], params)
        scores.append(np.sqrt(np.mean((pred - m[:, None]) ** 2, axis=0)))
    rank = np.max(scores, axis=0) + 0.5 * np.mean(scores, axis=0)
    best = params[:, np.argmin(rank)]
    base = json.loads((STUDY / "wrist-refit.json").read_bytes())["parameters"]["roll"]
    metrics = {}
    for n, tr in data.items():
        p = predict(tr, np.array([best, base]).T)
        metrics[n] = {
            label: {
                "rmse": float(np.sqrt(np.mean((arr - tr[2]) ** 2))),
                "final_error": float(arr[-1] - tr[2][-1]),
                "prediction": arr.tolist(),
            }
            for label, arr in zip(("local", "prior"), p.T, strict=True)
        }
        metrics[n].update(
            time=tr[0].tolist(), observed=tr[2].tolist(), goal=tr[1].tolist()
        )
    save(
        out / "roll-servo.json",
        {
            "local": best.tolist(),
            "prior": base,
            "fit": ["probe", "plateau"],
            "held": ["center-early-real", "center-step-real"],
            "metrics": metrics,
        },
    )
    print(
        best,
        [
            (n, [round(x[k]["rmse"], 2) for k in ("local", "prior")])
            for n, x in metrics.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
