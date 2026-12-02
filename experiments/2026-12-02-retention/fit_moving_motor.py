"""Fit continuous same-direction wrist travel on empty traces, then check loaded returns."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from fit_outline_paths import PREVIOUS
from fit_right_servo import traces
from train_camera_feedback import save

from sim.retention_env import moving_roll_target


def advance(encoder, plateau, goal, dt, pars, follow):
    plate = moving_roll_target(encoder, plateau, goal, pars, follow)
    return encoder + (1 - (1 - pars[4]) ** (dt * 30)) * (plate - encoder), plate


def trace(t, g, y, p, follow):
    enc = plat = np.broadcast_to(float(y[0]), np.shape(p[0]))
    encs = [enc]
    plats = [plat]
    for j in range(1, len(t)):
        enc, plat = advance(enc, plat, g[j], t[j] - t[j - 1], p, follow)
        encs.append(enc)
        plats.append(plat)
    return np.stack(encs), np.stack(plats)


def main(out):
    data = traces()
    p = np.array(
        list(
            itertools.product(
                range(8, 18),
                range(7, 17),
                range(2, 8),
                range(5, 11),
                (0.3, 0.45, 0.6, 0.8, 0.95),
            )
        ),
        float,
    ).T
    orig = json.loads((PREVIOUS / "roll-servo.json").read_bytes())["local"]
    best = None
    for follow in (0.25, 0.75, 1.5, 2.5):
        errors = []
        for n in ("probe", "plateau"):
            t, g, y = data[n]
            enc, _ = trace(t, g, y, p, follow)
            errors.append(np.mean((np.rint(enc) - y[:, None]) ** 2, axis=0) ** 0.5)
        scores = np.max(errors, axis=0) + 0.5 * np.mean(errors, axis=0)
        j = int(np.argmin(scores))
        if best is None or scores[j] < best[0]:
            best = scores[j], p[:, j].tolist(), follow
    params = {"prior": (orig, 1000.0), "following": (best[1], best[2])}
    metrics = {}
    for n, (t, g, y) in data.items():
        metrics[n] = {}
        for label, (pars, f) in params.items():
            enc, plat = trace(t, g, y, np.array(pars), f)
            up = (
                (np.diff(y, prepend=y[0]) > 0) & (t > 0.4)
                if n.startswith("center-")
                else np.ones(len(y), bool)
            )
            metrics[n][label] = {
                "rmse": float(np.mean((np.rint(enc) - y) ** 2) ** 0.5),
                "up_rmse": float(np.mean((np.rint(enc[up]) - y[up]) ** 2) ** 0.5),
                "pred": enc.tolist(),
                "plateau": plat.tolist(),
            }
    save(out / "moving-motor.json", {"models": params, "metrics": metrics})
    print(
        params,
        {n: {l: round(v["rmse"], 2) for l, v in s.items()} for n, s in metrics.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
