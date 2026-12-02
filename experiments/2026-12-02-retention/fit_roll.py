"""Fit wrist breakaway and hysteresis from complete empty-tray calibration sequences."""
import json

import numpy as np
from qualify_wrists import DATA, evaluate, read
from intermediate_roll import parameter_grid, simulate_readback

CALIBRATION = ("nov30-direct-empty", "nov30-direct-extended-empty", "nov30-direct-early-trigger-empty",
               "nov30-short-boost-empty", "nov30-early-return-empty", "nov30-middle-visual-empty")


def fit():
    grid = parameter_grid()
    session_losses = []
    for name in CALIBRATION:
        losses = []
        with np.load(DATA / (name + ".npz")) as z:
            for s in np.unique(z["sequence"]):
                take = z["sequence"] == s
                # Some empty runs restart the clock after the separate setup samples.
                idx = np.flatnonzero(take)
                restart = np.flatnonzero(np.diff(z["t"][idx]) <= 0)
                if len(restart):
                    idx = idx[restart[-1] + 1:]
                take = idx
                y = z["present"][take]
                pred = simulate_readback(z["t"][take], z["goal"][take], y[0], grid)
                err = pred - y[:, None]
                losses.append(np.mean(err**2, axis=0) + (pred.min(0) - y.min())**2 +
                              (pred.max(0) - y.max())**2 + err[-1]**2)
        session_losses.append(np.mean(losses, axis=0))
    loss = np.mean(session_losses, axis=0)
    return grid[:, np.argmin(loss)].tolist()


if __name__ == "__main__":
    parameters = dict(roll=fit(), pitch=read("servo-brake-transfer")["pitch"]["parameter"])
    print(json.dumps(dict(calibration=CALIBRATION, parameters=parameters, evaluation=evaluate(parameters)), indent=2))
