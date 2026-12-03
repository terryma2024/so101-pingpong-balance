"""Score conditional 450 ms forecasts on real wrist recordings with whole-clip splits."""

import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
from current_motion_fit import TRAIN, recordings

RULES = tuple(product((1, 3, 9, 36), (0.24, 0.5, 1.0), (0.25, 0.5, 1.0)))


def forecasts(t, observed, paths, support_until, i):
    # Re-anchor each simulation at the last real frame and use only earlier
    # exposures to estimate velocity and choose compatible latent models.
    history = (t >= t[i] - 0.24) & (t <= t[i])
    future = (t > t[i]) & (t <= t[i] + 0.45)
    centered = t[history] - t[history].mean()
    slope_weights = centered / (centered @ centered)
    dt = (t[future] - t[i])[:, None]
    linear = dt * (slope_weights @ observed[history])
    actual = observed[future] - observed[i]
    sim_delta = paths[:, future] - paths[:, i, None, :]
    sim_velocity = np.einsum("t,mtd->md", slope_weights, paths[:, history])
    residual = sim_delta - dt * sim_velocity[:, None, :]

    def score(prediction, supported):
        squared_error = np.sum((prediction - actual) ** 2, axis=-1)
        return {
            "mse": float(np.mean(np.where(supported, squared_error, 120**2))),
            "predicted_moved": bool(np.max(np.linalg.norm(prediction, axis=1)) >= 3),
            "future_moved": bool(np.max(np.linalg.norm(actual, axis=1)) >= 3),
        }

    scores = {
        "hold": score(np.zeros_like(actual), True),
        "velocity": score(linear, True),
    }
    # A camera-only braking forecast tests whether simple rolling deceleration
    # explains the gain attributed to the simulated change in velocity.
    speed = np.linalg.norm(slope_weights @ observed[history])
    direction = (slope_weights @ observed[history]) / max(speed, 1e-12)
    for deceleration in (10, 30, 60, 120):
        moving_time = np.minimum(dt, speed / deceleration)
        distance = speed * moving_time - 0.5 * deceleration * moving_time**2
        scores[f"drag/{deceleration}"] = score(distance * direction, True)
    for window in (0.24, 0.5, 1.0):
        prefix = (t >= t[i] - window) & (t <= t[i])
        errors = np.linalg.norm(paths[:, prefix] - observed[prefix], axis=2)
        costs = np.mean(np.minimum(errors, 120) ** 2, axis=1)
        available = np.flatnonzero(support_until >= t[i])
        order = available[np.argsort(costs[available])]
        for count in (1, 3, 9, 36):
            selected = order[:count]
            support = t[None, future] <= support_until[selected, None]
            bend = (residual[selected] * support[:, :, None]).sum(axis=0) / np.maximum(
                1, support.sum(axis=0)
            )[:, None]
            valid = (len(selected) > 0) & (support.sum(axis=0) >= len(selected) / 2)
            for gain in (0.25, 0.5, 1.0):
                scores[f"{count}/{window}/{gain}"] = score(linear + gain * bend, valid)
    return scores


def evaluate(trajectories):
    by_name = {}
    for name, clip in recordings().items():
        rows = [r for r in trajectories if r["name"] == name and r["driven"]]
        settings = {(r["model"], r["gain"]) for r in rows}
        if len(rows) != 36 or len(settings) != 36:
            raise ValueError(f"expected 36 distinct onset-bank trajectories for {name}")
        t = np.array(clip["camera_s"])
        observed = np.array(clip["camera_mm"])
        paths = np.array([r["predicted_xy_mm"] for r in rows])
        ends = np.array([r["last_supported_s"] for r in rows])
        by_name[name] = [
            forecasts(t, observed, paths, ends, np.flatnonzero(t <= cut)[-1])
            for cut in (0, 0.25, 0.5, 0.75, 1.0)
        ]

    def summary(selection):
        mse_by_clip, events = [], []
        for name, method in selection.items():
            windows = [scores[method] for scores in by_name[name]]
            mse_by_clip.append(np.sqrt(np.mean([r["mse"] for r in windows])))
            events.extend(windows)
        return {
            "mean_clip_rmse_mm": float(np.mean(mse_by_clip)),
            "windows": len(events),
            "correct_motion": sum(
                r["predicted_moved"] == r["future_moved"] for r in events
            ),
        }

    def choose(names, *, camera_only=False):
        methods = ["velocity"] + [f"{k}/{w}/{g}" for k, w, g in RULES]
        if camera_only:
            methods = ["velocity"] + [f"drag/{d}" for d in (10, 30, 60, 120)]
        return min(
            methods, key=lambda m: summary(dict.fromkeys(names, m))["mean_clip_rmse_mm"]
        )

    def compare(selected):
        return {
            "hybrid": summary(selected),
            **{m: summary(dict.fromkeys(selected, m)) for m in ("hold", "velocity")},
        }

    trained = choose(TRAIN)
    held = dict.fromkeys(sorted(by_name.keys() - set(TRAIN)), trained)
    loo = {name: choose(by_name.keys() - {name}) for name in by_name}
    camera_rule = choose(TRAIN, camera_only=True)
    camera_loo = {
        name: choose(by_name.keys() - {name}, camera_only=True) for name in by_name
    }
    return {
        "fit": trained,
        "camera_rule": camera_rule,
        "camera_held": summary(dict.fromkeys(held, camera_rule)),
        "camera_loo": summary(camera_loo),
        "held": compare(held),
        "leave_one_out": compare(loo),
        "selected_by_clip": loo,
        "scores": by_name,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.trajectories) as f:
        report = evaluate(json.load(f))
    args.output.write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0)
    )
