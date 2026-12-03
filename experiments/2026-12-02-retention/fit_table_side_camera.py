"""Use known ball diameters and held rim arcs to calibrate the November 27 side-camera reconstructions."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_fan_outline import CENTER, FOCALS, HANDLE, RIM, forward, locate, solve
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def fit(record, focal):
    uv = np.array(record["outline"])
    c = np.array(record["circles"])
    grip = np.array(record["handle_px"])
    use = (np.arange(len(uv)) // 8) % 4 != 0
    even = np.arange(len(c)) % 2 == 0
    seed = 0.92 * (np.median(uv, axis=0) - CENTER)
    origin, _, _ = solve(uv, focal, grip, translation=[*seed, 0.92 * focal])

    def errors(p):
        rim = cKDTree(forward(RIM, p, focal)).query(uv)[0]
        xy, rad = locate(c, p, focal)
        return rim, rad - c[:, 2], xy

    def residual(p):
        rim, ball, _ = errors(p)
        handle = (forward(HANDLE, p, focal)[0] - grip) / 2.5
        return np.r_[rim[use], handle, ball[even] * np.sqrt(sum(use) / sum(even))]

    p = least_squares(
        residual, origin, loss="soft_l1", max_nfev=140, x_scale=[1, 1, 1, 50, 50, 100]
    ).x
    result = {}
    for k, v in [("rim", origin), ("joint", p)]:
        rim, ball, xy = errors(v)
        result[k] = {
            "pose": v.tolist(),
            "xy": xy.tolist(),
            "held_rim_px": float(np.mean(rim[~use] ** 2) ** 0.5),
            "held_ball_px": float(np.mean(ball[~even] ** 2) ** 0.5),
            "all_ball_px": float(np.mean(ball**2) ** 0.5),
            "grip_error_px": float(np.linalg.norm(forward(HANDLE, v, focal)[0] - grip)),
        }
    return result


def main(out):
    obs = json.loads((out / "side-paths.json").read_bytes())
    fits = {k: {f: fit(r, f) for f in FOCALS} for k, r in obs.items()}
    training = ["table-0", "tip-1"]
    scores = {
        f: sum(
            fits[k][f]["joint"]["held_rim_px"] + fits[k][f]["joint"]["held_ball_px"]
            for k in training
        )
        for f in FOCALS
    }
    focal = min(scores, key=scores.get)
    result = {
        "focal": focal,
        "selection_clips": training,
        "focal_scores": scores,
        "fits": fits,
    }
    (out / "side-camera-calibration.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        focal,
        [
            (
                k,
                [
                    (
                        a,
                        round(v["held_rim_px"], 2),
                        round(v["held_ball_px"], 2),
                        round(v["grip_error_px"], 1),
                    )
                    for a, v in data[focal].items()
                ],
            )
            for k, data in fits.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
