"""Cross-check shot displacement from sphere size and centre against physical tray placements."""

import argparse
import json
from pathlib import Path

import numpy as np
from measure_printed_spin import CENTER, RADIUS, camera
from rolling_video import DATA, DIAGONAL, LIFTED, RIGHT, SIDE
from scipy.optimize import least_squares


def project(q, cal):
    c = (
        np.array(cal["translation"])
        + np.asarray(q) @ np.array(cal["rotation"])[:, :2].T
    )
    denom = c[2] ** 2 - RADIUS**2
    uv = CENTER + cal["f"] * c[:2] * c[2] / denom
    rad = cal["f"] * RADIUS / np.sqrt(denom) * (1 + c[:2] @ c[:2] / denom) ** 0.25
    return np.r_[uv, rad]


def invert(circle, cal, scale):
    return least_squares(
        lambda xy: (project(xy, cal) - circle) / scale, [0, 0], bounds=(-150, 150)
    ).x


def main(out):
    cal = camera()
    points = json.loads((DATA / "silhouette-calibration.json").read_bytes())["points"]
    train = [
        p
        for p in points
        if p["group"] == "20261126-round2" and p["target_cm"] is not None
    ]
    errors = np.stack(
        [project(np.array(p["target_cm"]) * 10, cal) - p["circle"] for p in train]
    )
    scale = np.maximum(np.sqrt(np.mean(errors**2, axis=0)), 1)
    check = []
    for p in points:
        if p["target_cm"] is None:
            continue
        target = 10 * np.array(p["target_cm"])
        pred = invert(p["circle"], cal, scale)
        check.append(
            {
                "name": p["name"],
                "group": p["group"],
                "target": target.tolist(),
                "estimate": pred.tolist(),
                "error_mm": float(np.linalg.norm(pred - target)),
            }
        )
    archive = json.loads((out / "observations.json").read_bytes())
    summaries = {}
    for n in (LIFTED, RIGHT, SIDE, DIAGONAL):
        rows = archive[n]["frames"]
        t = np.array([r["t"] for r in rows])
        xy = np.stack(
            [invert([*r["center_px"], r["radius_px"]], cal, scale) for r in rows]
        )
        old = np.array(
            [r["xy_mm"] if r["xy_mm"] is not None else [np.nan, np.nan] for r in rows]
        )
        good = np.isfinite(old).all(1)
        # A single translation aligns the reconstructions at the last observed exposure
        # before the original launch. Translation does not affect velocity or displacement.
        j = np.flatnonzero((t <= 0) & good)[-1]
        xy += old[j] - xy[j]
        timing = -0.04 if n == LIFTED else 0.0
        velocities = {}
        for k in (3, 4, 5, 6):
            i = np.flatnonzero((t <= timing) & good)[-k:]
            velocities[str(k)] = {
                "old": np.polyfit(t[i] - t[i][-1], old[i], 1)[0].tolist(),
                "new": np.polyfit(t[i] - t[i][-1], xy[i], 1)[0].tolist(),
                "t": t[i].tolist(),
            }
        summaries[n] = {
            "time": t.tolist(),
            "position": xy.tolist(),
            "origin_index": int(j),
            "velocity": velocities,
        }
    (out / "radius-track.json").write_text(
        json.dumps(
            {
                "camera": cal,
                "scale_px": scale.tolist(),
                "static_points": check,
                "tracks": summaries,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
