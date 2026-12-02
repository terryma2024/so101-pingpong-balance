"""Estimate angular velocity from visible printed features with held-frame pixel checks."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from rolling_video import LIFTED, RIGHT
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

RADIUS = 20.0
CENTER = np.array([320.0, 240.0])
# Frame times inspected for visible print on the near hemisphere. The right push's
# dark gripper remains left of the accepted points and overlaps the logo at other times.
INTERVAL = {LIFTED: (-0.31, 0.55), RIGHT: (0.82, 1.28)}


def camera(fixed_f=None):
    from rolling_video import DATA

    points = json.loads((DATA / "silhouette-calibration.json").read_bytes())["points"]
    valid = [p for p in points if p["target_cm"] is not None]
    train = np.array([p["group"] == "20261126-round2" for p in valid])
    xy = 10 * np.array([p["target_cm"] for p in valid])
    circles = np.array([p["circle"] for p in valid])
    image, radius = circles[:, :2], circles[:, 2]

    def predict(p):
        f = fixed_f or p[6]
        rot = Rotation.from_rotvec(p[:3]).as_matrix()
        centers = xy @ rot[:, :2].T + p[3:6]
        depth = centers[:, 2]
        denom = depth**2 - RADIUS**2
        uv = CENTER + f * centers[:, :2] * depth[:, None] / denom[:, None]
        rad = (
            f
            * RADIUS
            / np.sqrt(denom)
            * (1 + (centers[:, :2] ** 2).sum(1) / denom) ** 0.25
        )
        return np.column_stack([uv, rad])

    obs = np.column_stack([image, radius])

    def residual(p):
        return (predict(p)[train] - obs[train]).ravel()

    f = fixed_f or 530
    depth = np.mean(f * RADIUS / radius)
    trans = [*(np.mean(image - CENTER, axis=0) * depth / f), depth]
    seeds = (
        [0, 0, 0],
        [1.5, 0, 0],
        [-1.5, 0, 0],
        [0, 1.5, 0],
        [0, -1.5, 0],
        [0, 0, 2.8],
    )
    sols = []
    for s in seeds:
        p = [*s, *trans]
        bounds = ([-8] * 3 + [-200, -200, 85], [8] * 3 + [200, 200, 750])
        if not fixed_f:
            p.append(f)
            bounds = (bounds[0] + [280], bounds[1] + [1000])
        sol = least_squares(residual, p, bounds=bounds, loss="soft_l1", f_scale=1.5)
        sols.append(sol)
    p = min(sols, key=lambda s: s.cost).x
    error = predict(p) - obs
    return {
        "f": float(fixed_f or p[6]),
        "rotation": Rotation.from_rotvec(p[:3]).as_matrix().tolist(),
        "translation": p[3:6].tolist(),
        "test_center_rmse_px": float(
            np.sqrt(np.mean(np.sum(error[~train, :2] ** 2, axis=1)))
        ),
        "test_radius_rmse_px": float(np.sqrt(np.mean(error[~train, 2] ** 2))),
        "count": len(xy),
        "test_count": int((~train).sum()),
    }


def sphere_center(r, f, scale=1.0):
    # Invert perspective sphere silhouette using its area-equivalent radius.
    m = (np.array(r["center_px"]) - CENTER) / f
    rad = r["radius_px"] * scale
    z = RADIUS * np.sqrt(1 + (f / rad) ** 2)
    for _ in range(3):
        xy = m * (z * z - RADIUS**2) / z
        minor = rad / (1 + xy @ xy / (z * z - RADIUS**2)) ** 0.25
        z = RADIUS * np.sqrt(1 + (f / minor) ** 2)
    return np.r_[m * (z * z - RADIUS**2) / z, z]


def normal(p, r, f, scale):
    c = sphere_center(r, f, scale)
    ray = np.r_[(p - CENTER) / f, 1.0]
    ray /= np.linalg.norm(ray)
    along = c @ ray
    delta = RADIUS**2 - (c @ c - along**2)
    if delta <= 0:
        return None
    return ((along - np.sqrt(delta)) * ray - c) / RADIUS


def pairs(rows, name, lo, hi, cal, scale, *, include_source_pixel=False):
    result = []
    start, end = INTERVAL[name]
    f = cal["f"]
    for a, b in itertools.pairwise(rows):
        dt = b["t"] - a["t"]
        if (
            a["t"] < max(start, lo)
            or b["t"] > min(end, hi)
            or b["i"] != a["i"] + 1
            or not 0.015 < dt < 0.15
        ):
            continue
        for x, y, u, v in b["pairs"]:
            if name == RIGHT and (
                u < b["center_px"][0] + 2 or v < b["center_px"][1] + 1
            ):
                continue
            if (
                np.linalg.norm(np.array([x, y]) - a["center_px"])
                > 0.87 * a["radius_px"]
            ):
                continue
            aa = normal(np.array([x, y]), a, f, scale)
            bb = normal(np.array([u, v]), b, f, scale)
            if aa is not None and bb is not None:
                record = (
                    a["i"],
                    dt,
                    aa,
                    bb,
                    sphere_center(b, f, scale),
                    np.array([u, v]),
                )
                result.append(
                    (*record, np.array([x, y])) if include_source_pixel else record
                )
    return result


def estimate(rows, name, lo, hi, cal, scale=1.0):
    data = pairs(rows, name, lo, hi, cal, scale, include_source_pixel=True)
    if len(data) < 8:
        return None
    starts = np.array([d[0] for d in data])
    frame_ids = np.unique(starts)
    if len(frame_ids) < 3:
        return None
    train = ~np.isin(starts, frame_ids[1::3])
    dt = np.array([d[1] for d in data])
    src = np.array([d[2] for d in data])
    c = np.array([d[4] for d in data])
    pix = np.array([d[5] for d in data])

    def pred(omega):
        vectors = Rotation.from_rotvec(dt[:, None] * omega).apply(src)
        pts = c + RADIUS * vectors
        return CENTER + cal["f"] * pts[:, :2] / pts[:, 2:]

    def solve(mask):
        return least_squares(
            lambda w: (pred(w) - pix)[mask].ravel(),
            [0, 0, 0],
            loss="soft_l1",
            f_scale=0.65,
        ).x

    w = solve(train)
    err = np.linalg.norm(pred(w) - pix, axis=1)
    null = np.linalg.norm(pred(np.zeros(3)) - pix, axis=1)
    rot = np.array(cal["rotation"])
    local = rot.T @ w
    # Signed local velocity corresponding to rolling with this angular state, R * omega cross normal.
    roll = RADIUS * np.array([local[1], -local[0]])
    all_v = rot.T @ solve(np.ones(len(data), bool))
    fixed = np.linalg.norm(np.array([d[6] for d in data]) - pix, axis=1)
    fixed_rms = float(np.mean(fixed[~train] ** 2) ** 0.5)
    held_rms = float(np.mean(err[~train] ** 2) ** 0.5)
    null_rms = float(np.mean(null[~train] ** 2) ** 0.5)
    return {
        "fixed_pixel_rmse_px": fixed_rms,
        "passes_fixed_and_zero_nulls": bool(held_rms < min(fixed_rms, null_rms)),
        "omega_local_rad_s": local.tolist(),
        "omega_camera_rad_s": w.tolist(),
        "roll_mm_s": roll.tolist(),
        "all_pairs_omega_local": all_v.tolist(),
        "frame_ids": frame_ids.tolist(),
        "points": len(data),
        "test_points": int((~train).sum()),
        "test_rmse_px": float(np.sqrt(np.mean(err[~train] ** 2))),
        "stationary_test_rmse_px": float(np.sqrt(np.mean(null[~train] ** 2))),
        "centered_time": [
            float(min(r["t"] for r in rows if r["i"] in frame_ids)),
            float(max(r["t"] for r in rows if r["i"] in frame_ids + 1)),
        ],
    }


def main(out):
    src = json.loads((out / "observations.json").read_bytes())
    results = {}
    for name in INTERVAL:
        rows = src[name]["frames"]
        cal = camera()
        cuts = (
            [
                (-0.31, -0.04),
                (-0.21, -0.04),
                (-0.31, 0),
                (-0.21, 0),
                (-0.31, 0.18),
                (0.04, 0.31),
                (0.22, 0.55),
            ]
            if name == LIFTED
            else [(0.82, 1.13), (0.92, 1.28)]
        )
        fits = []
        for lo, hi in cuts:
            for focal in (None, 400, 650):
                cam = cal if focal is None else camera(focal)
                for scale in (0.97, 1.0, 1.03) if focal is None else (1.0,):
                    e = estimate(rows, name, lo, hi, cam, scale)
                    if e:
                        fits.append(
                            dict(e, interval=[lo, hi], focal=focal, scale=scale)
                        )
        results[name] = {"camera": cal, "fits": fits}
    (out / "measured-spin.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
