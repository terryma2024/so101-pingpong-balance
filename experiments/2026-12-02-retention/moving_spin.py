"""Recover relative ball spin from printed features in the moving wrist and side views."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from measure_printed_spin import CENTER, RADIUS, camera, normal, sphere_center
from moving_side_observation import FOLDERS, STEP
from right_side_paths import DATA, RAW
from rolling_video import fixed_dark_mask, mark_mask
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def observations(filename, frames, focal, hardware):
    cap = cv2.VideoCapture(str(filename))
    pairs = []
    previous = None
    for j, t, c, r, rot in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, j)
        ok, img = cap.read()
        if not ok:
            raise ValueError("missing frame")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = mark_mask(img, c, r, hardware)
        pts = cv2.goodFeaturesToTrack(gray, 45, 0.008, 2.0, mask=mask)
        rec = {"center_px": c, "radius_px": r}
        if previous is not None:
            pj, pt, im, pp, r0, rot0 = previous
            if j == pj + 1 and pp is not None and 0.015 < t - pt < 0.16:
                dst, a, _ = cv2.calcOpticalFlowPyrLK(
                    im, gray, pp, None, winSize=(13, 13), maxLevel=2
                )
                back, b, _ = cv2.calcOpticalFlowPyrLK(
                    gray, im, dst, None, winSize=(13, 13), maxLevel=2
                )
                near = cv2.dilate(mask, np.ones((3, 3), np.uint8))
                for x, y, z, h, k in zip(
                    pp[:, 0], dst[:, 0], back[:, 0], a[:, 0], b[:, 0], strict=True
                ):
                    u, v = np.rint(y).astype(int)
                    if not (
                        h
                        and k
                        and np.linalg.norm(x - z) < 0.65
                        and 0 <= u < gray.shape[1]
                        and 0 <= v < gray.shape[0]
                        and near[v, u]
                        and (hardware is None or not hardware[v, u])
                    ):
                        continue
                    if (
                        np.linalg.norm(x - r0["center_px"]) > 0.85 * r0["radius_px"]
                        or np.linalg.norm(y - c) > 0.85 * r
                    ):
                        continue
                    n = normal(x, r0, focal, 1)
                    if n is not None:
                        pairs.append(
                            (
                                pj,
                                pt,
                                t,
                                rot0.T @ n,
                                rot,
                                sphere_center(rec, focal),
                                y,
                                x,
                            )
                        )
        previous = j, t, gray, pts, rec, rot
    cap.release()
    return pairs


def solve(pairs, focal, lo, hi):
    rows = [r for r in pairs if r[1] >= lo and r[2] <= hi]
    ids = np.array([r[0] for r in rows])
    unique = np.unique(ids)
    if len(unique) < 3 or len(rows) < 9:
        return {"status": "insufficient", "frames": len(unique), "points": len(rows)}
    dt = np.array([r[2] - r[1] for r in rows])
    src = np.array([r[3] for r in rows])
    rot = np.array([r[4] for r in rows])
    center = np.array([r[5] for r in rows])
    dst = np.array([r[6] for r in rows])

    def error(w):
        vec = Rotation.from_rotvec(dt[:, None] * w).apply(src)
        xyz = center + RADIUS * np.einsum("nij,nj->ni", rot, vec)
        return CENTER + focal * xyz[:, :2] / xyz[:, 2:] - dst

    train = ~np.isin(ids, unique[1::3])
    fit = least_squares(
        lambda w: error(w)[train].ravel(), np.zeros(3), loss="soft_l1", f_scale=0.65
    )
    allfit = least_squares(
        lambda w: error(w).ravel(), fit.x, loss="soft_l1", f_scale=0.65
    )
    rms = lambda e: float(np.mean(np.sum(e * e, axis=1)) ** 0.5)
    held = rms(error(fit.x)[~train])
    fixed = rms((dst - np.array([r[7] for r in rows]))[~train])
    null = rms(error(np.zeros(3))[~train])
    return {
        "status": "screened" if held + 0.65 < min(fixed, null) else "ambiguous",
        "fixed_pixel_rmse_px": fixed,
        "frames": len(unique),
        "points": len(rows),
        "omega": allfit.x.tolist(),
        "held_rmse_px": held,
        "null_rmse_px": null,
        "condition": float(np.linalg.cond(fit.jac)),
        "first_receipt": min(r[1] for r in rows) + 0.04,
        "last_receipt": max(r[2] for r in rows) + 0.04,
    }


def main(out, inputs=None):
    inputs = inputs or out
    raw = json.loads((inputs / "moving-side.json").read_bytes())
    anchors = json.loads((inputs / "moving-anchors.json").read_bytes())
    wrist = camera()
    result = {}
    for n, folder in FOLDERS.items():
        srows = raw[n]["rows"]
        sframes = [
            (
                r["frame"],
                r["t"] - 0.04,
                np.array(r["circle"][:2]),
                r["circle"][2],
                Rotation.from_rotvec(r["pose"][:3]).as_matrix(),
            )
            for r in srows
        ]
        with np.load(DATA / (n + ".npz")) as z:
            wt = z["wrist_host_s"] - z["action_start_host_s"] - 0.04
            circles = z["wrist_circle_px"]
        wframes = [
            (int(j), wt[j], circles[j, :2], circles[j, 2], np.array(wrist["rotation"]))
            for j in np.flatnonzero(
                (wt >= -0.3) & (wt < 2.2) & np.isfinite(circles).all(axis=1)
            )
        ]
        result[n] = {}
        for key, frames, f in (("side", sframes, 400), ("wrist", wframes, wrist["f"])):
            filename = RAW / folder / (key + ".mp4")
            with np.load(DATA / (n + ".npz")) as z:
                elapsed = z[key + "_host_s"] - z["action_start_host_s"]
            hardware = fixed_dark_mask(
                filename, np.flatnonzero((elapsed >= 2.1) & (elapsed <= 2.8))
            )
            pairs = observations(filename, frames, f, hardware)
            if n == STEP and key == "wrist":
                segment = [
                    pair for pair in pairs if 0.90 <= pair[1] and pair[2] <= 1.30
                ]
                # Split by exposure time so the same frame intervals are tested before and after masking.
                halves = []
                for late in (False, True):
                    sub = [
                        row
                        for row in segment
                        if ((row[1] + row[2]) / 2 >= 1.10) == late
                    ]
                    halves.append(solve(sub, f, 0.90, 1.30))
                (out / "spin-halves.json").write_text(
                    json.dumps(halves, indent=2, allow_nan=False) + "\n"
                )
            report = {}
            for a in anchors[n]["anchors"]:
                c = a["common"]
                t = c["receipt_s"]
                report[str(c["stage"])] = {
                    m: solve(pairs, f, t - 0.04 - 0.45, t - 0.04 + end)
                    for m, end in (("causal", 0), ("centered", 0.27))
                }
            result[n][key] = report
    (out / "moving-spin.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    main(a.out, a.inputs)
