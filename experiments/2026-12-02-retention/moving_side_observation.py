"""Register the moving fan and ball in two archived roll-return recordings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from check_outline_grade import correspondences, pose_error, recover
from fit_fan_outline import contour, forward, locate
from outline_observation import wrist_metric
from right_side_paths import DATA, EARLY, RAW, RIGHT, SOURCES, side_circle
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

STEP = "center-step-real"
FOLDERS = {EARLY: SOURCES[EARLY][0], STEP: "center-retry-onC7XK/center-step"}


def main(out, prior):
    out.mkdir(parents=True, exist_ok=True)
    prev = json.loads((prior / "outline-fit.json").read_bytes())
    focal = prev["focal_px"]
    p = np.array(prev["records"][RIGHT][str(focal)]["pose"])
    ref, edge = contour(RIGHT)
    face = np.zeros(ref.shape[:2], np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(edge.astype(np.int32)), 255)
    face = cv2.erode(face, np.ones((9, 9), np.uint8))
    face[90:119, 220:300] = 0
    results = {}
    boards = []
    for n, folder in FOLDERS.items():
        with np.load(DATA / (n + ".npz")) as z:
            t = z["side_host_s"] - z["action_start_host_s"]
            wt = z["wrist_host_s"] - z["action_start_host_s"]
            old = z["wrist_silhouette_mm"]
        ids = np.flatnonzero(
            (t >= -1.2) & (np.arange(len(t)) <= (193 if n == EARLY else len(t) - 1))
        )
        c = cv2.VideoCapture(str(RAW / folder / "side.mp4"))
        c.set(cv2.CAP_PROP_POS_FRAMES, int(ids[0]))
        rows = []
        pics = []
        for j in ids:
            ok, im = c.read()
            if not ok:
                raise ValueError("missing side frame")
            circle = side_circle(im)
            if circle is None:
                continue
            mask = face.copy()
            x, y, r = circle
            cv2.circle(mask, (round(x), round(y)), int(np.ceil(r + 9)), 0, -1)
            src, dst = correspondences(ref, im, mask, 3)
            xyz = recover(src, p, focal)
            train = (
                np.floor(src[:, 0] / 13).astype(int)
                + np.floor(src[:, 1] / 9).astype(int)
            ) % 4 != 0
            if train.sum() < 16 or (~train).sum() < 4:
                raise ValueError("insufficient stationary ink features")
            q = least_squares(
                pose_error,
                p,
                args=(xyz[train], focal, dst[train]),
                loss="soft_l1",
                f_scale=0.35,
                x_scale=[1, 1, 1, 40, 40, 100],
            ).x
            xy, radii = locate(np.array([circle]), q, focal)
            relative = (
                Rotation.from_rotvec(q[:3]).as_matrix().T
                @ Rotation.from_rotvec(p[:3]).as_matrix()[:, 2]
            )
            err = forward(xyz[~train], q, focal) - dst[~train]
            rows.append(
                {
                    "frame": int(j),
                    "t": float(t[j]),
                    "pose": q.tolist(),
                    "circle": circle,
                    "xy": xy[0].tolist(),
                    "grade_deg": np.rad2deg(
                        np.arcsin(np.clip(relative[:2], -1, 1))
                    ).tolist(),
                    "held_ink_rmse_px": float(np.mean(np.sum(err**2, axis=1)) ** 0.5),
                    "radius_error_px": float(radii[0] - r),
                }
            )
            if j in np.rint(np.linspace(ids[0], ids[-1], 6)).astype(int):
                pic = im[46:209, 216:475].copy()
                cv2.putText(
                    pic, f"#{j} {t[j]:+.2f} s", (4, 17), 0, 0.48, (0, 135, 15), 1
                )
                pics.append(pic)
        c.release()
        # Evaluate the wrist-to-tray mapping without fitting to this incoming ball.
        mapping = prev["wrist_maps"][EARLY].copy()
        settled = json.loads((prior / "relative-grade.json").read_bytes())[EARLY][
            "fits"
        ][0]["pose"]
        mapping.update(
            rotation=Rotation.from_rotvec(settled[:3]).as_matrix().tolist(),
            translation=settled[3:],
        )
        matches = []
        for row in rows:
            k = np.searchsorted(wt, row["t"])
            if (
                k == 0
                or k >= len(wt)
                or wt[k] - wt[k - 1] > 0.14
                or not np.isfinite(old[k - 1 : k + 1]).all()
            ):
                continue
            xv = wrist_metric(old[k - 1 : k + 1], mapping)
            frac = (row["t"] - wt[k - 1]) / (wt[k] - wt[k - 1])
            matches.append(
                {
                    "t": row["t"],
                    "xy": (xv[0] + frac * (xv[1] - xv[0])).tolist(),
                    "side": row["xy"],
                }
            )
        results[n] = {"source": folder, "rows": rows, "matches": matches}
        boards.append(np.hstack(pics))
    cv2.imwrite(str(out / "moving-side.jpg"), np.vstack(boards))
    (out / "moving-side.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", required=True, type=Path)
    a = p.parse_args()
    main(a.out, a.prior)
