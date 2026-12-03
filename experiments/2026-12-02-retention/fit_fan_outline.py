"""Recover ball positions using the measured fan outline in a fixed side-camera image."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from outline_observation import CENTER, sphere_on_plane
from right_side_paths import RAW, RIGHT, SOURCES
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sim.fan_tray import INNER_RADIUS, OUTER_RADIUS

FOCALS = (250, 300, 350, 400, 450, 520, 650, 800)
THETA = np.linspace(0, 2 * np.pi, 1024, endpoint=False)
RADIUS = 1000 * (
    OUTER_RADIUS - (OUTER_RADIUS - INNER_RADIUS) * ((1 - np.cos(4 * THETA)) / 2) ** 2
)
RIM = np.column_stack(
    [RADIUS * np.cos(THETA), RADIUS * np.sin(THETA), np.zeros(len(THETA))]
)
# The end of the face at the gripper establishes the handle-to-tip direction.
HANDLE = np.array([[0, -100, 0]])
GRIP = np.array([269, 110])


def contour(name):
    folder, _, off, _ = SOURCES[name]
    cap = cv2.VideoCapture(str(RAW / folder / "side.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, off + 5)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError("missing post-fall image")
    roi = img[92:205, 216:474]
    mask = cv2.inRange(
        cv2.cvtColor(roi, cv2.COLOR_BGR2LAB), (214, 108, 122), (255, 134, 147)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    uv = max(contours, key=cv2.contourArea)[:, 0, :] + [216, 92]
    # Hide the jaw and its immediate shadow. Keep pixels in contour order for arc holdout.
    use = (uv[:, 0] > 297) | (uv[:, 1] > 117) | (uv[:, 0] < 245)
    return img, uv[use][::2]


def forward(points, pose, focal):
    rot = Rotation.from_rotvec(pose[:3]).as_matrix()
    xyz = points @ rot.T + pose[3:]
    return CENTER + focal * xyz[:, :2] / xyz[:, 2:]


def solve(uv, focal, grip=GRIP, translation=None):
    x = np.array([-0.5, 0.34, -0.80])
    x /= np.linalg.norm(x)
    z = np.cross(x, [0.85, 0.22, -0.46])
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    a = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_rotvec()
    fit = (np.arange(len(uv)) // 8) % 4 != 0

    def residual(p):
        distances = cKDTree(forward(RIM, p, focal)).query(uv[fit])[0]
        grip_residual = (forward(HANDLE, p, focal)[0] - grip) / 2.5
        return np.r_[distances, grip_residual]

    if translation is None:
        translation = [18, -91, 0.86 * focal]
    p = least_squares(
        residual,
        [*a, *translation],
        loss="soft_l1",
        max_nfev=120,
        x_scale=[1, 1, 1, 50, 50, 100],
    ).x
    dist = cKDTree(forward(RIM, p, focal)).query(uv)[0]
    return (
        p,
        float(np.sqrt(np.mean(dist[fit] ** 2))),
        float(np.sqrt(np.mean(dist[~fit] ** 2))),
    )


def locate(circles, p, focal):
    return sphere_on_plane(
        circles, focal, Rotation.from_rotvec(p[:3]).as_matrix(), p[3:]
    )


def main(out, prior):
    out.mkdir(parents=True, exist_ok=True)
    side = json.loads((prior / "side-paths.json").read_bytes())
    data = side["records"]
    panels, fits = {}, {}
    for name, rec in data.items():
        img, uv = contour(name)
        circles = np.array([r["circle"] for r in rec["rows"]])
        panels[name] = (img, uv, circles)
        fits[name] = {}
        for f in FOCALS:
            p, train, test = solve(uv, f)
            xy, radius = locate(circles, p, f)
            error = radius - circles[:, 2]
            fits[name][f] = {
                "pose": p.tolist(),
                "train_rim_px": train,
                "held_rim_px": test,
                "ball_radius_rmse_px": float(np.sqrt(np.mean(error**2))),
                "radius_error_px": error.tolist(),
                "xy_mm": xy.tolist(),
            }
    # Use only the original pushed ball to select a focal length. Side radii from the
    # other recordings and their performance are inspected after selection.
    best = min(FOCALS, key=lambda f: fits[RIGHT][f]["ball_radius_rmse_px"])
    boards, grip_check, wrist_maps = [], {}, {}
    for name, (img, uv, circles) in panels.items():
        p = np.array(fits[name][best]["pose"])
        wrist_maps[name] = {
            "wrist_to_side": np.linalg.inv(side["matrix"]).tolist(),
            "focal_px": best,
            "rotation": Rotation.from_rotvec(p[:3]).as_matrix().tolist(),
            "translation": p[3:].tolist(),
        }
        grip_check[name] = []
        for grip in ([262, 107], [279, 114]):
            pp, _, test = solve(uv, best, grip)
            xy, radius = locate(circles, pp, best)
            grip_check[name].append(
                {
                    "grip_px": grip,
                    "held_rim_px": test,
                    "peak_right_mm": float(xy[:, 0].max()),
                    "ball_radius_rmse_px": float(
                        np.mean((radius - circles[:, 2]) ** 2) ** 0.5
                    ),
                }
            )
        img[uv[:, 1], uv[:, 0]] = [0, 30, 200]
        pts = np.rint(forward(RIM, p, best)).astype(np.int32)
        cv2.polylines(img, [pts], True, (170, 120, 0), 1, cv2.LINE_AA)
        for xy, color in (
            ([0, 0, 0], (20, 20, 20)),
            ([50, 0, 0], (0, 0, 220)),
            ([0, 50, 0], (0, 140, 0)),
        ):
            pt = tuple(np.rint(forward(np.array([xy]), p, best)[0]).astype(int))
            cv2.circle(img, pt, 3, color, -1)
        cv2.polylines(
            img, [np.rint(circles[:, :2]).astype(np.int32)], False, (200, 40, 140), 1
        )
        boards.append(cv2.resize(img[65:202, 208:476], (536, 274)))
    cv2.imwrite(str(out / "outline-fit.jpg"), np.vstack(boards))
    result = {
        "focal_px": best,
        "focal_candidates": FOCALS,
        "records": fits,
        "wrist_maps": wrist_maps,
        "grip_check": grip_check,
    }
    edge = {}
    for n, rec in data.items():
        xy = np.array(fits[n][best]["xy_mm"])
        theta = np.arctan2(xy[:, 1], xy[:, 0])
        radius = 1000 * (
            OUTER_RADIUS
            - (OUTER_RADIUS - INNER_RADIUS) * ((1 - np.cos(4 * theta)) / 2) ** 2
        )
        gap = radius - np.linalg.norm(xy, axis=1)
        dt = np.diff([r["t"] for r in rec["rows"]])
        near = abs(gap) <= 5
        edge[n] = {
            "signed_radial_gap_mm": gap.tolist(),
            "observed_intervals_within_5mm_s": float(
                dt[near[:-1] & near[1:] & (dt <= 0.25)].sum()
            ),
        }
    result["edge"] = edge
    (out / "outline-fit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    main(args.out, args.prior)
