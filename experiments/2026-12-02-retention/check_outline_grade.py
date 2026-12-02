"""Estimate relative tray tilt from the same ink features in separate fixed-camera recordings."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from fit_fan_outline import CENTER, contour, forward, locate
from right_side_paths import EARLY, GRADE, RAW, RIGHT, SOURCES
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def correspondences(img, other, mask, spacing):
    a = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(other, cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(a, 650, 0.008, spacing, mask=mask)
    uv, s1, _ = cv2.calcOpticalFlowPyrLK(
        a, b, points, None, winSize=(13, 13), maxLevel=3
    )
    reverse, s2, _ = cv2.calcOpticalFlowPyrLK(
        b, a, uv, None, winSize=(13, 13), maxLevel=3
    )
    keep = (
        s1[:, 0].astype(bool)
        & s2[:, 0].astype(bool)
        & (np.linalg.norm(reverse - points, axis=2)[:, 0] < 0.35)
    )
    return points[keep, 0].astype(float), uv[keep, 0].astype(float)


def recover(xy, p, f):
    rot = Rotation.from_rotvec(p[:3]).as_matrix()
    rays = np.column_stack([(xy - CENTER) / f, np.ones(len(xy))])
    z = (rot[:, 2] @ p[3:]) / (rays @ rot[:, 2])
    return (rays * z[:, None] - p[3:]) @ rot


def pose_error(pose, xyz, focal, pixels):
    return (forward(xyz, pose, focal) - pixels).ravel()


def during_release(name, image, mask, record):
    cap = cv2.VideoCapture(str(RAW / SOURCES[name][0] / "side.mp4"))
    rows = record["rows"]
    checks = []
    for j in np.unique(np.linspace(0, len(rows) - 1, 5).astype(int)):
        frame = rows[j]["i"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, live = cap.read()
        if not ok:
            raise ValueError("missing supported frame")
        use = mask.copy()
        cx, cy, r = rows[j]["circle"]
        cv2.circle(use, (round(cx), round(cy)), int(np.ceil(r + 8)), 0, -1)
        a, b = correspondences(image, live, use, 3)
        distance = np.linalg.norm(b - a, axis=1)
        checks.append(
            {
                "frame": frame,
                "features": len(a),
                "median_px": float(np.median(distance)),
                "p90_px": float(np.percentile(distance, 90)),
            }
        )
    cap.release()
    return checks


def main(out, prior):
    a = json.loads((out / "outline-fit.json").read_bytes())
    rec = json.loads((out / "records.json").read_bytes())
    side = json.loads((prior / "side-paths.json").read_bytes())["records"]
    f = a["focal_px"]
    poses = {k: np.array(v[str(f)]["pose"]) for k, v in a["records"].items()}
    p = poses[RIGHT]
    img, edge = contour(RIGHT)
    face = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(edge.astype(np.int32)), 255)
    face = cv2.erode(face, np.ones((9, 9), np.uint8))
    face[90:119, 220:300] = 0
    background = np.full(img.shape[:2], 255, np.uint8)
    # Keep static furniture. Exclude the arm, paper, fan, operator and ball.
    background[70:, :475] = 0
    background[160:, 475:] = 0
    result = {}
    for n in (EARLY, GRADE):
        other, _ = contour(n)
        ref, obs = correspondences(img, other, face, 3)
        br, bo = correspondences(img, other, background, 7)
        # Inspect background displacements before interpreting these as tray rotations.
        deltas = np.linalg.norm(bo - br, axis=1)
        xyz = recover(ref, p, f)
        # Use independent image blocks so that each check covers held physical features.
        fold = (
            np.floor(ref[:, 0] / 14).astype(int) + np.floor(ref[:, 1] / 10).astype(int)
        ) % 4
        detail = []
        for k in (-1, 0, 1, 2, 3):
            train = fold != k
            q = least_squares(
                pose_error,
                p,
                args=(xyz[train], f, obs[train]),
                loss="soft_l1",
                f_scale=0.35,
                x_scale=[1, 1, 1, 40, 40, 100],
            ).x
            rot = Rotation.from_rotvec(q[:3]).as_matrix()
            n0 = Rotation.from_rotvec(p[:3]).as_matrix()[:, 2]
            grade = np.rad2deg(np.arcsin(np.clip(rot.T @ n0, -1, 1)))[:2]
            check = (~train) if k >= 0 else train
            err = np.linalg.norm(forward(xyz[check], q, f) - obs[check], axis=1)
            detail.append(
                {
                    "fold": k,
                    "relative_grade_deg": grade.tolist(),
                    "rmse_px": float(np.sqrt(np.mean(err**2))),
                    "pose": q.tolist(),
                }
            )
            circles = np.array([r["circle"] for r in side[n]["rows"]])
            xy, radii = locate(circles, q, f)
            detail[-1].update(
                xy_mm=xy.tolist(),
                radius_rmse_px=float(np.mean((radii - circles[:, 2]) ** 2) ** 0.5),
            )
        dq = np.array(rec[n]["q"]) - rec[RIGHT]["q"]
        result[n] = {
            "encoder_grade_change_deg": [dq[4], -sum(dq[1:4])],
            "fits": detail,
            "background_median_px": float(np.median(deltas)),
            "background_p95_px": float(np.percentile(deltas, 95)),
            "background_points": len(br),
            "matched_ink_points": len(ref),
            "ref_px": ref.tolist(),
            "target_px": obs.tolist(),
        }
    (out / "relative-grade.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    stability = {}
    for n in (RIGHT, EARLY, GRADE):
        reference, _ = contour(n)
        stability[n] = during_release(n, reference, face, side[n])
    (out / "ink-stability.json").write_text(
        json.dumps(stability, indent=2, allow_nan=False) + "\n"
    )
    for n, r in result.items():
        print(
            n,
            r["background_median_px"],
            r["background_p95_px"],
            r["matched_ink_points"],
            r["encoder_grade_change_deg"],
            [row["relative_grade_deg"] for row in r["fits"]],
            r["fits"][0]["rmse_px"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", required=True, type=Path)
    a = p.parse_args()
    main(a.out, a.prior)
