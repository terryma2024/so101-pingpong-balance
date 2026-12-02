"""Cross-check changes in local fan relief against tracked print in the archived side view."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from check_outline_grade import pose_error, recover
from fit_fan_outline import contour, forward
from right_side_paths import RAW, RIGHT
from scipy.optimize import least_squares

from sim.fan_tray import edge_radius


def radial(xy):
    centres = np.array([[0, 0], [38, 5], [76, 12], [60, 56], [24, 77], [-40, -30]])
    return np.exp(
        -np.sum((np.asarray(xy)[..., None, :] - centres) ** 2, axis=-1) / (2 * 30**2)
    )


def residualize(matrix, nuisance):
    return matrix - nuisance @ np.linalg.lstsq(nuisance, matrix, rcond=1e-8)[0]


def observed(name, data, focal, edge):
    cap = cv2.VideoCapture(str(RAW / data["source"] / "side.mp4"))

    def frame(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"Missing frame {i} in {name}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    ref = min(data["rows"], key=lambda r: abs(r["t"] - 0.04 + 0.58))
    img = frame(ref["frame"])
    mask = np.zeros_like(img)
    cv2.fillConvexPoly(mask, cv2.convexHull(edge.astype(np.int32)), 255)
    mask = cv2.erode(mask, np.ones((11, 11), np.uint8))
    mask[88:121, 215:300] = 0
    x, y, r = ref["circle"]
    cv2.circle(mask, (round(x), round(y)), int(np.ceil(r + 10)), 0, -1)
    pts = cv2.goodFeaturesToTrack(img, 600, 0.003, 3, mask=mask)
    xyz = recover(pts[:, 0], np.asarray(ref["pose"]), focal)
    inside = (
        np.linalg.norm(xyz[:, :2], axis=1)
        < np.array([edge_radius(a) * 1000 for a in np.arctan2(xyz[:, 1], xyz[:, 0])])
        - 3
    )
    pts = pts[inside]
    xyz = xyz[inside]
    rows = []
    for row in data["rows"]:
        t = row["t"] - 0.04
        phase = (
            "rest"
            if -0.99 < t < -0.12
            else "drive"
            if 0.12 < t < 1.14
            else "settled"
            if 1.35 < t < 3.36
            else None
        )
        if phase is None or row["frame"] == ref["frame"]:
            continue
        live = frame(row["frame"])
        # The fan moves only a few pixels. Seed the local search from its observed pose
        # to keep repetitive letters from matching print on the other side of the fan.
        expected = forward(xyz, np.array(row["pose"]), focal).astype(np.float32)[
            :, None, :
        ]
        options = {
            "winSize": (13, 13),
            "maxLevel": 0,
            "flags": cv2.OPTFLOW_USE_INITIAL_FLOW,
        }
        dest, a, _ = cv2.calcOpticalFlowPyrLK(
            img, live, pts, expected.copy(), **options
        )
        back, b, _ = cv2.calcOpticalFlowPyrLK(live, img, dest, pts.copy(), **options)
        cx, cy, rad = row["circle"]
        valid = (
            (a[:, 0] * b[:, 0] > 0)
            & (np.linalg.norm(pts[:, 0] - back[:, 0], axis=1) < 0.3)
            & (np.linalg.norm(dest[:, 0] - expected[:, 0], axis=1) < 4)
            & (np.linalg.norm(dest[:, 0] - [cx, cy], axis=1) > rad + 10)
        )
        rows.append(
            (
                phase,
                np.flatnonzero(valid),
                dest[valid, 0].astype(float),
                np.array(row["pose"]),
            )
        )
    cap.release()
    return pts[:, 0], xyz, rows


def fit(uv, xyz, rows, phase, focal, fold):
    blocks = (
        np.floor(uv[:, 0] / 13).astype(int) + np.floor(uv[:, 1] / 9).astype(int)
    ) % 4
    features = radial(xyz[:, :2])
    parts = []
    design = []
    target = []
    for group, ids, pixels, pose in rows:
        if group != phase:
            continue
        train = blocks[ids] != fold
        if train.sum() < 11 or (~train).sum() < 3:
            continue
        pts = xyz[ids]
        delta = np.array([1e-5] * 3 + [0.002] * 3)
        rigid = least_squares(
            pose_error,
            pose,
            args=(pts[train], focal, pixels[train]),
            loss="soft_l1",
            f_scale=0.3,
            x_scale=[1, 1, 1, 40, 40, 100],
        ).x
        err = pixels - forward(pts, rigid, focal)
        j = np.stack(
            [
                (forward(pts, rigid + d, focal) - forward(pts, rigid - d, focal))
                / (2 * v)
                for d, v in zip(np.diag(delta), delta, strict=True)
            ],
            axis=-1,
        )
        normal = (
            forward(pts + [0, 0, 0.1], rigid, focal)
            - forward(pts - [0, 0, 0.1], rigid, focal)
        ) / 0.2
        h = normal[:, :, None] * features[ids, None, :]
        # Every frame can also translate or rotate rigidly; remove those six directions before estimating shared bending.
        a = j[train].reshape(-1, 6)
        m = h[train].reshape(-1, h.shape[-1])
        y = err[train].ravel()
        design.append(residualize(m, a))
        target.append(residualize(y, a))
        parts.append((err, j, h, train))
    if not parts:
        return {"frames": 0, "observations": 0}
    a = np.vstack(design)
    b = np.concatenate(target)
    coef = np.linalg.solve(a.T @ a + len(parts) * 0.18**2 * np.eye(a.shape[1]), a.T @ b)
    raw = []
    corrected = []
    for err, j, h, tr in parts:
        delta = np.linalg.lstsq(
            j[tr].reshape(-1, 6), (err[tr] - h[tr] @ coef).ravel(), rcond=1e-8
        )[0]
        raw.extend(err[~tr])
        corrected.extend((err - h @ coef - j @ delta)[~tr])
    stats = lambda v: float(np.sqrt(np.mean(np.sum(np.array(v) ** 2, axis=1))))
    return {
        "frames": len(parts),
        "observations": len(raw),
        "rigid_rmse_px": stats(raw),
        "bent_rmse_px": stats(corrected),
        "coefficients_mm": coef.tolist(),
    }


def main(out):
    root = out.parent
    data = json.loads((root / "moving-roll6/moving-side.json").read_bytes())
    focal = json.loads((root / "outline-control6/outline-fit.json").read_bytes())[
        "focal_px"
    ]
    _, edge = contour(RIGHT)
    result = {}
    for name, record in data.items():
        uv, xyz, rows = observed(name, record, focal, edge)
        result[name] = {
            "reference_features": len(uv),
            "positions_mm": xyz[:, :2].tolist(),
            "by_phase": {
                phase: [fit(uv, xyz, rows, phase, focal, k) for k in range(4)]
                for phase in ("rest", "drive", "settled")
            },
        }
    (out / "print-flex.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
