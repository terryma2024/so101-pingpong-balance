"""Recover orange-ball silhouettes and printed-mark observations from archived wrist videos."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

STUDY = Path(__file__).resolve().parent
DATA = STUDY.parent / "2026-11-28-tilt"
RAW = STUDY.parents[1] / "outputs/wrist-response"
PRIOR = STUDY / "evaluation/wrist-policy"
LIFTED = "nov30-lifted-pulse-real"
RIGHT = "center-brake-push"
SIDE = "static-right-onset"
DIAGONAL = "advanced-preload-push"


def source(name):
    meta = json.loads((DATA / "nov30-retention-fall-review.json").read_bytes())[
        "trials"
    ]
    if name in (RIGHT, DIAGONAL):
        report = meta["right" if name == RIGHT else "diagonal"]
        directory = next(RAW.glob("**/" + report["source"]))
        with np.load(DATA / (name + ".npz")) as a:
            t = a["wrist_s"] - report["fixed_hold_forecast"]["start_s"]
            xy = a["wrist_mm"]
    elif name == LIFTED:
        directory = RAW / "nov30-plane-fvd4WL/placed"
        a = json.loads((PRIOR / "current-motion6/takeover-states.json").read_bytes())
        anchor = next(c for c in a if c["name"] == LIFTED)
        with (
            np.load(DATA / (name + ".npz")) as z,
            np.load(directory / "capture.npz") as c,
        ):
            ts = c["wrist_host_s"]
            t = ts - z["action_start_host_s"] - 0.04 - anchor["time"]
            unique, idx = np.unique(z["frame_host_s"], return_index=True)
            j = np.searchsorted(unique, ts).clip(0, len(unique) - 1)
            xy = z["xy_mm"][idx[j]].copy()
            xy[np.abs(unique[j] - ts) > 0.001] = np.nan
    elif name == SIDE:
        directory = RAW / "static-right-Av5rP3/release"
        with np.load(DATA / (name + ".npz")) as z:
            t = (
                z["wrist_host_s"]
                - z["operator_enter_host_s"]
                - json.loads((DATA / (name + ".json")).read_bytes())[
                    "early_velocity_fit_to_s"
                ]
            )
            h = (
                np.column_stack([z["det"][:, :2], np.ones(len(t))])
                @ z["centroid_homography"].T
            )
            xy = 10 * (
                h[:, :2] / h[:, 2:]
                + [0, z["centroid_w_offset_cm"]]
                - z["physical_zero_cm"]
            )
    with np.load(directory / "capture.npz") as c:
        det = c["det"]
    return directory, t, xy, det


def silhouette(frame, center, rng):
    h, w = frame.shape[:2]
    x, y = np.rint(center).astype(int)
    x0, y0 = max(0, x - 92), max(0, y - 92)
    roi = frame[y0 : min(h, y + 93), x0 : min(w, x + 93)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (2, 105, 80), (32, 255, 255))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    contour = max(cs, key=cv2.contourArea)
    if cv2.contourArea(contour) < 800:
        return None
    points = contour[:, 0, :].astype(float)
    # Reject straight occluder boundaries while estimating a circle from visible arcs.
    a, b, c = points[
        rng.integers(
            len(points),
            size=(
                3,
                180,
            ),
        )
    ]
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    det[np.abs(det) < 2] = np.nan
    dab = (ab**2).sum(axis=1) / 2
    dac = (ac**2).sum(axis=1) / 2
    centers = a + np.stack(
        [
            (ac[:, 1] * dab - ab[:, 1] * dac) / det,
            (ab[:, 0] * dac - ac[:, 0] * dab) / det,
        ],
        axis=1,
    )
    radii = np.linalg.norm(centers - a, axis=1)
    keep = (
        (radii >= 28)
        & (radii <= 81)
        & (np.linalg.norm(centers - [x - x0, y - y0], axis=1) < 27)
    )
    if not keep.any():
        return None
    centers, radii = centers[keep], radii[keep]
    err = np.abs(np.linalg.norm(points[:, None] - centers[None, :], axis=2) - radii)
    i = np.argmax((err < 2).sum(axis=0))
    inliers = points[err[:, i] < 2]
    if len(inliers) < 80:
        return None
    ellipse = cv2.fitEllipse(inliers.astype(np.float32))
    (cx, cy), (minor, major), angle = ellipse
    if (
        not 0.83 < minor / major <= 1.0
        or np.linalg.norm([cx - centers[i, 0], cy - centers[i, 1]]) > 5
    ):
        return None
    center = np.array([x0 + cx, y0 + cy])
    return (
        center,
        float((minor + major) / 4),
        [float(minor), float(major), float(angle)],
        len(inliers) / len(points),
    )


def fixed_dark_mask(filename, frame_ids):
    """Mask dark fixture edges using reference frames outside the measurement interval."""
    cap = cv2.VideoCapture(str(filename))
    frame_ids = np.unique(np.asarray(frame_ids, dtype=int))
    if len(frame_ids) < 3:
        raise ValueError("need three independent reference frames")
    votes = []
    for idx in frame_ids[
        np.linspace(0, len(frame_ids) - 1, min(15, len(frame_ids))).astype(int)
    ]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"missing reference frame {idx} in {filename}")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (1, 100, 75), (35, 255, 255))
        orange = cv2.dilate(orange, np.ones((15, 15), np.uint8))
        votes.append((frame.max(axis=2) < 100) & (orange == 0))
    cap.release()
    dark = (np.mean(votes, axis=0) >= 0.60).astype(np.uint8) * 255
    # Exclude an LK half-window around each stationary edge.
    return cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))


def mark_mask(frame, c, r, hardware=None):
    yy, xx = np.ogrid[: frame.shape[0], : frame.shape[1]]
    disk = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) < (0.93 * r) ** 2
    # The ink is dark reddish brown. Exclude the nearly black gripper and pale background.
    blue, green, red = cv2.split(frame.astype(np.float32))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = disk & (hsv[:, :, 1] > 125) & (hsv[:, :, 0] < 32)
    if orange.sum() < 100:
        return np.zeros(disk.shape, np.uint8)
    limit = np.median(red[orange]) * 0.66
    ink = (
        disk
        & (red < limit)
        & (red > 35)
        & (red > 1.6 * blue + 6)
        & (red > 1.25 * green + 5)
    ).astype(np.uint8) * 255
    # Require bright orange neighbours; a dark shaft or hand at the boundary must not seed points.
    bright = (
        disk & (red > limit + 20) & (red > 1.6 * blue + 6) & (hsv[:, :, 0] < 32)
    ).astype(np.uint8)
    ink[cv2.blur(bright.astype(np.float32), (13, 13)) < 0.26] = 0
    if hardware is not None:
        ink[hardware != 0] = 0
    return ink


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    archive = {}
    for name in (LIFTED, RIGHT, SIDE, DIAGONAL):
        directory, t, xy, det = source(name)
        cap = cv2.VideoCapture(str(directory / "wrist.mp4"))
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(t):
            raise ValueError("timestamp/video length mismatch")
        hardware = fixed_dark_mask(directory / "wrist.mp4", np.flatnonzero(t > 3.15))
        rng = np.random.default_rng(962)
        ids = np.flatnonzero((t >= -0.55) & (t < 3.1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(ids[0]))
        rows = []
        prev = None
        for j in ids:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("incomplete archived video")
            if det[j, 3] <= 0:
                prev = None
                continue
            measured = silhouette(
                frame, (det[j, :2] + 1) * [frame.shape[1] / 2, frame.shape[0] / 2], rng
            )
            if measured is None:
                prev = None
                continue
            c, r, ell, support = measured
            mask = mark_mask(frame, c, r, hardware)
            # Track corners that survive a forward/backward check on the printed region.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            pts = cv2.goodFeaturesToTrack(
                gray,
                60,
                0.025,
                3,
                mask=cv2.dilate(mask, np.ones((3, 3), np.uint8)),
                blockSize=5,
            )
            pairs = []
            if prev is not None and prev[1] is not None:
                last, pt = prev
                kwargs = {"winSize": (13, 13), "maxLevel": 2}
                dest, s1, _ = cv2.calcOpticalFlowPyrLK(last, gray, pt, None, **kwargs)
                back, s2, _ = cv2.calcOpticalFlowPyrLK(gray, last, dest, None, **kwargs)
                near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
                for a, b, d, k, h in zip(
                    pt[:, 0], dest[:, 0], back[:, 0], s1[:, 0], s2[:, 0], strict=True
                ):
                    bx, by = np.rint(b).astype(int)
                    if (
                        k
                        and h
                        and np.linalg.norm(a - d) < 0.65
                        and 0 <= bx < gray.shape[1]
                        and 0 <= by < gray.shape[0]
                        and near[by, bx]
                        and not hardware[by, bx]
                        and not hardware[tuple(np.rint(a).astype(int)[::-1])]
                    ):
                        pairs.append([*map(float, a), *map(float, b)])
            prev = (gray, pts)
            rows.append(
                {
                    "i": int(j),
                    "t": float(t[j]),
                    "center_px": c.tolist(),
                    "radius_px": r,
                    "ellipse": ell,
                    "support": support,
                    "xy_mm": xy[j].tolist() if np.isfinite(xy[j]).all() else None,
                    "mark_pixels": int(np.count_nonzero(mask)),
                    "pairs": pairs,
                }
            )
        cap.release()
        archive[name] = {
            "source": str(directory.relative_to(RAW)),
            "occluder_filter": "same-video independent dark reference",
            "sha256": hashlib.sha256(
                (directory / "wrist.mp4").read_bytes()
            ).hexdigest(),
            "frames": rows,
        }
    (out / "observations.json").write_text(
        json.dumps(archive, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
