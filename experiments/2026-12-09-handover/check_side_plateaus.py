"""Cross-check the two off-center rests in real_160015 using the fixed side camera.

Run with the repository and experiments/2026-12-02-retention on PYTHONPATH.
The image crops and jaw anchor refer to this recording's 640x480 camera placement.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from check_outline_grade import correspondences, pose_error, recover
from fit_fan_outline import RIM, forward, locate, solve


# Each interval is hand-clear and the ball is resting on the fan.
WINDOWS = ((1., 4.), (13., 15.), (18.4, 20.))
GRIP = (201, 203)


def ball_center(image):
    hsv = cv2.cvtColor(image[170:255, 190:315], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 165, 149), (31, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = [c for c in contours if 400 < cv2.contourArea(c) < 1650]
    if len(candidates) != 1:
        raise ValueError("expected one unoccluded orange ball")
    points = candidates[0][:, 0, :].astype(float)
    low, high = points.min(0), points.max(0)
    radius = (high[0] - low[0]) / 2
    seed = np.r_[low + radius, radius]
    # Use the lateral arcs. The ball casts an orange shadow below its silhouette.
    arc = points[(abs(points[:, 0] - seed[0]) > .65 * radius)
                 & (abs(points[:, 1] - seed[1]) < .92 * radius)]
    if len(arc) < 23:
        raise ValueError("insufficient lateral ball edges")
    fit = least_squares(lambda p: np.linalg.norm(arc - p[:2], axis=1) - p[2],
                        seed, loss="cauchy", f_scale=.85)
    if not 13 < fit.x[2] < 21 or np.mean(abs(fit.fun) < 1.5) < .65:
        raise ValueError("inconsistent circular silhouette")
    return fit.x + (190, 170, 0)


def rim_points(ref):
    crop = ref[188:269, 165:353]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, (203, 107, 120), (255, 132, 148))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = max(contours, key=cv2.contourArea)[:, 0, :] + [165, 188]
    x, y = (edge - [260, 230]).T
    radial = np.hypot(x / 87, y / 36)
    # Remove the white jaw, table and clipped crop boundaries.
    kept = (abs(x) < 89) & (abs(y) < 39) & (.84 < radial) & (radial < 1.13)
    kept &= (x > 29) | ((x > -38) & (y > 18)) | ((x < -57) & (abs(y) < 15))
    return edge[kept][::2]


def match_patch(first, second, x, y):
    half, search = 4, 10
    template = first[y-half:y+half+1, x-half:x+half+1]
    width = half + search
    region = second[y-width:y+width+1, x-width:x+width+1]
    similarity = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(similarity)
    # A short segment of the outline can slide along itself with high
    # correlation. Reject matches with a second, comparably good alignment.
    cv2.circle(similarity, (u, v), 2, -1., -1)
    if score - similarity.max() < .04:
        score = 0.
    return x + u - search, y + v - search, score


def match_landmarks(ref, frame, circles, pose, focal):
    mask = np.zeros(ref.shape[:2], np.uint8)
    rim = np.rint(forward(RIM, pose, focal)).astype(np.int32)
    cv2.fillPoly(mask, [rim], 255)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    cv2.circle(mask, GRIP, 21, 0, -1)
    for x, y, r in circles:
        cv2.circle(mask, (round(x), round(y)), int(np.ceil(r + 6)), 0, -1)
    # Match small ink patches locally. Keep only mutually consistent distinct
    # matches; large pyramid windows also pick up the moving ball and its shadow.
    a, b = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (ref, frame))
    points = cv2.goodFeaturesToTrack(a, 400, .009, 3, mask=mask)
    if points is None:
        raise ValueError("no visible fan landmarks")
    src, dst = [], []
    for u, v in np.rint(points[:, 0, :]).astype(int):
        x, y, score = match_patch(a, b, u, v)
        back_x, back_y, reverse = match_patch(b, a, x, y)
        if min(score, reverse) > .84 and np.hypot(u-back_x, v-back_y) <= 1.5:
            src.append([u, v])
            dst.append([x, y])
    return np.asarray(src), np.asarray(dst)


def estimates(ref, frame, circles, edge, focal):
    pose, _, rim_error = solve(edge, focal, grip=np.asarray(GRIP),
                               translation=[-74, -15, 1.15*focal])
    src, dst = match_landmarks(ref, frame, circles, pose, focal)
    if len(src) < 12:
        raise ValueError("too few independent ink features")
    xyz = recover(src, pose, focal)
    ref_normal = Rotation.from_rotvec(pose[:3]).as_matrix()[:, 2]
    origin = locate(circles[0][None, :], pose, focal)[0][0]
    groups = (src[:, 0] // 6 + src[:, 1] // 5) % 4
    results = []
    for group in range(4):
        train = groups != group
        if (~train).sum() < 3:
            continue
        fit = least_squares(pose_error, pose, args=(xyz[train], focal, dst[train]),
                            loss="soft_l1", f_scale=.4, x_scale=[1, 1, 1, 40, 40, 100])
        check = forward(xyz[~train], fit.x, focal) - dst[~train]
        error = float(np.sqrt(np.mean(np.sum(check**2, axis=1))))
        if error > 1.5:
            continue
        normal = Rotation.from_rotvec(fit.x[:3]).as_matrix().T @ ref_normal
        uphill = np.degrees(np.arcsin(np.clip(normal[:2], -1., 1.)))
        position = locate(circles[1][None, :], fit.x, focal)[0][0]
        results.append(dict(held_group=group, held_landmark_rmse_px=error, displacement_mm=(position-origin).tolist(),
                            uphill_deg=uphill.tolist()))
    return dict(focal_px=focal, held_rim_rmse_px=rim_error, n_matches=len(src), folds=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.log) as log:
        times = np.load(args.trial / "side_host_s.npy") - log["start_host_s"]
        wrist = [np.median(log["est"][(log["frame_s"] >= a) & (log["frame_s"] < b), :2],
                           axis=0)*80 for a, b in WINDOWS]
    windows = [[] for _ in WINDOWS]
    cap = cv2.VideoCapture(str(args.trial / "side.mp4"))
    try:
        for stamp in times:
            ok, frame = cap.read()
            if not ok:
                raise OSError("short side video")
            for window, (a, b) in zip(windows, WINDOWS, strict=True):
                if a <= stamp < b:
                    window.append(frame)
    finally:
        cap.release()
    images = [np.median(window, axis=0).astype(np.uint8) for window in windows]
    circles = [ball_center(im) for im in images]
    stability = []
    for window, circle in zip(windows, circles, strict=True):
        motion = []
        for frame in window:
            try:
                center = ball_center(frame)
            except ValueError:
                continue
            motion.append(np.linalg.norm(center[:2] - circle[:2]))
        stability.append(dict(valid=len(motion), frames=len(window),
                              p90_deviation_px=float(np.percentile(motion, 90)) if motion else None))
    background = np.zeros(images[0].shape[:2], np.uint8)
    background[:105, 340:] = 255
    edge = rim_points(images[0])
    data = []
    for k in (1, 2):
        a, b = correspondences(images[0], images[k], background, 5)
        checks = [estimates(images[0], images[k], (circles[0], circles[k]), edge, f)
                  for f in (350., 400., 450., 520.)]
        data.append(dict(interval_s=WINDOWS[k], side_frames=len(windows[k]),
                         background_median_motion_px=float(np.median(np.linalg.norm(b-a, axis=1))),
                         wrist_radius_mm=float(np.linalg.norm(wrist[k])),
                         wrist_displacement_mm=(wrist[k]-wrist[0]).tolist(), checks=checks))
    args.output.write_text(json.dumps(dict(windows_s=WINDOWS, circles_px=np.asarray(circles).tolist(),
                                           wrist_start_mm=wrist[0].tolist(), circle_stability=stability,
                                           plateaus=data), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
