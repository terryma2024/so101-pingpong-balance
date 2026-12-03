"""Measure tray rotation relative to wrist readback in three synchronized empty-fan sweeps."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from fit_fan_outline import CENTER, RIM, forward, solve
from scipy.spatial.transform import Rotation

BASE = Path("outputs/wrist-response")
MOVIES = (
    "full-roll-dT0mPw/full-ramp",
    "relevel-hB3oUo/midpoint-ramp",
    "relevel-hB3oUo/roll-ramp",
)


def matches(im0, im, pts):
    opt = {
        "winSize": (15, 15),
        "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.005),
    }
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(im0, im, pts, None, **opt)
    back, ret, _ = cv2.calcOpticalFlowPyrLK(im, im0, nxt, None, **opt)
    good = (
        (status[:, 0] != 0)
        & (ret[:, 0] != 0)
        & (np.linalg.norm(back[:, 0] - pts[:, 0], axis=1) < 0.4)
    )
    return nxt[:, 0], good


def track(path):
    movie = path.with_name(path.name + "-side.mp4")
    stamps = path.with_name(path.name + "-side-stamps.npy")
    signal = path.with_suffix(".npz")
    t = np.load(stamps)
    with np.load(signal) as z:
        ts = z["host_s"]
        enc = z["present_raw"]
        phase = z["phase"]
        goal = z["goal_raw"]
    # Use the actual camera arrival times, not nominal video FPS.
    idx = np.flatnonzero((t >= ts[0]) & (t <= ts[-1]))
    ref = int(idx[0])
    cap = cv2.VideoCapture(str(movie))
    assert len(t) == int(cap.get(7))
    cap.set(1, ref)
    ok, im = cap.read()
    assert ok
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    roi = gray[93:193, 228:471]
    mask = cv2.morphologyEx(
        np.uint8(roi > 201) * 255, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    uv = max(contours, key=cv2.contourArea)[:, 0, :] + [228, 93]
    uv = uv[(uv[:, 0] > 300) | (uv[:, 1] > 122) | (uv[:, 0] < 244)][::2]
    mask0 = np.zeros_like(gray)
    cv2.drawContours(
        mask0,
        [max(contours, key=cv2.contourArea) + np.array([[[228, 93]]], dtype=np.int32)],
        -1,
        255,
        -1,
    )
    mask0 = cv2.erode(mask0, np.ones((9, 9), np.uint8))
    mask0[:116, :298] = 0
    pts = cv2.goodFeaturesToTrack(gray, 230, 0.003, 3, mask=mask0, blockSize=3)
    bg = np.zeros_like(gray)
    bg[6:90, 405:635] = 255
    bg[275:450, 170:540] = 255
    bg[8:73, 3:150] = 255
    bg_pts = cv2.goodFeaturesToTrack(gray, 160, 0.01, 6, mask=bg)
    assert len(pts) > 28 and len(bg_pts) > 30
    traj = []
    cap.set(1, ref)
    for j in idx:
        ok, im = cap.read()
        assert ok
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        q, good = matches(gray, g, pts)
        b, valid = matches(gray, g, bg_pts)
        affine, inlier = cv2.estimateAffinePartial2D(
            b[valid], bg_pts[valid, 0], method=cv2.RANSAC, ransacReprojThreshold=0.55
        )
        assert affine is not None and inlier.sum() > 25
        stable = cv2.transform(q[:, None, :], affine)[:, 0]
        traj.append(
            (
                int(j),
                stable,
                good,
                float(np.median(np.linalg.norm(b[valid] - bg_pts[valid, 0], axis=1))),
            )
        )
    cap.release()
    opt = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (movie, stamps, signal)
    }
    return gray, uv, pts[:, 0], traj, t, ts, enc, goal, phase, opt


def solve_video(data, focal, grip_x, subset="all", robust=True):
    _, uv, pts, traj, t, ts, enc, goal, phase, _ = data
    pose, _, held = solve(uv, focal, np.array([grip_x, 108]))
    rot = Rotation.from_rotvec(pose[:3]).as_matrix()
    rays = np.c_[(pts - CENTER) / focal, np.ones(len(pts))]
    dot = rot[:, 2] @ pose[3:]
    obj = (rays * (dot / (rays @ rot[:, 2]))[:, None] - pose[3:]) @ rot
    obj[:, 2] = 0
    mat = np.array([[focal, 0.0, CENTER[0]], [0.0, focal, CENTER[1]], [0.0, 0.0, 1.0]])
    # Sort across the width so that each holdout contains both print regions.
    check = np.zeros(len(pts), bool)
    check[np.argsort(pts[:, 0])[::4]] = True
    rr = []
    for j, p, good, bg in traj:
        fit = good & ~check
        if subset == "print":
            fit &= (
                (pts[:, 0] > 260)
                & (pts[:, 0] < 430)
                & (pts[:, 1] > 121)
                & (pts[:, 1] < 157)
            )
        ok, rvec, tvec = cv2.solvePnP(
            obj[fit],
            p[fit].astype(float),
            mat,
            None,
            pose[:3].copy(),
            pose[3:].copy(),
            True,
        )
        assert ok and fit.sum() > 20 and (good & check).sum() > 5
        if robust:
            # Reject inconsistent optical tracks using training-feature residuals alone.
            # The reserved image points are kept for reporting on every frame.
            for _ in range(2):
                proj = forward(obj, np.r_[rvec.ravel(), tvec.ravel()], focal)
                err = np.linalg.norm(proj - p, axis=1)
                mid = np.median(err[fit])
                use = fit & (err <= max(0.25, mid + 3 * np.median(abs(err[fit] - mid))))
                if use.sum() < 15:
                    break
                ok, rvec, tvec = cv2.solvePnP(
                    obj[use], p[use].astype(float), mat, None, rvec, tvec, True
                )
                assert ok
        rot1 = Rotation.from_rotvec(rvec.ravel()).as_matrix()
        angles = np.rad2deg(np.arcsin(np.clip(rot[:, 2] @ rot1[:, :2], -1, 1)))
        pred = forward(obj, np.r_[rvec.ravel(), tvec.ravel()], focal)
        err = np.linalg.norm(pred - p, axis=1)
        i = int(np.abs(ts - t[j]).argmin())
        rr.append(
            {
                "frame": j,
                "time_s": float(t[j] - t[traj[0][0]]),
                "encoder": int(enc[i]),
                "goal": int(goal[i]),
                "phase": str(phase[i]),
                "roll_deg": angles[0],
                "pitch_axis_deg": angles[1],
                "held_rms_px": float(np.mean(err[check & good] ** 2) ** 0.5),
                "background_px": bg,
                "encoder_age_s": float(abs(ts[i] - t[j])),
            }
        )
    # Fit an intercept separately per film to absorb its unknown initial grade.
    x = np.array([r["encoder"] for r in rr]) * 360 / 4095
    y = np.array([r["roll_deg"] for r in rr])
    slope, intercept = np.polyfit(x - x[0], y, 1)
    by = {}
    for ph in dict.fromkeys(r["phase"] for r in rr):
        sel = np.array([r["phase"] == ph for r in rr])
        if np.ptp(x[sel]) < 0.55:
            continue
        by[ph] = float(np.polyfit(x[sel] - x[0], y[sel], 1)[0])
    return {
        "subset": subset,
        "robust": robust,
        "focal": focal,
        "grip_x": grip_x,
        "reference_pose": pose.tolist(),
        "n_points": len(pts),
        "rim_held_px": held,
        "gain": slope,
        "intercept_deg": intercept,
        "rmse_deg": float(np.mean((y - (intercept + slope * (x - x[0]))) ** 2) ** 0.5),
        "phase_slopes": by,
        "rows": rr,
    }


def main(out):
    cv2.setNumThreads(1)
    results = {}
    panels = []
    for name in MOVIES:
        data = track(BASE / name)
        fits = [
            solve_video(data, f, g)
            for f, g in ((450, 280), (350, 280), (550, 280), (450, 275), (450, 285))
        ]
        fits.extend(
            [
                solve_video(data, 450, 280, "print"),
                solve_video(data, 450, 280, robust=False),
            ]
        )
        mainfit = fits[0]
        image = cv2.cvtColor(data[0], cv2.COLOR_GRAY2BGR)
        rim = np.rint(forward(RIM, mainfit["reference_pose"], 450)).astype(np.int32)
        cv2.polylines(image, [rim], True, (255, 95, 8), 1)
        for pt in np.rint(data[2]).astype(int):
            cv2.circle(image, tuple(pt), 1, (40, 40, 220), -1)
        for pt in data[1]:
            cv2.circle(image, tuple(pt), 1, (35, 150, 35), -1)
        panels.append(image[88:196, 221:474])
        results[name] = {
            "sha256": data[-1],
            "reference_frame": data[3][0][0],
            "primary": mainfit,
            "sensitivity": [
                {k: v for k, v in a.items() if k != "rows"} for a in fits[1:]
            ],
        }
    assert cv2.imwrite(str(out / "roll-video-registration.jpg"), np.vstack(panels))
    (out / "roll-video.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
