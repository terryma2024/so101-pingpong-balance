"""Read the hand-clear rightward release and form causal controller observations."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from recorded_takeover import CAMERA_DELAY
from rolling_video import DATA, RAW, RIGHT
from train_camera_feedback import save
from train_empty_level import PRIOR, archive


@lru_cache(maxsize=1)
def source():
    review = json.loads((DATA / "nov30-retention-fall-review.json").read_bytes())[
        "trials"
    ]["right"]
    old = PRIOR.parent / "printed-spin6"
    rows = json.loads((old / "observations.json").read_bytes())[RIGHT]
    radius = json.loads((old / "radius-track.json").read_bytes())["tracks"][RIGHT]
    origin = review["fixed_hold_forecast"]["start_s"]
    t = np.array([r["t"] for r in rows["frames"]]) + origin
    xy = np.array([r["xy_mm"] or [np.nan, np.nan] for r in rows["frames"]])
    reconstructed = np.array(radius["position"])
    np.testing.assert_allclose(t - origin, radius["time"])
    return review, rows, t, xy, reconstructed, archive()[RIGHT]


def anchor(count, method, window=3, *, equal_latency=False, camera_seed=731027):
    rev, rows, t, xy, restored, opt = source()
    clear = rev["release_relative_enter_s"][1]
    # Treat side receipt as a conservative known-clear instant. Equal optical
    # latencies in the two cameras would make one earlier wrist frame usable.
    valid = np.flatnonzero(
        (t - (0 if equal_latency else CAMERA_DELAY) >= clear)
        & np.isfinite(xy).all(axis=1)
    )[:count]
    if len(valid) != count or count < window or window < 3:
        raise ValueError("insufficient hand-clear frames")
    stamp = t[valid] - t[valid[-1]]
    measured = xy[valid]
    points = measured if method == "centroid" else restored[valid]
    v = np.polyfit(stamp[-window:], points[-window:], 1)[0]
    start = opt["start_counts"]
    goal = opt["hold_counts"]
    pos = measured[-1] + CAMERA_DELAY * v
    return {
        "name": RIGHT,
        "q": opt["joints_deg"],
        "initial": start,
        "motor": start,
        "goal": goal,
        "radius": float(np.linalg.norm(pos)),
        "position": pos.tolist(),
        "velocity": v.tolist(),
        "seen_t": (stamp - CAMERA_DELAY).tolist(),
        "received_t": stamp.tolist(),
        "seen_xy": measured.tolist(),
        "motor_t": [float(stamp[0]), 0.0],
        "motor_xy": [start, start],
        "goal_xy": [goal, goal],
        "warm_ticks": int(-stamp[0] * 30),
        "camera_seed": camera_seed,
        "window": window,
        "method": method,
        "frames": [rows["frames"][j]["i"] for j in valid],
        "equal_latency": equal_latency,
        "receipt_after_enter": float(t[valid[-1]]),
    }


def evidence(out):
    rev, rows, *_ = source()
    caps = cv2.VideoCapture(str(RAW / rows["source"] / "side.mp4"))
    panels = []
    with np.load(RAW / rows["source"] / "capture.npz") as z:
        times = z["side_host_s"] - z["marker_host_s"]
    for i in (551, 552, 553, 560, 580, 584):
        caps.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = caps.read()
        if not ok:
            raise ValueError("missing archived side frame")
        pic = f[36:206, 234:445].copy()
        cv2.putText(
            pic,
            f"#{i}   {times[i]:+.2f} s",
            (4, 17),
            0,
            0.46,
            (35, 190, 35),
            1,
            cv2.LINE_AA,
        )
        panels.append(pic)
    caps.release()
    cv2.imwrite(
        str(out / "right-release.jpg"),
        np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]),
    )
    save(
        out / "release.json",
        {
            "source": rows["source"],
            "wrist_sha256": rows["sha256"],
            "side": rev,
            "anchors": [
                anchor(count, m, equal_latency=e)
                for count in (3, 4, 5, 6)
                for m in ("centroid", "radius")
                for e in (False, True)
            ],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    evidence(a.out)
