"""Predict a held-out camera interval on the measured right-low surface from a short prefix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv
from sim.retention_surface import measured_profile


def extract(directory, *, side_review=False):
    if side_review:
        meta = json.loads((directory / "paired-release-analysis.json").read_text())[
            "trials"
        ]
        checks = meta
    else:
        checks = json.loads((directory / "velocity-check.json").read_text())["trials"]
        meta = json.loads((directory / "lateral-comparison.json").read_text())["trials"]
    clips = []
    for trial, check in zip(meta, checks, strict=True):
        repeat = trial["repeat"]
        (folder,) = (directory / f"repeat-{repeat:02}").glob("release-stationary-*")
        with (
            np.load(folder / "release-pose.npz") as pose,
            np.load(folder / "capture.npz") as cap,
        ):
            ids = check["wrist_frames"]
            if side_review:
                since_enter = cap["wrist_host_s"] - cap["manual_done_host_s"]
                ids = [
                    i
                    for i in ids
                    if since_enter[i] >= max(trial["release_rel_enter_s"])
                ]
            det = cap["det"][ids]
            if repeat != check["repeat"] or not np.all(det[:, 3] > 0):
                raise ValueError("capture does not match the reviewed frame list")
            coords = (
                np.c_[det[:, :2], np.ones(len(ids))] @ pose["centroid_homography"].T
            )
            xy = 10 * (
                coords[:, :2] / coords[:, 2:] + [0, pose["centroid_w_offset_cm"]]
            )
            stamps = cap["wrist_host_s"][ids]
            clips.append(
                {
                    "clip": folder.name,
                    "sha256": {
                        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                        for name in ("capture.npz", "release-pose.npz")
                    },
                    "frames": ids,
                    "joints_deg": trial["measured_deg"],
                    "time_s": (stamps - stamps[0]).tolist(),
                    "xy_mm": xy.tolist(),
                }
            )
    return clips


def predict(env, opt, v, times):
    env.reset(seed=1, options=dict(opt, velocity_mm_s=v))
    xy = [env.initial_xy.copy()]
    while (len(xy) - 1) / 30 < max(times):
        _, _, fell, _, _ = env.step((0, 0))
        if fell:
            raise RuntimeError("ball fell within forecast window")
        xy.append(env.truth[-1].copy())
    if np.max(abs(env.enc - env.start)) > 1e-8:
        raise RuntimeError("wrist moved in fixed-pose replay")
    times_sim = np.arange(len(xy)) / 30
    return np.column_stack(
        [np.interp(times, times_sim, axis) for axis in np.array(xy).T]
    )


def fixed_pose_options(clip, shape, contact, spin, relief_scale):
    measured = clip.get("measured_profile", "right-low")
    chord = float(shape == measured + "-chord")
    grade, _ = measured_profile(measured, 0, 0)
    return {
        "group": "warp",
        "joints_deg": clip["joints_deg"],
        "profile": measured if shape else None,
        "chord_fraction": chord,
        "profile_scale": relief_scale,
        "shape": [0, 0, 0],
        "grade_deg": grade,
        "contact": Contact(*contact),
        "spin_ratio": spin,
        "start_mm": clip["xy_mm"][0],
        "hold_counts": [2089, 2344],
        "start_counts": [2089, 2344],
    }


def fit_launch_velocity(env, opt, t, xy, count):
    # The actual five-axis pose sets geometry. Identical internal readback/targets keep it fixed.
    def residual(vel):
        return (predict(env, opt, vel, t[:count])[1:] - xy[1:count]).ravel()

    v = np.polyfit(t[:count], xy[:count], 1)[0]
    for _ in range(8):
        error = residual(v)
        jac = np.column_stack(
            [(residual(v + dx) - residual(v - dx)) / 0.5 for dx in 0.25 * np.eye(2)]
        )
        step = np.linalg.lstsq(jac, -error, rcond=None)[0]
        for factor in (1, 0.5, 0.25, 0.125):
            test = v + factor * step
            try:
                trial = residual(test)
            except RuntimeError as exc:
                if str(exc) != "ball fell within forecast window":
                    raise
                continue
            if np.linalg.norm(trial) < np.linalg.norm(error) - 0.0001:
                v = test
                break
        else:
            break
    return v


def compare(env, clip, shape, contact, spin, count, relief_scale):
    t, xy = np.array(clip["time_s"]), np.array(clip["xy_mm"])
    opt = fixed_pose_options(clip, shape, contact, spin, relief_scale)

    v = fit_launch_velocity(env, opt, t, xy, count)
    last = count - 1
    when = t[last] + 0.15
    if when > t[-1]:
        raise ValueError("no fully observed forecast")
    real = [np.interp(when, t, col) for col in xy.T] - xy[last]
    delta = np.diff(predict(env, opt, v, [t[last], when]), axis=0)[0]
    return {
        "clip": clip["clip"],
        "profile": shape,
        "contact": contact,
        "spin_ratio": spin,
        "fit_frames": count,
        "relief_scale": relief_scale,
        "v_mm_s": v.tolist(),
        "sim_delta_mm": delta.tolist(),
        "real_delta_mm": real.tolist(),
        "error_mm": (delta - real).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.extract:
        args.clips.write_text(json.dumps(extract(args.extract), indent=2) + "\n")
    clips = json.loads(args.clips.read_text())
    env = RetentionEnv()
    try:
        result = [
            compare(env, clip, shape, [mu, drag, 0.0008], spin, count, relief_scale)
            for clip in clips
            for shape in (None, "right-low", "right-low-chord")
            for relief_scale in ((0.5, 0.75, 1.0, 1.25, 1.5) if shape else (1.0,))
            for count in (2, 3)
            for mu in (0.04, 0.06)
            for drag in (0.00030, 0.00035)
            for spin in (0, 1)
        ]
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()
