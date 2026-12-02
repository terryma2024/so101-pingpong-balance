"""Compare causal wrist velocity windows with stationary and independently tracked tray-relative data."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from outline_observation import wrist_metric
from train_camera_feedback import save
from train_return_axis import read

from sim.retention_env import DATA


def estimates(time, xy, side=None):
    windows = []
    for n in (2, 3, 4):
        for end in range(n, len(time) + 1):
            s = slice(end - n, end)
            t = time[s]
            if not np.all((np.diff(t) >= 0.035) & (np.diff(t) <= 0.16)):
                continue
            if side is not None and not np.isfinite(side[s]).all():
                continue
            weights = t - t.mean()

            weights /= weights @ weights

            windows.append(
                {
                    "frames": n,
                    "t": float(t[-1]),
                    "wrist": (weights @ xy[s]).tolist(),
                    "side": None if side is None else (weights @ side[s]).tolist(),
                }
            )
    return windows


def values(group, key, n):
    return np.array(
        [r[key] for rows in group.values() for r in rows if r["frames"] == n]
    )


def align(wt, st, side):
    aligned = np.full((len(wt), 2), np.nan)
    for j, t in enumerate(wt):
        k = np.searchsorted(st, t)
        if 0 < k < len(st) and st[k] - st[k - 1] <= 0.14:
            frac = (t - st[k - 1]) / (st[k] - st[k - 1])
            aligned[j] = side[k - 1] + frac * (side[k] - side[k - 1])
    return aligned


def fixed_wrist(out, outline):
    # Track the supported hand-clear ball in two stationary-wrist recordings.
    from right_side_paths import GRADE, RIGHT, SOURCES

    calibration = read(out.parent / "right-takeover6/side-paths.json")
    result = {}
    for name in (RIGHT, GRADE):
        rows = calibration["records"][name]["rows"]
        st = np.array([r["t"] for r in rows])
        side = np.array(outline["records"][name][str(outline["focal_px"])]["xy_mm"])
        with np.load(DATA / (name + ".npz")) as z:
            wt, raw = z["wrist_s"], z["wrist_mm"]
        mask = (
            (wt - 0.04 >= SOURCES[name][-1])
            & (wt <= st[-1])
            & np.isfinite(raw).all(axis=1)
        )
        wt = wt[mask]
        xy = wrist_metric(raw[mask], outline["wrist_maps"][name])
        aligned = align(wt - calibration["wrist_minus_side_time_s"], st, side)
        outside = np.flatnonzero(np.linalg.norm(xy, axis=1) >= 40)
        end = int(outside[0]) if len(outside) else len(wt)
        result[name] = {
            "used_to_fit_camera_map": name == calibration["selection_record"],
            "before_40mm": estimates(wt[:end], xy[:end], aligned[:end]),
            "entire_supported_track": estimates(wt, xy, aligned),
        }
    save(out / "fixed-camera-windows.json", result)


def main(out):
    baseline = {}
    for name in ("nov30-right-return-real", "nov30-direct-right-real"):
        with np.load(DATA / (name + ".npz")) as z:
            idx = z["phase"] == "baseline"
            t, xy = z["frame_host_s"][idx], z["xy_mm"][idx]
        idx = np.r_[True, np.diff(t) > 0] & np.isfinite(xy).all(axis=1)
        baseline[name] = estimates(t[idx] - t[idx][0], xy[idx])
    measured = {}
    crossings = {}
    prior = out.parent / "outline-control6"
    early = "center-early-real"
    pose = read(prior / "relative-grade.json")[early]["fits"][0]["pose"]
    outline = read(prior / "outline-fit.json")
    fixed_wrist(out, outline)
    mapping = dict(
        outline["wrist_maps"][early],
        rotation=cv2.Rodrigues(np.array(pose[:3]))[0],
        translation=pose[3:],
    )
    for name, data in read(out.parent / "moving-roll6/moving-side.json").items():
        stop = read(DATA / (name + ".json"))["live_stop_s"]
        with np.load(DATA / (name + ".npz")) as z:
            wt = z["wrist_host_s"] - z["action_start_host_s"]
            raw = z["wrist_silhouette_mm"]
        idx = (wt >= 0) & (wt < stop) & np.isfinite(raw).all(axis=1)
        wt, xy = wt[idx], wrist_metric(raw[idx], mapping)
        rows = [r for r in data["rows"] if r["t"] < stop]
        st, side = np.array([r["t"] for r in rows]), np.array([r["xy"] for r in rows])
        aligned = align(wt, st, side)
        measured[name] = estimates(wt, xy, aligned)
        crossings[name] = []
        for j, start in enumerate(wt):
            if start + 8 / 30 > stop or not np.isfinite(aligned[j]).all():
                continue
            ids = np.flatnonzero(
                (wt > start)
                & (wt <= start + 8 / 30)
                & (np.abs(xy[:, 0] - xy[j, 0]) >= 0.6)
            )
            row = {
                "start_s": float(start),
                "after_s": None,
                "wrist_dx": None,
                "side_dx": None,
            }
            if len(ids):
                k = ids[0]
                row.update(
                    after_s=float(wt[k] - start),
                    wrist_dx=float(xy[k, 0] - xy[j, 0]),
                    side_dx=float(aligned[k, 0] - aligned[j, 0])
                    if np.isfinite(aligned[k, 0])
                    else None,
                )
            crossings[name].append(row)
    save(out / "real-camera-crossings.json", crossings)
    save(out / "real-camera-windows.json", {"stationary": baseline, "moving": measured})
    summary = {}
    for n in (2, 3, 4):
        zero = np.abs(values(baseline, "wrist", n))
        w, v = values(measured, "wrist", n), values(measured, "side", n)
        use = np.abs(v) > 15
        summary[n] = {
            "static_n": len(zero),
            "moving_n": len(w),
            "stationary_abs_p95_mm_s": np.quantile(zero, 0.95, axis=0).tolist(),
            "moving_median_abs_error_mm_s": np.median(np.abs(w - v), axis=0).tolist(),
            "side_above_15": use.sum(axis=0).tolist(),
            "sign_agrees_above_15": ((w * v > 0) & use).sum(axis=0).tolist(),
        }
    save(out / "real-camera-summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
