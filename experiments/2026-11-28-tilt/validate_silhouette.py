"""Check the session-zero-relative observer across brightness changes and real movements."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from silhouette_calibration import ROOT, features
from wrist_silhouette import sphere_image


def extract(folder, origin, start, end):
    with np.load(folder / "capture.npz") as data:
        t = data["wrist_host_s"] - origin
        keep = np.flatnonzero((t >= start) & (t <= end))
        det = data["det"][keep]
    cap = cv2.VideoCapture(str(folder / "wrist.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(keep[0]))
    circles, elapsed, brightness = [], [], []
    try:
        for row in det:
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame in {folder}")
            before = time.perf_counter()
            center = sphere_image(frame, row)
            elapsed.append((time.perf_counter() - before) * 1000)
            circles.append([np.nan]*3 if center is None else center)
            brightness.append(frame[:95, :190].mean())
    finally:
        cap.release()
    return t[keep], np.array(circles), det, np.array(elapsed), brightness


def inspect(calibration, reference, recordings, archive):
    model = calibration["selected_by_training_points"]
    weights = np.array(calibration["models"][model]["weights"])
    with np.load(reference) as z:
        original_h = z["centroid_homography"]
        zero = np.median(z["centered_centroid_uw_cm"][z["t"] > z["t"][-1]-1], axis=0)
        offset = z["centroid_w_offset_cm"]
    report, traces = {}, {}
    for name, folder, start, end, kind in recordings:
        with np.load(folder / ("capture.npz" if kind in ("center", "held_center") else "motor.npz")) as z:
            if kind == "center":
                origin = z["wrist_host_s"][-1]
            elif kind == "held_center":
                origin = z["manual_done_host_s"]
            elif kind == "active":
                origin = float((folder/"activation-host-s").read_text())
                end = z["host_s"][z["phase"] == "observe"][0] - origin
            else:
                origin = z["host_s"][0]
        t, circles, det, ms, light = extract(folder, origin, start, end)
        xy = features(circles, model) @ weights
        if kind == "center":
            new_zero = np.nanmedian(xy, axis=0)
        xy -= new_zero
        uv = np.c_[det[:, :2], np.ones(len(t))] @ original_h.T
        old = 10 * (uv[:, :2]/uv[:, 2:] + [0, offset] - zero)
        old[det[:, 3] == 0] = np.nan
        baseline = t < 0 if kind == "active" else np.ones(len(t), bool)
        row = {}
        for key, path in (("ordinary", old), ("sphere", xy)):
            base = np.nanmedian(path[baseline], axis=0)
            dev = np.linalg.norm(path[baseline] - base, axis=1)
            valid = np.isfinite(path).all(axis=1)
            row[key] = dict(baseline_mm=base.tolist(), in_baseline_max_radius_from_median_mm=float(np.nanmax(dev)),
                            valid=int(valid.sum()), frames=len(path),
                            last_valid_s=float(t[valid][-1]), delta_at_last_frame_mm=(path[valid][-1] - base).tolist())
        row.update(mean_background_intensity=float(np.mean(light)), processing_ms_p95=float(np.percentile(ms, 95)))
        report[name] = row
        traces.update({name+"_t": t, name+"_circle": circles, name+"_ordinary_mm": old, name+"_sphere_mm": xy})
    np.savez_compressed(archive, **traces)
    report["same_placement_bright_dark_shift_mm"] = {
        k: float(np.linalg.norm(np.array(report["bright"][k]["baseline_mm"]) - report["dark"][k]["baseline_mm"]))
        for k in ("ordinary", "sphere")}
    report["session_zero_model_mm"] = new_zero.tolist()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("center", "repeat", "blocked", "moving", "stationary", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    sets = [("zero", a.center, -1., 0., "center"), ("independent_center", a.repeat, 0., 8., "held_center"),
            ("bright", a.blocked/"left-active", 0., 3., "read"),
            ("dark", a.blocked/"left-settled", 0., 40., "read"),
            ("moving", a.moving, -2., 0., "active"), ("stationary", a.stationary, -2., 0., "active")]
    result = inspect(json.loads((ROOT/"silhouette-calibration.json").read_text()), a.blocked/"preloaded.npz",
                     sets, a.out.with_suffix(".npz"))
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
