"""Recheck individual wrist-image correspondences against dark fixtures in independent reference frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from measure_printed_spin import camera
from moving_side_observation import FOLDERS, STEP
from moving_spin import observations, solve
from rolling_video import DATA, LIFTED, RAW, RIGHT, fixed_dark_mask, source


def panel(filename, idx, center, points, mask, label):
    cap = cv2.VideoCapture(str(filename))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"missing frame {idx}")
    y, x = np.rint(center[::-1]).astype(int)
    x, y = np.clip(x, 90, img.shape[1] - 90), np.clip(y, 85, img.shape[0] - 85)
    if mask is not None:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (250, 170, 0), 1)
    for pt in points:
        cv2.circle(
            img, tuple(np.rint(pt).astype(int)), 3, (10, 255, 45), 1, cv2.LINE_AA
        )
    img = cv2.resize(img[y - 85 : y + 85, x - 90 : x + 90], (252, 238))
    img = cv2.copyMakeBorder(img, 29, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(
        img, f"{label}  #{idx}", (5, 20), 0, 0.48, (255, 255, 255), 1, cv2.LINE_AA
    )
    return img


def main(out):
    filename = RAW / FOLDERS[STEP] / "wrist.mp4"
    with np.load(DATA / (STEP + ".npz")) as z:
        elapsed = z["wrist_host_s"] - z["action_start_host_s"]
        circles = z["wrist_circle_px"]
    ref = np.flatnonzero((elapsed >= 2.1) & (elapsed <= 2.8))
    mask = fixed_dark_mask(filename, ref)
    cal = camera()
    f = cal["f"]
    ids = np.flatnonzero(
        (elapsed >= 0.85) & (elapsed <= 1.45) & np.isfinite(circles).all(1)
    )
    frames = [
        (
            int(j),
            elapsed[j] - 0.04,
            circles[j, :2],
            circles[j, 2],
            np.array(cal["rotation"]),
        )
        for j in ids
    ]
    old, new = [observations(filename, frames, f, m) for m in (None, mask)]
    old = [r for r in old if r[1] >= 0.90 and r[2] <= 1.30]
    new = [r for r in new if r[1] >= 0.90 and r[2] <= 1.30]
    report = {"reference_frames": ref.tolist(), "STEP": {}}
    for name, rr in (("original", old), ("masked", new)):
        report["STEP"][name] = solve(rr, f, 0.90, 1.30)
    report["STEP"]["original_pairs_touching_fixture_mask"] = sum(
        bool(
            mask[tuple(np.rint(r[7]).astype(int)[::-1])]
            or mask[tuple(np.rint(r[6]).astype(int)[::-1])]
        )
        for r in old
    )
    displays = []
    for j in [sorted({r[0] for r in old})[k] for k in (1, -2)]:
        items = []
        for label, idx, points, m in [
            ("STEP original", j, [r[7] for r in old if r[0] == j], None),
            ("STEP screened", j, [r[7] for r in new if r[0] == j], mask),
            ("Fixture reference", int(ref[len(ref) // 2]), [], mask),
        ]:
            items.append(panel(filename, idx, circles[j, :2], points, m, label))
        displays.append(np.hstack(items))
    obs = json.loads((out / "observations.json").read_bytes())
    fits = json.loads((out / "measured-spin.json").read_bytes())
    for n in (LIFTED, RIGHT):
        directory, t, _, _ = source(n)
        fn = directory / "wrist.mp4"
        m = fixed_dark_mask(fn, np.flatnonzero(t > 3.15))
        fit = next(
            row for row in fits[n]["fits"] if row["focal"] is None and row["scale"] == 1
        )
        report[n] = {
            k: fit[k]
            for k in (
                "interval",
                "points",
                "test_points",
                "all_pairs_omega_local",
                "test_rmse_px",
                "stationary_test_rmse_px",
                "fixed_pixel_rmse_px",
                "passes_fixed_and_zero_nulls",
            )
        }
        panels = []
        for i in np.linspace(0, len(fit["frame_ids"]) - 1, 3).astype(int):
            j = fit["frame_ids"][i] + 1
            r = next(r for r in obs[n]["frames"] if r["i"] == j)
            pts = [
                p[2:]
                for p in r["pairs"]
                if n != RIGHT
                or (p[2] >= r["center_px"][0] + 2 and p[3] >= r["center_px"][1] + 1)
            ]
            panels.append(
                panel(
                    fn,
                    j,
                    np.array(r["center_px"]),
                    pts,
                    m,
                    "LIFTED" if n == LIFTED else "RIGHT push",
                )
            )
        displays.append(np.hstack(panels))
    cv2.imwrite(str(out / "ink-audit.jpg"), np.vstack(displays))
    (out / "ink-audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
