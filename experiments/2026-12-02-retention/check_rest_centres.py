"""Estimate stationary ball centres from the upper/side silhouette and compare with the archived wrist camera."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from fit_fan_outline import locate
from moving_side_observation import FOLDERS
from outline_observation import CENTER, wrist_metric
from right_side_paths import DATA, EARLY, RAW
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


def limb(img, circle, focal, pose):
    centre = np.array(circle[:2])
    radius = circle[2]
    angle = np.arange(72) * 2 * np.pi / 72
    rays = np.column_stack([np.cos(angle), np.sin(angle)])
    # The lower arc shares the orange ball's shadow and the dark fan printing.
    rays = rays[rays[:, 1] < 0.55]
    rr = radius + np.linspace(-4.5, 4.5, 91)
    uv = centre + rays[:, None] * rr[None, :, None]
    strip = cv2.remap(
        img, uv[:, :, 0].astype("f"), uv[:, :, 1].astype("f"), cv2.INTER_LINEAR
    ).astype(float)
    # Signed chroma drop across the orange boundary is stable across light and dark backgrounds.
    chroma = strip[:, :, 2] - strip[:, :, 0]
    grad = -gaussian_filter1d(chroma, 7.5, axis=1, order=1) / 0.1
    peak = grad[:, 5:-5].argmax(axis=1) + 5
    ii = np.arange(len(rays))
    ok = (grad[ii, peak] > 7) & (peak > 6) & (peak < 84)
    rad = rr[peak]
    points = centre + rays[ok] * rad[ok, None]
    if len(points) < 12:
        raise ValueError("too few ball boundary points")
    # Perspective stretches a sphere's silhouette along its radial image direction.
    off = (centre - CENTER) / focal
    metric = np.linalg.inv(np.eye(2) + np.outer(off, off))

    def err(p, xy):
        d = xy - p[:2]
        return np.sqrt(np.einsum("ij,jk,ik->i", d, metric, d)) - p[2]

    train = np.flatnonzero(ok) % 3 != 1
    original = np.r_[centre, radius]
    fit = least_squares(
        err, original, args=(points[train],), loss="soft_l1", f_scale=0.35
    )
    baseline = original.copy()
    baseline[2] += np.median(err(baseline, points[train]))
    stats = lambda par: float(np.sqrt(np.mean(err(par, points[~train]) ** 2)))

    def physical(xy):
        _, apparent = locate(np.array([[*xy, radius]]), pose, focal)
        minor = apparent[0] / (1 + np.sum(((xy - CENTER) / focal) ** 2)) ** 0.25
        return np.r_[xy, minor]

    known = least_squares(
        lambda xy: err(physical(xy), points[train]),
        centre,
        loss="soft_l1",
        f_scale=0.35,
    )
    fixed = physical(known.x)
    return (
        fit.x.tolist(),
        fixed.tolist(),
        {
            "rays": len(points),
            "held_rays": int(sum(~train)),
            "old_px": stats(baseline),
            "fit_px": stats(fit.x),
            "fixed_px": stats(fixed),
            "known_minus_fit_radius_px": float(fixed[2] - fit.x[2]),
        },
    )


def main(out):
    root = out.parent
    old = json.loads((root / "outline-control6/outline-fit.json").read_bytes())
    side = json.loads((root / "moving-roll6/moving-side.json").read_bytes())
    pose = json.loads((root / "outline-control6/relative-grade.json").read_bytes())[
        EARLY
    ]["fits"][0]["pose"]
    mapping = dict(
        old["wrist_maps"][EARLY],
        rotation=cv2.Rodrigues(np.array(pose[:3]))[0].tolist(),
        translation=pose[3:],
    )
    report = {}
    for n, folder in FOLDERS.items():
        with np.load(DATA / (n + ".npz")) as z:
            motor = z["host_s"] - z["action_start_host_s"]
            quiet = (motor >= -0.90) & (motor < 0)
            if any(
                np.ptp(z[key][quiet]) != 0
                for key in ("present", "pitch_present", "goal", "pitch_goal")
            ):
                raise ValueError("wrist was moving")
            wt = z["wrist_host_s"] - z["action_start_host_s"] - 0.04
            valid = (
                (wt >= -0.9)
                & (wt < -0.05)
                & np.isfinite(z["wrist_silhouette_mm"]).all(axis=1)
            )
            wrist = wrist_metric(z["wrist_silhouette_mm"][valid], mapping)
            times = wt[valid]
        rows = [r for r in side[n]["rows"] if -0.9 <= r["t"] - 0.04 < -0.05]
        cap = cv2.VideoCapture(str(RAW / folder / "side.mp4"))
        measures = []
        for r in rows:
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, im = cap.read()
            if not ok:
                raise ValueError("missing side frame")
            c, fixed, quality = limb(
                im, r["circle"], old["focal_px"], np.asarray(r["pose"])
            )
            xy = locate(np.array([c]), np.asarray(r["pose"]), old["focal_px"])[0][0]
            known = locate(np.array([fixed]), np.asarray(r["pose"]), old["focal_px"])[
                0
            ][0]
            measures.append(
                {
                    "frame": r["frame"],
                    "t": r["t"] - 0.04,
                    "old": r["xy"],
                    "limb": xy.tolist(),
                    "physical": known.tolist(),
                    "fixed_circle": fixed,
                    "circle": c,
                    "quality": quality,
                }
            )
        cap.release()
        centres = {}
        for label, lo, hi in (("early", -0.9, -0.4), ("late", -0.4, -0.05)):
            rr = [r for r in measures if lo <= r["t"] < hi]
            for method in ("old", "limb", "physical"):
                centres[method + "-" + label] = np.median(
                    [v[method] for v in rr], axis=0
                ).tolist()
            centres["wrist-" + label] = np.median(
                wrist[(times >= lo) & (times < hi)], axis=0
            ).tolist()
        report[n] = {
            "side_frames": measures,
            "wrist_xy": wrist.tolist(),
            "wrist_t": times.tolist(),
            "centres": centres,
        }
    (out / "rest-centres.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
