"""Fit image-to-tray coordinates on nine labeled points; reserve all diagonal placements."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from wrist_silhouette import sphere_image

ROOT = Path(__file__).resolve().parent
GROUPS = ("20261126-round2", "20261126-round2-five")


def features(circles, model):
    x, y, r = np.atleast_2d(circles).T
    if model == "size":
        return np.column_stack([(x-320)/r, 1/r, np.ones(len(x))])
    if model == "center":
        return np.column_stack([x, y, np.ones(len(x))])
    return np.column_stack([(x-320)/r, (y-240)/r, 1/r, np.ones(len(x))])


def evaluate(root):
    rows = []
    for group in GROUPS:
        for source in sorted((root/group).glob("*/sample.json")):
            sample = json.loads(source.read_text())
            target = sample["summary"]["target_cm"]
            circles = []
            for i, s in enumerate(sample["samples"]):
                if s["seen"]:
                    image = cv2.imread(str(source.with_name(f"{i:02}.png")))
                    circle = sphere_image(image, [s["x"], s["y"], 0, 1])
                    if circle is not None:
                        circles.append(circle)
            rows.append(dict(group=group, name=source.parent.name, frames=len(sample["samples"]),
                             seen=len(circles), target_cm=target,
                             circle=np.median(circles, axis=0).tolist() if circles else None))
    train = [r for r in rows if r["group"] == GROUPS[0] and r["target_cm"] is not None]
    test = [r for r in rows if r["group"] == GROUPS[1] and r["target_cm"] is not None]
    if len(train) != 9 or len(test) != 5:
        raise ValueError("Nine training points and five independent placements are required")
    measured = 10 * np.array([r["target_cm"] for r in train])
    results = {}
    for name in ("size", "center", "sphere"):
        x = features([r["circle"] for r in train], name)
        val = features([r["circle"] for r in test], name)
        leave_out = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            fit = np.linalg.lstsq(x[keep], measured[keep], rcond=None)[0]
            leave_out.append(np.linalg.norm(x[i]@fit - measured[i]))
        fit = np.linalg.lstsq(x, measured, rcond=None)[0]
        errors = np.linalg.norm(val@fit - 10*np.array([r["target_cm"] for r in test]), axis=1)
        results[name] = dict(weights=fit.tolist(), leave_one_point_out_mean_mm=float(np.mean(leave_out)),
                             validation_mm=errors.tolist(), validation_mean_mm=float(errors.mean()))
    selected = min(results, key=lambda k: results[k]["leave_one_point_out_mean_mm"])
    return dict(points=rows, models=results, selected_by_training_points=selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.write_text(json.dumps(evaluate(args.source), indent=2, allow_nan=False) + "\n")
