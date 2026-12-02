"""Compare transferred planar displacements to independent apparent ball-size measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from measure_printed_spin import sphere_center


def measure(record):
    rows = record["rows"]
    uv = np.array([r["circle"] for r in rows])
    xy = np.array([r["xy_mm"] for r in rows])
    start, end = np.triu_indices(len(rows), 1)
    distance = np.linalg.norm(xy[end] - xy[start], axis=1)
    keep = distance >= 30
    start, end, distance = start[keep], end[keep], distance[keep]
    estimates = []
    for focal in (400, 520, 650, 800):
        for offset in (-1, 0, 1):
            centers = np.array(
                [
                    sphere_center(
                        {"center_px": c[:2], "radius_px": c[2] + offset}, focal
                    )
                    for c in uv
                ]
            )
            delta = centers[end] - centers[start]
            estimates.append(
                {
                    "focal_px": focal,
                    "radius_offset_px": offset,
                    "median_camera_xy_over_transferred": float(
                        np.median(np.linalg.norm(delta[:, :2], axis=1) / distance)
                    ),
                    "median_camera_xyz_over_transferred": float(
                        np.median(np.linalg.norm(delta, axis=1) / distance)
                    ),
                    "first_to_last_xyz_mm": float(
                        np.linalg.norm(centers[-1] - centers[0])
                    ),
                }
            )
    return {
        "frames": [r["i"] for r in rows],
        "pairs_over_30mm": len(distance),
        "first_to_last_transferred_mm": float(np.linalg.norm(xy[-1] - xy[0])),
        "sensitivity": estimates,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out
    records = json.loads((out / "side-paths.json").read_bytes())["records"]
    results = {name: measure(record) for name, record in records.items()}
    (out / "side-distance.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
