"""Compare first-frame and third-frame action from the identical simulated launch."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_printed_axes import paired_axes
from fit_outline_paths import PREVIOUS
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import EDGE
from train_printed_feedback import spec


def main(out, workers):
    held = json.loads((out / "held.json").read_bytes())
    fit = json.loads((out / "mixtures.json").read_bytes())
    geometry = json.loads((out / "outline-fit.json").read_bytes())
    side = json.loads((PREVIOUS / "side-paths.json").read_bytes())
    model = held["models"][0]
    cases = []
    for r in held["cases"]:
        c = r["anchor"]
        if r["model"] != model or c["count"] != 1:
            continue
        n = c["name"]
        xy = np.array(geometry["records"][n][str(geometry["focal_px"])]["xy_mm"])
        rows = side["records"][n]["rows"]
        t = np.array([rr["t"] for rr in rows])
        now = c.get("receipt_s", c.get("receipt_after_enter"))
        near = np.sort(np.argsort(abs(t - now))[:3])
        v = np.polyfit(t[near] - now, xy[near], 1)[0]
        pos = np.array(c["seen_xy"][-1]) + 0.04 * v
        alt = dict(
            c,
            velocity=v.tolist(),
            position=pos.tolist(),
            radius=float(np.linalg.norm(pos)),
            velocity_source="side",
            latent_side_frames=[rows[j]["i"] for j in near],
        )
        for anchor in (dict(c, velocity_source="wrist"), alt):
            cases.append((anchor, fit["models"][model], model, r["spin"], r["delay"]))
    save(out / "timing-inputs.json", {"model": model, "cases": spec(cases)})
    cfg = json.loads((out / "brake.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    rows = paired_axes(cases, cfg, workers, reference=base, wait_frames=3)
    write_rows(out / "timing-axes.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
