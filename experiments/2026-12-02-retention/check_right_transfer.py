"""Blind fixed-wrist transfer to a separately driven ball and a separate tilted release."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_interior_tilt import collect
from recorded_takeover import CAMERA_DELAY
from right_side_paths import EARLY, GRADE
from rolling_video import DATA
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR


def held_records(out):
    side = json.loads((out / "side-paths.json").read_bytes())
    records = {}
    for n in (EARLY, GRADE):
        item = side["records"][n]
        with np.load(DATA / (n + ".npz")) as z:
            if n == EARLY:
                wt = z["wrist_host_s"] - z["action_start_host_s"]
                xy = z["wrist_silhouette_mm"]
                mt = z["host_s"] - z["action_start_host_s"]
                valid = (mt >= 0.80) & (mt <= item["fall_receipt_s"][1])
                if np.ptp(z["present"][valid]) or np.ptp(z["pitch_present"][valid]):
                    raise ValueError(
                        "wrist moved during independent fixed-wrist replay"
                    )
                q = z["launch_q_deg"].copy()
                q[4] += (z["present"][valid][0] - z["launch_raw"]) * 360 / 4095
                clear = 0.80
            else:
                wt, xy, q = z["wrist_s"], z["wrist_mm"], z["q"]
                clear = json.loads((DATA / "center-grade-transfer.json").read_bytes())[
                    "cases"
                ][-1]["release_relative_to_enter_s"]
        good = np.flatnonzero((wt - CAMERA_DELAY >= clear) & np.isfinite(xy).all(1))
        prefix = good[:3]
        now = wt[prefix[-1]]
        velocity = np.polyfit(wt[prefix] - now, xy[prefix], 1)[0]
        pos = xy[prefix[-1]] + CAMERA_DELAY * velocity
        clock = side["wrist_minus_side_time_s"] - CAMERA_DELAY
        support = np.array(item["fall_receipt_s"]) + clock - now
        sr = [r for r in item["rows"] if 0 < r["t"] + clock - now <= support[0] + 1e-7]
        # Preserve cross-camera residuals including absolute offset on the held trials.
        records[n] = {
            "q": q.tolist(),
            "pos": pos.tolist(),
            "v": velocity.tolist(),
            "times": [r["t"] + clock - now for r in sr],
            "xy": [r["xy_mm"] for r in sr],
            "bounds": support.tolist(),
            "horizon": float(support[1] + 1.5),
            "wrist_prefix_s": wt[prefix].tolist(),
            "receipt_s": float(now),
        }
    return records


def main(out, workers):
    fit = json.loads((out / "fit.json").read_bytes())
    old = PRIOR.parent / "printed-spin6"
    prev = json.loads((old / "refinement.json").read_bytes())
    wrist = json.loads((old / "closest-holdout.json").read_bytes())["model"]
    models = {i: fit["models"][i] for i in fit["accepted"]}
    models["wrist-track"] = prev["models"][wrist]
    rec = held_records(out)
    rows = collect(
        [(i, n, s) for i in models for n in rec for s in (0, 1)], rec, models, workers
    )
    scores = {}
    for i in models:
        score = {}
        for n, r in rec.items():
            sub = [rr for rr in rows if rr["id"] == i and rr["record"] == n]
            lo, hi = r["bounds"]
            for b in ("cpu", "gpu"):
                ys = [rr[b] for rr in sub]
                duration = float(np.mean([v["duration"] for v in ys]))
                score[n + "/" + b] = {
                    "mean_s": duration,
                    "timing_pass": bool(
                        all(v["fell"] for v in ys) and lo - 0.5 <= duration <= hi + 0.5
                    ),
                    "rmse_mm": float(np.mean([v["rmse"] for v in ys])),
                }
        scores[i] = score
    write_rows(out / "independent-physics.jsonl.gz", rows)
    save(
        out / "independent-physics.json",
        {
            "records": rec,
            "scores": scores,
            "passed_both": [
                i
                for i, r in scores.items()
                if all(c["timing_pass"] for c in r.values())
            ],
        },
    )
    print(
        "passed",
        [
            (i, r)
            for i, r in scores.items()
            if all(c["timing_pass"] for c in r.values())
        ][:2],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
