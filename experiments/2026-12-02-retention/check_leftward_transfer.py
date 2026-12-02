"""Compare the original velocity brake on leftward entries at old and newly extracted archived handoff times."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from fit_rolling_paths import PREVIOUS
from recorded_takeover import DATA, records
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE, PRIOR
from train_handoff_travel import group
from train_return_axis import read
from train_rolling_feedback import variant


def other_clips():
    clips = {}
    for path in sorted(DATA.glob("*.npz")):
        if path.stem.startswith("nov30") or path.stem in (
            "center-early-real",
            "center-step-real",
        ):
            continue
        with np.load(path) as z:
            required = {
                "pitch_goal",
                "xy_mm",
                "frame_host_s",
                "action_start_host_s",
                "pitch_present",
                "present",
                "host_s",
                "goal",
                "launch_q_deg",
            }
            if not required.issubset(z.files):
                continue
            t = z["host_s"] - z["action_start_host_s"]
            f = z["frame_host_s"] - z["action_start_host_s"]
            xy = z["xy_mm"]
            mask = (
                (f >= -0.5)
                & (f <= -0.32)
                & np.r_[True, np.diff(f) > 0]
                & np.isfinite(xy).all(1)
            )
            initial = (t >= -0.5) & (t <= 0)
            motor = np.column_stack((z["present"], z["pitch_present"]))
            if (
                mask.sum() >= 2
                and np.any(initial)
                and not np.any(np.ptp(motor[initial], axis=0))
            ):
                clips[path.stem] = {
                    "enc": [motor[initial][0].tolist()],
                    "q": z["launch_q_deg"].tolist(),
                    "start_mm": np.median(xy[mask], axis=0).tolist(),
                }
    return clips


def main(out, workers, conservative, baseline):
    if baseline:
        group(
            out,
            "simple-brake-right",
            479983,
            [0, 2, 5],
            "wrist-late",
            480,
            "mixed",
            {
                "original-brake": read(EDGE),
                "incumbent": read(
                    out.parent / "wrist-response6/moving-entry-policy.json"
                ),
                "entry-brake": read(out / "entry-brake-policy.json"),
            },
            60,
            workers,
        )
        return
    original = read(out / "pulse-ready-policy.json")
    new = dict(original, leftward_entry_brake=True)
    tag = "conservative" if conservative else "leftward"
    if conservative:
        incumbent = read(out.parent / "wrist-response6/moving-entry-policy.json")
        new = dict(incumbent, prefer_ready_pulse=True, leftward_entry_brake=True)
        save(out / "entry-brake-policy.json", new)
    else:
        save(out / "directional-brake-policy.json", new)
    models = read(PRIOR / "selection-490097.json")["reserved_physics"]
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        bank = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    original_times = {
        (r["name"], r["time"]) for r in read(PREVIOUS / "takeover-states.json")
    }
    radii = (3.0, 7.0, 14.0, 20.0, 26.0)
    other = other_clips()
    candidates = records(PREVIOUS, radii=radii) + records(
        None, clips=other, radii=radii
    )
    anchors = {}
    for c in candidates:
        anchors.setdefault((c["name"], c["time"]), c)
    pol = [("pulse-ready", original), ("leftward", new), ("original-brake", read(EDGE))]
    if conservative:
        pol = [
            ("incumbent", incumbent),
            ("entry-brake", new),
            ("original-brake", read(EDGE)),
        ]
    rng = np.random.default_rng(893269 if conservative else 720347)
    cases = []
    info = []
    for k, c in anchors.items():
        category = (
            "additional-record"
            if k[0] in other
            else "original-time"
            if k in original_times
            else "new-time"
        )
        for j, model in enumerate(models):
            for spin in (0, 1):
                item = variant(c, rng)
                delay = (j + spin + 1) % 3
                cases.append((item, bank[model], model, spin, delay))
                info.append(
                    {
                        "source": k[0],
                        "time": k[1],
                        "radius": c["radius"],
                        "set": category,
                        "model": model,
                        "spin": spin,
                        "delay": delay,
                        "position": item["position"],
                        "velocity": item["velocity"],
                        "window": item["window"],
                        "seed": item["camera_seed"],
                    }
                )
    save(out / f"{tag}-inputs.json", {"checked_files": list(other), "cases": info})
    rows = []
    for i in range(0, len(cases), 12):
        part = paired(cases[i : i + 12], pol, 60, workers)
        rows.extend(dict(info[i + j // len(pol)], **r) for j, r in enumerate(part))
    write_rows(out / f"{tag}-transfer-60.jsonl.gz", rows)
    if conservative:
        group(
            out,
            "conservative-right",
            258637,
            [0, 2, 5],
            "wrist-late",
            480,
            "fitted",
            {"incumbent": incumbent, "entry-brake": new},
            60,
            workers,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--conservative", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.conservative, a.baseline)
