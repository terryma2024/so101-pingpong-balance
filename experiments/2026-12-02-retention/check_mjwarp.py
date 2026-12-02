"""Pair CPU MuJoCo and MJWarp trajectories on identical releases and frozen gains."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import HZ
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv, RobustPulseController
from sim.train_retention_pulse import outcome


def trace(source, gains, backend):
    batch = WarpRelease(source, 1) if backend == "mjwarp" else None
    world = batch.worlds[0] if batch else source
    controller = RobustPulseController(gains)
    positions = []
    while True:
        a = (0, 0) if world.hold_reason else controller.step(world.obs())
        pulse = controller.started == world.tick
        if batch:
            batch.step([a], [pulse])
            done = batch.done[0]
        else:
            _, _, fall, timeout, _ = world.step(a, start_pulse=pulse)
            done = fall or timeout
        positions.append(world.truth[-1].copy())
        if done:
            return outcome(world), np.array(positions)


def compare(policy):
    cases = [
        (
            "level",
            {
                "group": "nominal",
                "grade_deg": [0, 0],
                "start_mm": [0, 0],
                "velocity_mm_s": [0, 0],
            },
        ),
        (
            "moving",
            {"group": "repeatability", "start_mm": [12, 4], "velocity_mm_s": [-18, 34]},
        ),
        (
            "slippery",
            {
                "group": "slippery",
                "start_mm": [18, 2],
                "velocity_mm_s": [32, -16],
                "slip_patch": [18, 2, 14, 0.3, 0.55],
            },
        ),
        (
            "warp",
            {
                "group": "warp",
                "profile": "tip-low",
                "start_mm": [0, 12],
                "velocity_mm_s": [0, 0],
            },
        ),
        (
            "combined",
            {
                "group": "combined",
                "profile": "right-low",
                "start_mm": [15, 4],
                "velocity_mm_s": [24, 24],
                "contact": Contact(0.04, 0.0003, 0.0008),
            },
        ),
        (
            "edge-nudge",
            {
                "group": "nominal",
                "grade_deg": [-4, -3],
                "start_mm": [35, 8],
                "velocity_mm_s": [15, 0],
                "nudge": [0.2, 40, 10],
            },
        ),
    ]
    raw = policy.read_bytes()
    config = json.loads(raw)
    if config["kind"] != "robust-launch-pulse-v1":
        raise ValueError("expected robust pulse policy")
    source = PulseEnv(measured_domain=True, mirrored_profiles=True)
    rows = []
    try:
        for i, (name, options) in enumerate(cases):
            times, tracks = {}, []
            for backend in ("cpu", "mjwarp"):
                source.reset(seed=10411 + i, options=dict(options, horizon=6))
                times[backend], track = trace(source, config["gains"], backend)
                tracks.append(track)
            # Compare simultaneous samples only while both episodes still earn retention time.
            ticks = int(np.floor(min(r["time_s"] for r in times.values()) * HZ + 1e-8))
            errors = np.linalg.norm(tracks[0][:ticks] - tracks[1][:ticks], axis=1)
            rows.append(
                dict(
                    case=name,
                    seed=10411 + i,
                    **times,
                    paired_ticks=ticks,
                    max_xy_difference_mm=float(errors.max()),
                    rms_xy_difference_mm=float(np.sqrt(np.mean(errors**2))),
                )
            )
    finally:
        source.close()
    return {
        "policy": policy.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(compare(args.policy), indent=2, allow_nan=False) + "\n"
    )
