"""Test measured wrist trajectories starting while the ball is already moving outward."""

import gzip
import json

import numpy as np
from check_gpu_rolling_models import PRIOR
from check_gpu_wrist_tracks import replay
from check_slow_ball_recovery import FOLDER
from current_motion_fit import DATA, recordings

from sim.retention_env import COUNT


def moving_windows(name, launch):
    with np.load(DATA / (name + ".npz")) as tape:
        origin = tape["action_start_host_s"]
        t = tape["host_s"] - origin
        f = tape["frame_host_s"] - origin
        xy = tape["xy_mm"]
        phases = tape["phase"]
        enc = np.column_stack([tape["present"], tape["pitch_present"]])
        goal = np.column_stack([tape["goal"], tape["pitch_goal"]])
        launch_counts = tape.get("launch_roll_pitch_counts", launch["enc"][0])
    unique = np.r_[True, np.diff(f) > 0]
    f, xy = f[unique], xy[unique]
    last = -2
    for k in np.flatnonzero(phases[1:] != phases[:-1]) + 1:
        onset = t[k]
        if onset <= 0 or onset - last < 1 or t[-1] < onset + 1:
            continue
        prefix = (f <= onset) & (f >= onset - 0.25)
        future = (f > onset) & (f <= onset + 1)
        if (
            prefix.sum() < 4
            or future.sum() < 12
            or not np.isfinite(xy[prefix | future]).all()
        ):
            continue
        stamps = f[prefix | future]
        if (
            np.max(np.diff(stamps)) > 0.13
            or f[prefix][-1] < onset - 0.09
            or f[future][-1] < onset + 0.90
        ):
            continue
        velocity, start = np.polyfit(f[prefix] - onset, xy[prefix], 1)
        radius = np.linalg.norm(start)
        if radius > 40 or start @ velocity < 3 * max(1, radius):
            continue
        q = np.asarray(launch["q"]).copy()
        q[[4, 3]] += np.degrees(COUNT) * (enc[k] - launch_counts)
        last = onset
        yield (
            onset,
            str(phases[k]),
            {
                "q": q,
                "enc": enc,
                "hold": goal[k],
                "t": t - onset,
                "start_mm": start,
                "velocity_mm_s": velocity,
                "camera_s": f[future] - onset,
                "camera_mm": xy[future],
            },
        )


def main():
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        models = {
            r["id"]: r["physics"]
            for r in json.load(f)["candidates"]
            if r["id"] in (151, 730, 752, 1194, 1317, 1318)
        }
    rows = []
    for name, launch in recordings().items():
        for onset, phase, clip in moving_windows(name, launch):
            for spin in (0, 0.5, 1):
                for r in replay(
                    dict(clip, spin_ratio=spin),
                    models,
                    include_track=True,
                    before=0,
                    after=1,
                ):
                    rows.append(
                        dict(
                            r,
                            tape=name,
                            phase=phase,
                            t=onset,
                            spin=spin,
                            start=clip["start_mm"].tolist(),
                            v=clip["velocity_mm_s"].tolist(),
                            camera_s=clip["camera_s"].tolist(),
                            camera_mm=clip["camera_mm"].tolist(),
                        )
                    )
    (FOLDER / "moving-wrist-replay.json.gz").write_bytes(
        gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
