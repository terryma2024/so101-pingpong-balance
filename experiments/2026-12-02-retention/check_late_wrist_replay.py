"""Replay later measured wrist commands preceded by a quiet ball and wrist."""

import argparse
import gzip
import json

import numpy as np
from check_gpu_rolling_models import PRIOR, STUDY
from check_gpu_wrist_tracks import replay
from current_motion_fit import DATA, recordings

from sim.retention_env import COUNT


def quiet_windows(name, launch, roll_gain=1.0):
    with np.load(DATA / (name + ".npz")) as tape:
        origin = tape["action_start_host_s"]
        times = tape["host_s"] - origin
        frames = tape["frame_host_s"] - origin
        positions = tape["xy_mm"]
        enc = np.column_stack([tape["present"], tape["pitch_present"]])
        goals = np.column_stack([tape["goal"], tape["pitch_goal"]])
        launch_counts = tape.get("launch_roll_pitch_counts", launch["enc"][0])
    last = -10
    for index in np.flatnonzero(np.any(np.diff(goals, axis=0), axis=1)) + 1:
        onset = times[index]
        if onset < 1.5 or onset - last < 2.05 or times[-1] < onset + 1.5:
            continue
        wrist_before = enc[(times >= onset - 0.55) & (times < onset)]
        keep = (frames >= onset - 0.5) & (frames <= onset + 1.5)
        f, xy = frames[keep] - onset, positions[keep]
        if len(f) < 2 or not len(wrist_before):
            continue
        unique = np.r_[True, np.diff(f) > 0]
        f, xy = f[unique], xy[unique]
        before = xy[f < 0]
        if (
            len(before) < 6
            or len(f) - len(before) < 18
            or np.any(~np.isfinite(xy))
            or np.any(np.diff(f) <= 0)
            or np.max(np.diff(f)) > 0.15
            or f[0] > -0.39
            or f[-1] < 1.39
            or np.any(np.ptp(wrist_before, axis=0) > 1)
        ):
            continue
        start = np.median(before, axis=0)
        if (
            np.max(np.linalg.norm(before - start, axis=1)) > 1.5
            or np.linalg.norm(start) >= 60
        ):
            continue
        last = onset
        # replay() applies recorded motion relative to the beginning of its pre-roll.
        initial_enc = np.array([np.interp(onset - 0.5, times, axis) for axis in enc.T])
        q = np.array(launch["q"]).copy()
        q[[4, 3]] += (
            np.degrees(COUNT) * (initial_enc - launch_counts) * [roll_gain, 1.0]
        )
        yield (
            onset,
            {
                "q": q,
                "t": times - onset,
                "enc": enc,
                "hold": goals[index - 1],
                "start_mm": start,
                "camera_s": f,
                "camera_mm": xy,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", action="store_true")
    args = parser.parse_args()
    folder = STUDY / "evaluation/center-recovery/rolling-window"
    eligible = {1317, 1318, 730, 1194}
    gains = (1.0,)
    if args.bank:
        with gzip.open(folder / "physics-transfer.json.gz") as stream:
            eligible.update(
                r["model"] for r in json.load(stream)["models"] if r["compatible"]
            )
        gains = (0.92, 1.0, 1.17)
    with gzip.open(PRIOR / "refined/sweep.json.gz") as stream:
        params = {
            r["id"]: r["physics"]
            for r in json.load(stream)["candidates"]
            if r["id"] in eligible
        }
    rows = []
    for name, launch in recordings().items():
        for gain in gains:
            for onset, clip in quiet_windows(name, launch, gain):
                for row in replay(clip, params, roll_angle_gain=gain):
                    rows.append(
                        dict(
                            row,
                            tape=name,
                            gain=gain,
                            command_s=onset,
                            start_mm=clip["start_mm"].tolist(),
                            end_mm=clip["camera_mm"][-1].tolist(),
                        )
                    )
    path = folder / (
        "late-wrist-bank.json.gz" if args.bank else "late-wrist-replay.json.gz"
    )
    path.write_bytes(gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
