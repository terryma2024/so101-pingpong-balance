"""Characterize the observed deadband and the direction of first ball motion across launches."""
import argparse
import json
from pathlib import Path

import numpy as np

from rolling_bias_transfer import track
from servo_brake_transfer import BALL_TRIALS

ROOT = Path(__file__).resolve().parent
COUNT = 360/4095


def evaluate():
    with np.load(ROOT/"launch-empty-path.npz") as empty:
        phases = {}
        for name in dict.fromkeys(empty["phase"]):
            mask = empty["phase"] == name
            t = empty["t"][mask]
            goal = empty["goal"][mask]
            enc = empty["present"][mask]
            moved = np.flatnonzero(enc != enc[0])
            phases[str(name)] = dict(first_encoder=int(enc[0]), last_encoder=int(enc[-1]),
                                     last_goal=int(goal[-1]), encoder_span_degrees=float(np.ptp(enc)*COUNT),
                                     duration_s=float(t[-1]-t[0]),
                                     first_changed_goal=int(goal[moved[0]]) if len(moved) else None)
    trials = {}
    for name in (*BALL_TRIALS, "near-threshold-active", "launch-feedback-first",
                 "launch-feedback-stall", "launch-feedback-dwell"):
        with np.load(ROOT/f"{name}.npz") as data:
            origin = data["action_start_host_s"]
            wt, xy = track(data, "wrist_detection", origin)
            mt = data["host_s"] - origin
            end = mt[data["phase"] == "observe"][0]
            base = np.median(xy[(wt > -2) & (wt < 0)], axis=0)
            active = (mt >= 0) & (mt < end)
            inside = (wt >= 0) & (wt < end)
            delta = xy[inside] - base
            outside = np.linalg.norm(delta, axis=1) > 3
            sustained = np.flatnonzero(outside[:-1] & outside[1:])
            first = int(sustained[0]) if len(sustained) else None
            trials[name] = dict(initial_encoder=int(data["launch_raw"]), peak_encoder=int(max(data["present"][active])),
                                first_sustained_3mm_s=float(wt[inside][first]) if first is not None else None,
                                first_change_mm=delta[first].tolist() if first is not None else None)
    return dict(empty=phases, loaded=trials,
                release_condition="Trials differ in clamping, position, pitch and command history. The low-start trials establish observed direction, not a universal static threshold.",
                next_empty_setup="Reach encoder near 2080 on the empty fan, then bring the roll holding register to 2082 and verify that the measured angle stays put. This retains command headroom to 2102 without an initial downward motion under the ball.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(), indent=2, allow_nan=False) + "\n")
