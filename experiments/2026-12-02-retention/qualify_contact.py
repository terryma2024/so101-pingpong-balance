"""Compare native, constant and speed-dependent rolling resistance against archived holds.

Run from the repository root with PYTHONPATH=. and redirect stdout to a JSON file.
"""
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from sim.env import BalanceEnv
from sim.retention_contact import Contact, held_fan, release

DATA = Path(__file__).resolve().parents[1] / "2026-11-28-tilt"


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def cases():
    quiet = read("nov30-retention-shadow")["recordings"]
    falls = read("nov30-retention-fall-review")["trials"]
    for key, source in (("center-brake-release", "quiet"), ("nov30-brake-release", "quiet"),
                        ("center-brake-push", "right"), ("advanced-preload-push", "diagonal")):
        with np.load(DATA / (key + ".npz")) as z:
            q = z["q"] if "q" in z else z["home_deg"]
            if source == "quiet":
                t, end = quiet[key]["window_s"]
                xy = z["wrist_mm"] if "wrist_mm" in z else z["wrist_xy_mm"]
                prefix = (z["wrist_s"] >= t) & (z["wrist_s"] <= t + .4)
                start = np.median(xy[prefix & np.isfinite(xy).all(axis=1)], axis=0)
                yield key, q, start, np.zeros(2), end - t, None
            else:
                trial = falls[source]
                forecast = trial["fixed_hold_forecast"]
                t = forecast["start_s"]
                bounds = np.array(trial["fall_relative_enter_s"]) - t
                yield key, q, forecast["xy_mm"], forecast["velocity_mm_s"], 60., bounds
    # Separate Nov 28 session. Start after the push, when the hand-clear track was stationary.
    trial = read("pitch-passive-push")
    yield ("pitch-passive-push", np.array(trial["encoder_deg_after"]), trial["post_release_median_mm"],
           np.zeros(2), trial["visible_span_s"], None)


def profiles():
    yield "native", None
    for mu, rolling in itertools.product((.02, .08), (0., .0002, .00045, .0006)):
        yield "constant", Contact(mu, rolling, rolling)
    for mu, rolling in itertools.product((.04, .08, .16), (.00030, .00035, .00040)):
        yield "breakaway", Contact(mu, rolling, .0008)


def main():
    with np.load(DATA / "nov30-height-correction.npz") as z:
        handle, tip, left, right = z["height_handle_tip_left_right_mm"]
        base_grade = np.rad2deg(np.arctan2([right - left, tip - handle], z["span_mm"]))
        base_q = z["base_deg"]
    env = BalanceEnv(tray="fan", wrist_model="my_follower")
    rows = []
    try:
        for name, q, start, velocity, horizon, bounds in cases():
            dq = q - base_q
            grade = base_grade + [dq[4], -sum(dq[1:4])]
            model, basis = held_fan(env, q, grade)
            for family, contact in profiles():
                for spin in ([1.] if bounds is None else [0., 1.]):
                    row = release(model, basis, start, velocity, spin, horizon, contact)
                    rows.append(dict(recording=name, family=family, contact=vars(contact) if contact else None,
                                     grade_deg=grade.tolist(), start_mm=list(start), velocity_mm_s=list(velocity),
                                     spin_ratio=spin, horizon_s=horizon, observed_fall_s=None if bounds is None
                                     else bounds.tolist(), **row))
    finally:
        env.close()
    print(json.dumps(dict(mujoco=mujoco.__version__, time_origin="last clear prefix frame for pushes; "
                          "start of quiet window otherwise", trials=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
