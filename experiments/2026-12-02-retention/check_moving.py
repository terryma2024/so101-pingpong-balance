"""Repeat the public fixed-pose contact qualification inside the actual RL environment."""

import argparse
import json

from qualify_contact import cases, profiles

from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv


def replay(mobile=False):
    env = RetentionEnv()
    rows = []
    try:
        for name, joints, start, velocity, horizon, bounds in cases():
            if mobile:
                bank = [
                    (Contact(mu, roll, threshold), tilt)
                    for mu in (0.04, 0.08)
                    for roll, threshold, tilt in (
                        (0.0002, 0.00035, 0.0),
                        (0.0003, 0.00045, 0.35),
                    )
                ]
            else:
                bank = [
                    (contact, 0.0)
                    for family, contact in profiles()
                    if family == "breakaway"
                ]
            for contact, tilt in bank:
                for spin in [1.0] if bounds is None else [0.0, 1.0]:
                    env.reset(
                        seed=3,
                        options={
                            "group": "nominal",
                            "joints_deg": joints,
                            "start_mm": start,
                            "velocity_mm_s": velocity,
                            "spin_ratio": spin,
                            "horizon": horizon,
                            "contact": contact,
                            "lateral_grade_offset": tilt,
                        },
                    )
                    while True:
                        _, _, fall, timeout, _ = env.step([0.0, 0.0])
                        if fall or timeout:
                            break
                    rows.append(
                        {
                            "name": name,
                            "lateral_grade_offset": tilt,
                            "contact": vars(contact),
                            "spin": spin,
                            "retained_s": env.fall_s,
                            "horizon_s": horizon,
                            "observed_bounds": None
                            if bounds is None
                            else bounds.tolist(),
                        }
                    )
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mobile", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(args.mobile), indent=2, allow_nan=False))
