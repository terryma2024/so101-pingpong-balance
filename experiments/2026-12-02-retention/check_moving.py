"""Repeat the public fixed-pose contact qualification inside the actual RL environment."""

import json

from qualify_contact import cases, profiles

from sim.retention_env import RetentionEnv


def replay():
    env = RetentionEnv()
    rows = []
    try:
        for name, joints, start, velocity, horizon, bounds in cases():
            for family, contact in profiles():
                if family != "breakaway":
                    continue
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
                        },
                    )
                    while True:
                        _, _, fall, timeout, _ = env.step([0.0, 0.0])
                        if fall or timeout:
                            break
                    rows.append(
                        {
                            "name": name,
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
    print(json.dumps(replay(), indent=2, allow_nan=False))
