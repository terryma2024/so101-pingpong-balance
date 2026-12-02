"""Compare frozen controllers from measured launches; these five releases were used in development."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from qualify_contact import DATA, cases, profiles

from sim.eval_retention import init_worker, run_one

DIRECTORY = Path(__file__).resolve().parent


def launches():
    with np.load(DATA / "nov30-paired-hold-real.npz") as ref:
        observed = ref["launch_q_deg"][[4, 3]]
        target = ref["launch_hold_goal_deg"][[4, 3]]
        start_raw = ref["launch_roll_pitch_counts"]
        hold_raw = [ref["goal"][0], ref["pitch_goal"][0]]
    for name, q, xy, velocity, visible, bounds in cases():
        with np.load(DATA / (name + ".npz")) as z:
            key = next(k for k in ("goal", "hold_goal_deg", "hold_deg") if k in z)
            goal = z[key][[4, 3]]
        start = start_raw + np.rint((q[[4, 3]] - observed) * 4095 / 360)
        hold = hold_raw + np.rint((goal - target) * 4095 / 360)
        valid = (
            2078 <= start[0] <= 2104
            and 2076 <= hold[0] <= 2106
            and 2314 <= hold[1] <= 2354
        )
        for family, contact in enumerate(
            c for kind, c in profiles() if kind == "breakaway"
        ):
            for spin in [0, 1] if bounds is not None else [1]:
                yield {
                    "id": f"{name}-{family}-{spin}",
                    "seed": 92030 + family,
                    "recording": name,
                    "within_controller_window": bool(valid),
                    "observed_lower_or_interval_s": [visible]
                    if bounds is None
                    else bounds.tolist(),
                    "group": "nominal",
                    "moving": bounds is not None,
                    "family": family,
                    "contact": [contact.sliding, contact.rolling, contact.breakaway],
                    "options": {
                        "group": "nominal",
                        "joints_deg": q.tolist(),
                        "start_counts": start.astype(int).tolist(),
                        "hold_counts": hold.astype(int).tolist(),
                        "start_mm": list(xy),
                        "velocity_mm_s": list(velocity),
                        "spin_ratio": spin,
                        "horizon": 60.0,
                    },
                }


if __name__ == "__main__":
    manifest = list(launches())
    policy = DIRECTORY / "policy/seed1.pt"
    jobs = [(case, label) for case in manifest for label in ("fixed", "rule", "ppo-s1")]
    with ProcessPoolExecutor(
        2, initializer=init_worker, initargs=([("ppo-s1", str(policy))],)
    ) as pool:
        rows = list(pool.map(run_one, jobs))
    print(json.dumps({"cases": manifest, "outcomes": rows}, indent=2, allow_nan=False))
