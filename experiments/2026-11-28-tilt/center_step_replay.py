"""Compare the centered transfer trial with its prerelease prediction and screen an earlier brake."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from paired_control_sim import ROOT, episode
from rigid_wrist_replay import evaluate
from servo_brake_transfer import rollout

INITIAL = (-1.96, -2.56)
LIVE = (2066, 0.65, 0.85, 2093)


def servo_error(name, mark, parameters):
    with np.load(ROOT / f"{name}.npz") as z:
        t = z["host_s"] - z[mark]
        keep = (t >= 0) & (t <= 1.8)
        return rollout(t[keep], z["goal"][keep], z["present"][keep], parameters)


def simulate(case):
    duration, resistance, roll_grade, tip_grade, servo = case
    settings = LIVE[:2] + (duration, LIVE[3])
    row = episode(
        resistance,
        tip_grade,
        True,
        initial_mm=INITIAL,
        roll_grade=roll_grade,
        center_step=settings,
        roll_servo=servo,
    )
    travel = row["max_right_displacement_mm"]
    return dict(
        duration_s=duration,
        resistance_deg=resistance,
        roll_grade_deg=roll_grade,
        tip_grade_deg=tip_grade,
        displaced_and_settled=bool(3 <= travel <= 9 and row["passed"]),
        **row,
    )


def summary(rows):
    return dict(
        completed=sum(r["seconds_until_stop"] == 10.4 for r in rows),
        displaced_and_settled=sum(r["displaced_and_settled"] for r in rows),
        mean_cost=float(
            np.mean(
                [
                    abs(r["max_right_displacement_mm"] - 6)
                    + r["tail_peak_radius_mm"]
                    + 0.2 * r["tail_peak_speed_mm_s"]
                    for r in rows
                ]
            )
        ),
    )


def run(workers):
    grid = np.array(
        list(product((10, 12, 14, 16), (8, 10, 12, 14), (3, 5, 7), (5, 7, 9), (0.4, 0.55, 0.7)))
    ).T
    grid = grid[:, (grid[0] > grid[2]) & (grid[1] > grid[3])]
    frozen = json.loads((ROOT / "servo-brake-transfer.json").read_text())["roll"]["parameter"]
    fit = servo_error("center-step-real", "action_start_host_s", grid)
    best = grid[:, np.argmin(fit)]
    checks = {}
    for name, marker in (
        ("center-step-real", "action_start_host_s"),
        ("single-roll-reversal", "pulse_start_host_s"),
    ):
        checks[name] = [float(servo_error(name, marker, np.array(s))) for s in (frozen, best)]
    durations = (0.18, 0.22, 0.26, 0.30, 0.36, 0.85)
    contacts = (None, 0.6268, 0.9564)
    with ProcessPoolExecutor(workers) as pool:
        # Original six predictions used the two rolling coefficients and the previous servo fit.
        previous = list(
            pool.map(simulate, product((0.85,), contacts[1:], (-0.25, 0.0, 0.25), (0.0,), (frozen,)))
        )
        cases = list(pool.map(simulate, product(durations, contacts, (-0.2, 0.0, 0.2), (0.0,), (best,))))
        ranking = [
            dict(duration_s=d, **summary([r for r in cases if r["duration_s"] == d])) for d in durations
        ]
        ranking.sort(key=lambda r: (-r["displaced_and_settled"], -r["completed"], r["mean_cost"]))
        selected = ranking[0]["duration_s"]
        holdout = list(
            pool.map(simulate, product((selected,), contacts, (-0.12, 0.12), (-0.15, 0.15), (frozen,)))
        )
    return dict(
        assumptions="All cases start at (-1.96,-2.56) mm at rest. Step is +6 mm relative to launch. A successful round trip moves right by 3–9 mm and remains within 6 mm of absolute center below 3 mm/s for the last two seconds. Contact None uses the original contact model. Grade is relative to the initially level plane.",
        original_six=previous,
        measured_encoder_replay={str(res): evaluate("center-step-real", res) for res in contacts},
        servo=dict(
            original=frozen, fitted_on_center_step=best.tolist(), rmse_counts_original_and_refit=checks
        ),
        timing_screen=ranking,
        selected_training=[r for r in cases if r["duration_s"] == selected],
        heldout_grades_and_original_servo=dict(**summary(holdout), cases=holdout),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.workers), indent=2, allow_nan=False) + "\n")
