"""Bracket ordinary register travel from the exact simulated release states over the original guard interval."""

import argparse
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_projected_roll import init_generic
from train_return_axis import hard
from train_wrist_response import base

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv


def ramp(case, axis, sign, deadline, cfg, recipe):
    e = ev.ENV
    opt = dict(
        case["options"],
        contact=Contact(*case["contact"]),
        empty_wrist_directions=cfg["empty_wrist_directions"],
    )
    opt.update(recipe)
    e.reset(seed=case["seed"], options=opt)
    initial = np.rint(e.enc).astype(int)
    goal = e.goal.copy()
    target = (RetentionEnv.goal_low if sign < 0 else RetentionEnv.goal_high)[axis]
    first = None
    extent = 0
    signed = 0
    reason = None
    for tick in range(1, 31):
        u = np.zeros(2)
        u[axis] = np.clip(target - e.goal[axis], -2, 2) / 2
        e.enc += e._command_wrist(u)
        delta = sign * (round(e.enc[axis]) - initial[axis])
        if delta >= 2 and first is None:
            first = tick / 30
        extent = max(extent, int(delta))
        if tick / 30 <= deadline + 1e-8:
            signed = extent
            reason = e.hold_reason
    return {
        "axis": axis,
        "sign": sign,
        "initial_encoder": initial.tolist(),
        "initial_goal": goal.tolist(),
        "two_counts_s": first,
        "max_by_reference_stop": signed,
        "max_by_1s": extent,
        "motor_stop_by_reference": reason,
    }


def main(out):
    cfg = base()
    init_generic([("base", cfg)])
    rs = {r["id"]: r for r in load(out / "check-dev.jsonl.gz") if r["policy"] == "base"}
    data = []
    for c in hard(None, 72, 60):
        r = rs[c["id"]]
        deadline = min(1, r["stop_s"] if r["stop_s"] is not None else 1)
        data.append(
            {
                "id": c["id"],
                "base_full": r["censored"],
                "deadline": deadline,
                "ramps": [
                    ramp(c, j, d, deadline, cfg, {}) for j in (0, 1) for d in (-1, 1)
                ],
            }
        )
        recipe = {
            "empty_wrist_directions": [0, 1],
            "empty_release_pitch": 2319,
            "empty_release_roll": 2093,
        }
        try:
            data[-1]["upward_pitch_ramps"] = [
                ramp(c, 1, d, deadline, cfg, recipe) for d in (-1, 1)
            ]
        except ValueError as exc:
            if str(exc) not in (
                "pre-release wrist protection: encoder",
                "pre-release wrist protection: tracking",
            ):
                raise
            data[-1]["upward_pitch_ramps"] = None
    write_rows(out / "dev-ordinary-travel.jsonl.gz", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
