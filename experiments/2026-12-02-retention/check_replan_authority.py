"""Measure when a camera trigger changes real-register predictions and ball motion in paired rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import hard, read
from train_visual_replan import CHECK, PRIOR

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_pulse import PulseEnv


def init(base, active):
    global env, policies
    env = PulseEnv()
    policies = [base, active]


def prefix(case, cfg):
    opt = dict(
        case["options"],
        contact=Contact(*case["contact"]),
        empty_wrist_directions=cfg["empty_wrist_directions"],
    )
    obs, _ = env.reset(seed=case["seed"], options=opt)
    actor = EdgePulseFeedback(cfg)
    start = env.truth[-1].copy()
    info = None
    rows = []
    while True:
        tick = env.tick
        action = actor.step(obs) if env.hold_reason is None else (0, 0)
        detector = actor.release_displacement
        if detector is not None and detector.triggered == tick:
            lag = float(np.clip(float(obs[8]) * 30, 0, len(env.truth) - 1))
            i = int(lag)
            visible = env.truth[-1 - i] + (lag - i) * (
                env.truth[max(-len(env.truth), -2 - i)] - env.truth[-1 - i]
            )
            info = {
                "tick": tick,
                "frame_s": tick / 30 - float(obs[8]),
                "dx_mm": float(obs[0]) * 40 - detector.origin,
                "true_dx_at_exposure_mm": float((visible - start)[0]),
                "roll_command": detector.roll,
            }
        obs, _, term, trunc, _ = env.step(action, start_pulse=actor.started == tick)
        rows.append([env.tick, *env.goal, *np.rint(env.enc), *env.truth[-1]])
        if term or trunc:
            return np.asarray(rows), info, env.guard_s


def trial(case):
    first, _, guard = prefix(case, policies[0])
    second, info, other_guard = prefix(case, policies[1])
    n = min(len(first), len(second))
    dif = np.abs(second[:n] - first[:n])

    def earliest(mask):
        hits = np.flatnonzero(mask)
        return int(first[hits[0], 0]) if len(hits) else None

    return {
        "id": case["id"],
        "seed": case["seed"],
        "onset": info,
        "roll_goal_diff": earliest(dif[:, 1] >= 1),
        "roll_encoder_diff": earliest(dif[:, 3] >= 1),
        "ball_diff_1mm": earliest(np.linalg.norm(dif[:, 5:7], axis=1) >= 1),
        "guard_s": [guard, other_guard],
    }


def main(out, workers):
    base = read(PRIOR)
    bank = read(out / "onset-policies.json")
    selected = read(out / "onset-selection.json")["chosen"]
    cfg = bank[next(k for k in selected.values() if k not in (None, "base"))]
    cases = [c for seed in CHECK for c in hard(seed, 72, 1.2)]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base, cfg)) as pool:
        rows = list(pool.map(trial, cases, chunksize=2))
    write_rows(out / "onset-authority.jsonl.gz", rows)
    fires = [r for r in rows if r["onset"] is not None]
    active = [r for r in fires if r["onset"]["roll_command"]]
    data = {
        "n": len(rows),
        "detected": len(fires),
        "sign_agrees": sum(
            r["onset"]["true_dx_at_exposure_mm"] * r["onset"]["dx_mm"] > 0
            for r in fires
        ),
        "nonzero_command": len(active),
        "median_detect_tick": float(np.median([r["onset"]["tick"] for r in fires])),
    }
    for key in ("roll_goal_diff", "roll_encoder_diff", "ball_diff_1mm"):
        changed = [r for r in active if r[key] is not None]
        early = [
            r
            for r in changed
            if all(t is None or r[key] / 30 < t for t in r["guard_s"])
        ]
        data[key] = {
            "changed": len(changed),
            "before_either_position_stop": len(early),
            "median_tick_after_trigger": float(
                np.median([r[key] - r["onset"]["tick"] for r in changed])
            )
            if changed
            else None,
        }
    save(out / "onset-authority.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    main(a.out, a.workers)
