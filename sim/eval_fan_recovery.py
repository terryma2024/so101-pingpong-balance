"""Compare five-axis PPO, post-push ablations and fixed holding on identical seeded trials."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from sim.fan_recovery import FanRecoveryEnv, RecoveryTrial
from sim.fan_variations import MODES
from sim.fan_tray import RETURN_RADIUS_MM
from sim.policies import controller_action, load_controller


def setup(checkpoint, horizon, recorded_camera, variations=None):
    global actor, env
    torch.set_num_threads(1)
    actor = load_controller(checkpoint)
    env = FanRecoveryEnv.for_controller(
        actor,
        max_steps=round(30 * horizon),
        recorded_camera=recorded_camera,
        variations=variations,
    )


def episode(job):
    seed, model, pose, angle, speed, mode, start_settled, pushes = job
    obs, _ = env.reset(
        seed=seed,
        options={
            "model": model,
            "pose": pose,
            "direction": angle,
            "speed": speed,
            "start_settled": start_settled,
        },
    )
    stopped_axes = {
        "freeze": slice(None),
        "freeze-wrist": slice(3, 5),
        "freeze-pitch": slice(3, 4),
        "freeze-roll": slice(4, 5),
    }.get(mode)
    travel = np.zeros(5)
    previous = env.d.qpos[env.q_adr].copy()
    center_ticks = 0
    first_return = None
    events = []
    settled_tick = None
    while True:
        if settled_tick is None and not env.trial.pushed and env.trial.ready:
            settled_tick = env.t
        action = np.zeros(5) if mode == "fixed" else controller_action(actor, obs)
        if stopped_axes is not None and (env.trial.pushed or env.trial.ready):
            action[stopped_axes] = 0.0
        obs, _, term, trunc, info = env.step(action)
        current = env.d.qpos[env.q_adr]
        if info["pushed"]:
            travel += np.abs(current - previous)
            center_ticks += info["dist"] <= RETURN_RADIUS_MM / 1000
            if first_return is None and info["recovered"]:
                first_return = (env.t - info["push_tick"]) / 30
        previous = current.copy()
        final = term or trunc
        if info["pushed"]:
            elapsed = env.t - info["push_tick"]
            next_push = (
                len(events) + 1 < pushes
                and elapsed >= 300
                and env.trial.ready
                and env.max_steps - env.t >= 150
            )
            if final or next_push:
                events.append(
                    {
                        "push_tick": info["push_tick"],
                        "peak_mm": info["peak_mm"],
                        "end_mm": 1000 * info["dist"],
                        "exited": info["exited"],
                        "returned": bool(
                            not term and info["recovered"] and elapsed >= 150
                        ),
                        "first_return_s": first_return,
                        "longest_center_s": env.trial.longest_center_s,
                        "duration_s": elapsed / 30,
                        "retained_from_settled_s": (env.t - int(bool(term)) - settled_tick) / 30
                            if settled_tick is not None else None,
                    }
                )
            if next_push and not final:
                new_trial = RecoveryTrial()
                for xy in env.trial.path:
                    new_trial.observe(xy)
                env.trial = new_trial
                env.direction += 3 * np.pi / 4
                first_return = None
                settled_tick = None
        if final:
            break
    recovered = len(events) == pushes and all(event["returned"] for event in events)
    return {
        "seed": int(seed),
        "model": int(model),
        "variation": env.variation.record() if env.variation else None,
        "pose": pose,
        "angle_deg": np.degrees(angle),
        "speed_mm_s": speed * 1000,
        "mode": mode,
        "pushed": info["pushed"],
        "push_tick": info["push_tick"],
        "push_start_mm": info["push_start_mm"],
        "exited": any(event["exited"] for event in events),
        "recovered": recovered,
        "passed_center_and_retention": len(events) == pushes and all(
            e["exited"] and e["longest_center_s"] > 10.
            and e["retained_from_settled_s"] is not None and e["retained_from_settled_s"] > 60.
            for e in events
        ),
        "strict_over_60s": not term and len(events) == pushes and all(e["longest_center_s"] > 60. for e in events),
        "survived": not term,
        "pushes_received": len(events),
        "events": events,
        "guard": bool(info["guard"]),
        "joint_guard": info["joint_guard"],
        "fell": info["fell"],
        "peak_mm": info["peak_mm"],
        "end_mm": info["dist"] * 1000,
        "post_push_center_s": center_ticks / 30,
        "first_return_s": first_return,
        "post_push_travel_deg": np.degrees(travel).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("controller", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument(
        "--fan-variations",
        choices=MODES,
        help="override checkpoint variations for matched evaluations",
    )
    p.add_argument(
        "--pushes",
        type=int,
        default=1,
        help="wait for the ball to settle at centre between pushes, at least 10 s apart",
    )
    p.add_argument("--horizon", type=float, default=15)
    p.add_argument(
        "--start-settled",
        action="store_true",
        help="observe one second of physical holding before policy handover",
    )
    p.add_argument(
        "--recorded-camera",
        action="store_true",
        help="use measured frame timing also for older checkpoints",
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, help="default 8401 on dev, 19411 on holdout")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "ppo",
            "fixed",
            "freeze",
            "freeze-wrist",
            "freeze-roll",
            "freeze-pitch",
        ],
        default=["ppo", "fixed", "freeze", "freeze-wrist"],
    )
    a = p.parse_args()
    if a.seed is None:
        a.seed = 8401 if a.split == "dev" else 19411
    if a.pushes < 1 or a.horizon <= 0:
        p.error("--pushes and --horizon must be positive")
    models, poses = (
        ([151, 1200], ["center-brake-release", "nov30-paired-hold-real"])
        if a.split == "dev"
        else ([1317, 1318], ["nov30-brake-release", "nov30-finish-real"])
    )
    jobs = []
    for idx, (m, pose, direction, speed) in enumerate(
        product(models, poses, range(8), [0.035, 0.062])
    ):
        angle = np.pi / 4 * (direction + (0.5 if a.split == "holdout" else 0))
        for mode in a.modes:
            jobs.append(
                (a.seed + idx, m, pose, angle, speed, mode, a.start_settled, a.pushes)
            )
    with ProcessPoolExecutor(
        a.workers,
        initializer=setup,
        initargs=(a.controller, a.horizon, a.recorded_camera, a.fan_variations),
    ) as pool:
        rows = list(pool.map(episode, jobs, chunksize=4))
    summary = {}
    for mode in a.modes:
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = dict(
            n=len(group),
            **{
                name: sum(r[name] for r in group)
                for name in ("pushed", "exited", "survived", "recovered", "strict_over_60s", "passed_center_and_retention")
            },
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(
            {
                "controller": str(a.controller),
                "return_radius_mm": RETURN_RADIUS_MM,
                "sha256": hashlib.sha256(a.controller.read_bytes()).hexdigest(),
                "split": a.split,
                "fan_variations": a.fan_variations
                or load_controller(a.controller).train_args.get(
                    "fan_variations", "none"
                ),
                "seed": a.seed,
                "horizon_s": a.horizon,
                "requested_pushes": a.pushes,
                "start_settled": a.start_settled,
                "recorded_camera": bool(
                    a.recorded_camera
                    or load_controller(a.controller).train_args.get("recorded_camera")
                ),
                "summary": summary,
                "rows": rows,
            },
            allow_nan=False,
        )
        + "\n"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
