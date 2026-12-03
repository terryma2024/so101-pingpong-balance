"""Train the empty wrist lift on one release and evaluate the other with two motor fits and surfaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks, task
from train_return_axis import read

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import FixedWrist


def inputs(out):
    last = out.parent / "position-opening6"
    poses = read(last / "loaded-poses.json")
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    fits = read(out / "high-pitch-return.json")
    empty = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    motors = {}
    for key in ("prior", "refit"):
        f = fits[key]
        neg, slack, rate, _ = f["parameters"]
        motors[key] = ([empty[0], neg, empty[2], slack, rate], f["delay"])
    shapes = read(out / "shapes.json")
    rows = load(out / "forecasts.jsonl.gz")
    prior = read(last / "mobile-tip-selection.json")
    local = read(out / "surface-selection.json")

    def scenes(train, rep, horizon):
        names = ["parent-" + prior[str(train)]["shape"], local[str(train)]["shape"]]
        return [
            tip_scene(clips[rep], r, shapes[r["key"]], poses, horizon)
            for r in rows
            if r["repeat"] == rep and r["key"] in names
        ]

    return read(last / "base-policy.json"), motors, scenes


def routes():
    bank = {"direct": {"empty_wrist_directions": [0, 0], "empty_release_pitch": 2314}}
    for offset, pitch, roll in product(
        range(9), (2314, 2319, 2332), (2097, 2090, 2083)
    ):
        bank[f"{offset}-{pitch}-{roll}"] = {
            "empty_wrist_directions": [0, -1],
            "empty_pitch_lift_offset": offset,
            "empty_release_pitch": pitch,
            "empty_release_roll": roll,
        }
    return bank


def jobs(scenes, options, motors, actors):
    return [
        task(
            dict(c, id=c["id"] + "/" + motor),
            dict(cfg, empty_pitch_delay_ticks=d),
            tag,
            p,
            f,
            actor,
        )
        for c in scenes
        for motor, (p, d) in motors.items()
        for f in (1, 0.5)
        for tag, cfg in options.items()
        for actor in actors
    ]


def run_trace(job, base):
    case, opt, actor, label = job
    env = PulseEnv()
    obs, _ = env.reset(
        seed=case["seed"],
        options=dict(case["options"] | opt, contact=Contact(*case["contact"])),
    )
    ctrl = FixedWrist() if actor == "fixed" else EdgePulseFeedback(base)
    path = []
    while True:
        _, _, right, tip = env.blade_frame()
        path.append(
            [
                env.tick / 30,
                *env.truth[-1],
                *(obs[:2] * 40),
                *env.enc,
                *env.goal,
                *np.rad2deg(np.arcsin([right[2], tip[2]])),
                int(env.hold_reason is not None),
            ]
        )
        cmd = (0, 0) if env.hold_reason else ctrl.step(obs)
        obs, _, term, trunc, _ = env.step(cmd, start_pulse=ctrl.started == env.tick)
        if term or trunc:
            break
    result = {
        "id": case["id"],
        "actor": actor,
        "recipe": label,
        "path": np.array(path).tolist(),
        "true40_s": env.first_true_guard,
        "observed40_s": env.guard_s,
        "stop_s": env.stop_time,
        "reason": env.hold_reason,
        "fall_s": env.fall_s,
    }
    env.close()
    return result


def main(out, workers, mode):
    base, motors, scenes = inputs(out)
    bank = routes()
    work = []
    result = {}
    if mode == "train":
        with ProcessPoolExecutor(
            workers, initializer=initialize, initargs=({"active": base},)
        ) as pool:
            for tr in (1, 2):
                train = jobs(scenes(tr, tr, 5), bank, motors, ["active"])
                short = list(pool.map(evaluate, train, chunksize=4))
                write_rows(out / f"lift-train-{tr}.jsonl.gz", short)
                scores = {}
                for key in bank:
                    subset = [r for r in short if r["recipe"] == key]
                    if any(not r["admitted"] or r["latched_low"] for r in subset):
                        scores[key] = None
                    else:
                        t = np.array([r["time_s"] for r in subset])
                        scores[key] = float(t.mean() + np.quantile(t, 0.25))
                eligible = [k for k, v in scores.items() if v is not None]
                best = max(eligible, key=scores.get)
                result[tr] = {"choice": best, "options": bank[best], "scores": scores}
            save(out / "lift-selection.json", result)
        return
    result = read(out / "lift-selection.json")
    for tr in (1, 2):
        cfg = {"direct": bank["direct"], "trained": result[str(tr)]["options"]}
        work.extend(jobs(scenes(tr, 3 - tr, 60), cfg, motors, ["fixed", "active"]))
    if mode == "trace":
        # One fixed friction/spin for each fold, both surface models and motor fits.
        subset = [
            j
            for j in work
            if j[0]["contact"][0] == 0.06
            and j[0]["options"]["spin_ratio"] == 1
            and j[1]["empty_pitch_retained"] == 1
        ]
        write_rows(out / "lift-traces.jsonl.gz", [run_trace(j, base) for j in subset])
        return
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": base},)
    ) as pool:
        checked = list(pool.map(evaluate, work, chunksize=2))
    write_rows(out / "lift-held-cpu.jsonl.gz", checked)
    paired = gpu_checks(work, checked, base, batch_size=32)
    write_rows(out / "lift-held-paired.jsonl.gz", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--mode", choices=("train", "held", "trace"), required=True)
    a = p.parse_args()
    main(a.out, a.workers, a.mode)
