"""Compare surveyed changes in fan grade and fixed orientations inside the encoder limits."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import mujoco
import numpy as np
from fit_joint_tip_origins import sources
from fit_table_pair import scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read

from sim.env import follower_angles
from sim.retention_env import COUNT
from sim.retention_pulse import PulseEnv
from sim.retention_surface import measured_profile


def grade(env):
    _, _, lateral, tip = env.blade_frame()
    return np.rad2deg(np.arcsin([lateral[2], tip[2]])).tolist()


def observed(env, prior):
    table = read(prior / "recordings.json")
    clips = read(prior.parent / "cross-profile6/clips.json")

    def pose(name):
        row = next(r for r in clips if r["measured_profile"] == name)
        return {
            "joints": row["joints_deg"],
            "grade": measured_profile(name, 0, 0)[0].tolist(),
            "clip": row["source"] + "/" + row["clip"],
        }

    result = {}
    for tag, (a, b) in {
        "table_pitch": table,
        "lateral_roll": (pose("right-low"), pose("left-low")),
    }.items():
        env.reset(seed=1, options={"joints_deg": a["joints"], "grade_deg": a["grade"]})
        rows = {}
        for key, q in [
            ("wrist_only", a["joints"][:3] + b["joints"][3:5]),
            ("all_joints", b["joints"][:5]),
        ]:
            env.d.qpos[env.q_adr] = follower_angles(q)
            mujoco.mj_forward(env.m, env.d)
            rows[key] = grade(env)
        result[tag] = {
            "from": a["clip"],
            "to": b["clip"],
            "from_joints": a["joints"],
            "to_joints": b["joints"],
            "from_grade": a["grade"],
            "to_grade": b["grade"],
            **rows,
        }
    return result


def main(out, workers):
    prior = out.parent / "table-pair6"
    source, _, _ = sources(prior)
    cam = read(prior / "side-camera-calibration.json")
    for k, r in cam["fits"].items():
        source[k + "@diameter"] = dict(
            source[k + "@side"], xy=r[str(cam["focal"])]["joint"]["xy"]
        )
    surfaces = {g: read(prior / f"joint-{g}-frozen.json") for g in ("table", "tip")}
    rows = load(prior / "camera-physics.jsonl.gz")
    env = PulseEnv()
    audit = observed(env, prior)
    save(out / "survey-grade.json", audit)
    selected, all_train, held = {}, [], []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:

        def study_pose(name):
            rec = source[name + "@side"]
            g = name.split("-")[0]
            r0, p0 = rec["start"]
            pmin, pmax = max(2314, p0 - 12), min(2354, p0 + 12)
            env.reset(
                seed=1, options={"joints_deg": rec["joints"], "grade_deg": rec["grade"]}
            )
            zero = env.d.qpos[env.q_adr].copy()
            angles = {}

            def target(r, p):
                if (r, p) not in angles:
                    env.d.qpos[env.q_adr] = zero
                    env.d.qpos[env.q_adr[[4, 3]]] += COUNT * np.array([r - r0, p - p0])
                    mujoco.mj_forward(env.m, env.d)
                    angles[r, p] = grade(env)
                return angles[r, p]

            def tasks(grid, optics, horizon):
                work = []
                for row in rows:
                    key, k = row["index"], row["key"]
                    if key not in {name + "@" + o for o in optics}:
                        continue
                    for r, p in grid:
                        tilted = dict(source[key], grade=target(r, p))
                        c = scene(
                            tilted,
                            key,
                            k,
                            surfaces[g][k],
                            row["mu"],
                            row["spin"],
                            row["v"],
                            horizon,
                        )
                        work.append((c, {}, "fixed", f"{r}/{p}"))
                return work

            def train(grid, horizon):
                work = tasks(grid, ("wrist", "side"), horizon)
                results = list(pool.map(evaluate, work, chunksize=6))
                by = defaultdict(lambda: defaultdict(list))
                for r in results:
                    by[r["recipe"]][r["id"].split("@")[1].split("/")[0]].append(
                        r["time_s"]
                    )
                all_train.extend(dict(r, horizon=horizon) for r in results)

                def score(k):
                    a, b = map(int, k.split("/"))
                    v = [mean(rs) for rs in by[k].values()]
                    return (min(v), mean(v), -abs(a - r0) - abs(b - p0))

                return [
                    tuple(map(int, k.split("/")))
                    for k in sorted(by, key=score, reverse=True)
                ]

            coarse = list(
                product(
                    sorted({2078, 2084, 2090, 2096, 2100, r0, 2104}),
                    sorted({*range(pmin, pmax + 1, 4), pmax, p0}),
                )
            )
            ranked = train(coarse, 5)
            fine = sorted(
                {
                    (r + dr, p + dp)
                    for r, p in ranked[:3]
                    for dr, dp in product(range(-2, 3), repeat=2)
                    if 2078 <= r + dr <= 2104 and pmin <= p + dp <= pmax
                }
                | {(r0, p0)}
            )
            best = train(fine, 10)[0]
            selected[name] = {
                "base_counts": [r0, p0],
                "base_grade": target(r0, p0),
                "best_counts": best,
                "best_grade": target(*best),
                "sampled": len(set(coarse + fine)),
                "right_grade_range": [
                    min(x[0] for x in angles.values()),
                    max(x[0] for x in angles.values()),
                ],
            }
            held.extend(
                tasks(
                    list(dict.fromkeys([(r0, p0), best])),
                    ("wrist", "side", "diameter"),
                    60,
                )
            )

        for name in cam["fits"]:
            study_pose(name)
        save(out / "grade-choice.json", selected)
        write_rows(out / "grade-train.jsonl.gz", all_train)
        native = list(pool.map(evaluate, held, chunksize=3))
    env.close()
    paired = gpu_checks(held, native, None, batch_size=48)
    assert len(paired) == len(held)
    write_rows(out / "grade-held.jsonl.gz", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    main(args.out, args.workers)
