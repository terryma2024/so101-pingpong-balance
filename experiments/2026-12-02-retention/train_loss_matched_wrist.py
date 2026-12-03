"""Train preparation and loaded feedback on surfaces reproducing both recorded side-view losses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from fit_wrist_response import load
from refine_tip_departures import FIT, RESERVE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs, jobs
from train_surveyed_return import perturb


def controls(base):
    bank = {
        "active": base,
        "hold": dict(
            base,
            prepared_return_gate={
                "axes": ["hold", "hold"],
                "lead_s": 0.2,
                "threshold_mm": 0,
            },
        ),
    }
    for bias, roll, pitch, pos in product(
        (0.6, 1.4), (0.0, 0.30, 0.70), (0.1, 0.5), (0.05, 1.2)
    ):
        params = list(base["parameters"])
        params[1:4] = [roll, pitch, pos]
        k = f"b{bias}-r{roll}-p{pitch}-x{pos}"
        bank[k] = dict(base, parameters=params, prepared_bias_scale=[1, bias])
    for axis in (["return", "hold"], ["hold", "return"], ["return", "return"]):
        bank["-".join(axis)] = dict(
            base, prepared_return_gate={"axes": axis, "lead_s": 0.35, "threshold_mm": 0}
        )
    return bank


def ranking(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["recipe"], r["policy"]), []).append(r)
    scores = {}
    for k, rr in groups.items():
        if any(not r["admitted"] or r["latched_low"] for r in rr):
            continue
        t = [r["time_s"] for r in rr]
        scores[k] = float(np.mean(t) + np.quantile(t, 0.25))
    return sorted(scores, key=scores.get, reverse=True), scores


def preparations():
    bank = {
        "recorded": {},
        "direct": {"empty_wrist_directions": [0, 0], "empty_release_pitch": 2314},
    }
    for shift, pitch, roll, direction in product(
        (3, 4, 5, 7), (2314, 2319, 2332), (2083, 2097, 2106), (0, -1)
    ):
        k = f"{shift}-{pitch}-{roll}-{direction}"
        bank[k] = {
            "empty_wrist_directions": [direction, -1],
            "empty_pitch_lift_offset": shift,
            "empty_release_pitch": pitch,
            "empty_release_roll": roll,
        }
    return bank


def main(out, workers):
    base, motors, _ = inputs(out)
    checked = read(out / "loss-refined-check.json")
    shapes = read(out / "refined-surfaces.json")
    eligible = sorted(
        k
        for k, v in checked.items()
        if all(r["both_in_window"] for rep in v.values() for r in rep)
    )
    if len(eligible) < 2:
        raise ValueError(
            "need two shapes that match both measured loss windows across spin and friction"
        )
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    tracks = load(out / "loss-refined-tracks.jsonl.gz")
    cfg = controls(base)
    opts = preparations()
    selected = {}
    all_held = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(cfg,)) as pool:
        for tr in (1, 2):
            train_shapes = eligible[(tr - 1) :: 2]
            test_shapes = eligible[(2 - tr) :: 2]

            def scenes(rep, models, settings, horizon, seed):
                batch = [
                    tip_scene(clips[rep], r, shapes[r["key"]], poses, horizon)
                    for r in tracks
                    if r["repeat"] == rep
                    and r["key"] in models
                    and (r["contact"][0], r["spin"]) in settings
                ]
                return [perturb(c, seed) for c in batch] if seed else batch

            train = scenes(tr, train_shapes, FIT, 8, 19681)
            rr = list(
                pool.map(evaluate, jobs(train, opts, motors, ["active"]), chunksize=4)
            )
            write_rows(out / f"matched-prep-{tr}.jsonl.gz", rr)
            ranked, _ = ranking(rr)
            recipes = list(dict.fromkeys(["direct", *(k for k, _ in ranked[:3])]))
            traj = scenes(tr, train_shapes, FIT, 12, 31793)
            rows = list(
                pool.map(
                    evaluate,
                    jobs(traj, {k: opts[k] for k in recipes}, motors, cfg),
                    chunksize=4,
                )
            )
            write_rows(out / f"matched-control-{tr}.jsonl.gz", rows)
            best, _ = ranking(rows)
            short = list(dict.fromkeys([("direct", "active"), *best[:8]]))
            val = scenes(tr, train_shapes, RESERVE, 18, 48757)
            valid = [j for k, a in short for j in jobs(val, {k: opts[k]}, motors, [a])]
            vr = list(pool.map(evaluate, valid, chunksize=3))
            write_rows(out / f"matched-select-{tr}.jsonl.gz", vr)
            final, vs = ranking(vr)
            k, a = final[0]
            selected[tr] = {
                "train_shapes": train_shapes,
                "test_shapes": test_shapes,
                "recipe": k,
                "preparation": opts[k],
                "controller": a,
                "config": cfg[a],
                "scores": [[list(pair), vs[pair]] for pair in final],
            }
            compare = [
                ("recorded", "active"),
                ("direct", "active"),
                (k, "fixed"),
                (k, "active"),
                (k, a),
            ]
            test = scenes(3 - tr, test_shapes, (*FIT, *RESERVE), 60, 0)
            all_held.extend(
                j
                for pk, pol in dict.fromkeys(compare)
                for j in jobs(test, {pk: opts[pk]}, motors, [pol])
            )
        results = list(pool.map(evaluate, all_held, chunksize=3))
    save(out / "matched-control-selection.json", selected)
    write_rows(out / "matched-held-cpu.jsonl.gz", results)
    write_rows(
        out / "matched-held-paired.jsonl.gz",
        gpu_checks(
            all_held, results, base, batch_size=32, actor_configs=dict(cfg, fixed=base)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    a = p.parse_args()
    main(a.out, a.workers)
