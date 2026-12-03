"""Train intermediate roll preparation and early wrist control across wrist and side optical launches."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from fit_joint_tip_origins import sources
from fit_table_pair import scene
from fit_wrist_response import load
from refine_tip_departures import FIT, RESERVE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs, run_trace
from train_surveyed_return import perturb
from train_table_pair_wrist import bounded_controls, jobs


def routes(current):
    opts = {"current": current}
    for pitch, waypoint, roll in product(
        ("direct", "lift"),
        (2079, 2083, 2085, 2087, 2089, 2091, 2093),
        (2089, 2093, 2095, 2099, 2103, 2106),
    ):
        p = {
            "empty_wrist_directions": [0, -int(pitch == "lift")],
            "empty_release_pitch": 2314,
            "empty_roll_waypoint": waypoint,
            "empty_release_roll": roll,
        }
        if pitch == "lift":
            p["empty_pitch_lift_offset"] = 3
        opts[f"{pitch}-{waypoint}-{roll}"] = p
    return opts


def ranking(rows):
    ref = {
        r["id"]: r["time_s"]
        for r in rows
        if (r["recipe"], r["policy"]) == ("current", "active")
    }
    groups = defaultdict(list)
    for r in rows:
        groups[r["recipe"], r["policy"]].append(r)
    stats = {}
    for key, vs in groups.items():
        if any(
            not r["admitted"]
            or r["latched_low"]
            or r["stop"] in ("encoder", "tracking")
            for r in vs
        ):
            continue
        gains = defaultdict(list)
        for r in vs:
            origin = r["id"].split("/")[1].split("@")[1]
            gains[origin].append(r["time_s"] - ref[r["id"]])
        gain = [np.mean(a) for a in gains.values()]
        stats[key] = float(min(gain) + 0.25 * np.mean(gain))
    return sorted(stats, key=stats.get, reverse=True), stats


def main(out, workers):
    origins, _, _ = sources(out)
    surfaces = read(out / "joint-tip-frozen.json")
    rows = load(out / "joint-physics-verified.jsonl.gz")
    names = [k for k in surfaces if all(r["in_window"] for r in rows if r["key"] == k)]
    assert len(names) >= 6

    def cases(rep, ks, pairs, horizon, seed):
        trials = [
            scene(
                origins[r["index"]],
                r["index"],
                r["key"],
                surfaces[r["key"]],
                r["mu"],
                r["spin"],
                r["v"],
                horizon,
            )
            for r in rows
            if r["index"].startswith(f"tip-{rep}@")
            and r["key"] in ks
            and (r["mu"], r["spin"]) in pairs
        ]
        return [perturb(c, seed) for c in trials] if seed else trials

    base, motors, _ = inputs(out.parent / "surveyed-tip6")
    actors = bounded_controls(base)
    fit = read(out / "high-roll-records.json")
    current = read(out / "side-table-control-selection.json")["chosen"]["1"]["prepare"]
    bank = routes(current)
    save(out / "roll-waypoints.json", bank)
    held = []
    choices = {}
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actors,)
    ) as pool:

        def run(cs, ps, stage, label):
            rr = list(
                pool.map(evaluate, jobs(cs, ps, bank, motors, fit, stage), chunksize=4)
            )
            write_rows(out / (label + ".jsonl.gz"), rr)
            return rr

        for rep in (1, 2):
            ordered = names if rep == 1 else list(reversed(names))
            train, val, test = (
                ordered[::4],
                ordered[1::4],
                [k for i, k in enumerate(ordered) if i % 4 in (2, 3)],
            )
            cs = cases(rep, train, FIT, 5, 71849)
            pairs = list(product(bank, ("active", "12-1", "12-2")))
            rs = run(cs, pairs, "train", f"roll-prep-{rep}")
            ranked, _ = ranking(rs)
            recipes = ["current", "lift-2085-2099"]
            for a in ("active", "12-1", "12-2"):
                recipes.extend([k for k, p in ranked if p == a][:2])
            recipes = list(dict.fromkeys(recipes))
            cs = cases(rep, train, FIT, 7, 236813)
            rs = run(cs, list(product(recipes, actors)), "train", f"roll-control-{rep}")
            ranked, _ = ranking(rs)
            shortlist = list(dict.fromkeys([("current", "active"), *ranked[:12]]))
            cs = cases(rep, val, RESERVE, 14, 680027)
            rs = run(cs, shortlist, "val", f"roll-validation-{rep}")
            ordered_scores, stats = ranking(rs)
            winner = ordered_scores[0]
            if stats[winner] < 0.0125:
                winner = ("current", "active")
            k, a = winner
            choices[rep] = {
                "recipe": k,
                "prepare": bank[k],
                "actor": a,
                "config": actors[a],
                "train": train,
                "validation": val,
                "test": test,
                "scores": [[list(v), stats[v]] for v in ordered_scores],
            }
            cs = cases(3 - rep, test, (*FIT, *RESERVE), 60, 0)
            recipes = {
                "recorded": {},
                "current": current,
                "selected": bank[k],
                "primed": bank["lift-2085-2099"],
            }
            compare = [
                ("recorded", "active"),
                ("current", "active"),
                ("selected", "fixed"),
                ("selected", a),
                ("primed", "fixed"),
                ("primed", "24-1"),
            ]
            held.extend(jobs(cs, compare, recipes, motors, fit, "test"))
        save(out / "roll-freeze.json", choices)
        cpu = list(pool.map(evaluate, held, chunksize=4))
    write_rows(out / "roll-held-cpu.jsonl.gz", cpu)
    pair = gpu_checks(
        held, cpu, base, batch_size=48, actor_configs=dict(actors, fixed=base)
    )
    assert len(pair) == len(cpu)
    write_rows(out / "roll-held-paired.jsonl.gz", pair)
    # Trace one contact and empty-pitch fit per side-origin release. Keep both roll response models.
    traces = [
        run_trace(j, actors[j[2]])
        for j in held
        if j[2] == "24-1"
        and j[3] == "primed"
        and "@side/" in j[0]["id"]
        and "/0.04/0/" in j[0]["id"]
        and j[0]["id"].endswith("/prior/1")
    ]
    for r in traces:
        assert len(r["path"]) > 1
    write_rows(out / "primed-traces.jsonl.gz", traces)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
