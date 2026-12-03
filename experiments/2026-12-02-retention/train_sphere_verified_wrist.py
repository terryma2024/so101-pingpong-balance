"""Train on supported ball reconstructions and cross-validate a common wrist action across the three high poses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_shared_camera_motion import infer
from fit_joint_tip_origins import sources
from fit_table_pair import scene
from fit_wrist_response import load
from refine_tip_departures import FIT, RESERVE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_return_to_pitch import actions, score
from train_surveyed_lift import inputs
from train_table_pair_wrist import jobs
from train_wrist_reversal import policies


def main(out, workers):
    prior = out.parent / "table-pair6"
    raw, _, _ = sources(prior)
    optics = read(out / "shared-sphere-inputs.json")
    fit = read(prior / "high-roll-records.json")
    _, pitch, _ = inputs(prior.parent / "surveyed-tip6")
    ctrl = read(prior / "side-table-control-selection.json")["chosen"]["1"]
    pitch_tracking = actions(ctrl["config"])
    reversals = policies(ctrl["config"])
    actor = {
        "current": ctrl["config"],
        "track--10-0": pitch_tracking["track--10-0"],
        "2-1-0-7": reversals["2-1-0-7"],
        "1-2-16--3": reversals["1-2-16--3"],
    }
    recipes = {"current": ctrl["prepare"]}
    for p in (2314, 2315, 2317, 2319, 2340, 2343, 2346, 2349):
        recipes[f"direct-{p}"] = {
            "empty_wrist_directions": [0, 0],
            "empty_release_pitch": p,
            "empty_release_roll": 2097,
        }
        recipes[f"lift-{p}"] = dict(ctrl["prepare"], empty_release_pitch=p)
    for r in (2093, 2097, 2101):
        recipes[f"roll-{r}"] = dict(
            ctrl["prepare"], empty_roll_waypoint=2089, empty_release_roll=r
        )
    test_keys = read(prior / "camera-transfer-shapes.json")
    shapes = {g: read(prior / f"joint-{g}-frozen.json") for g in ("tip", "table")}
    keys = {}
    for g, f in (
        ("tip", "joint-physics-verified.jsonl.gz"),
        ("table", "joint-table-verified.jsonl.gz"),
    ):
        rr = load(prior / f)
        keys[g] = [
            k for k in shapes[g] if all(a["in_window"] for a in rr if a["key"] == k)
        ]
    args = []
    folds = ["table-1", "tip-1", "tip-2"]
    for name in folds:
        g = name.split("-")[0]
        o = optics[name]
        w = np.array(o["wrist"])
        s = np.array(o["diameter"])
        for m, xy in (("wrist", w), ("midpoint", (w + s) / 2)):
            for k in keys[g]:
                for mu, spin in (*FIT, *RESERVE):
                    c = scene(
                        dict(raw[name + "@side"], xy=xy.tolist()),
                        name + "@" + m,
                        k,
                        shapes[g][k],
                        mu,
                        spin,
                        [0, 0],
                        3,
                    )
                    args.append(
                        (
                            c,
                            3,
                            (np.array(o["t"]) - o["t"][0]).tolist(),
                            {
                                "fit": xy.tolist(),
                                "wrist": w.tolist(),
                                "diameter": s.tolist(),
                            },
                        )
                    )
    saved = {}
    held = []
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actor,)
    ) as pool:
        inferred = list(pool.map(infer, args, chunksize=3))
        work = [(c, {}, "fixed", "passive") for c, _ in inferred]
        cpu = list(pool.map(evaluate, work, chunksize=4))
        chk = gpu_checks(work, cpu, None, batch_size=48)
        physics = []
        cases = []
        for r, (c, err) in zip(chk, inferred, strict=True):
            name = c["id"].split("/")[1].split("@")[0]
            lo, hi = optics[name]["loss"]
            matched = all(lo <= v <= hi for v in (r["time_s"], r["gpu"]["time_s"]))
            physics.append(
                dict(
                    r,
                    matched=matched,
                    window=[lo, hi],
                    v=c["options"]["velocity_mm_s"],
                    error=err,
                )
            )
            if matched:
                cases.append(c)
        write_rows(out / "sphere-train-physics.jsonl.gz", physics)

        def batch(name, stage, pairs):
            g = name.split("-")[0]
            allowed = test_keys[g]
            contacts = FIT if stage == "train" else RESERVE
            cs = []
            for c in cases:
                _, idx, k, mu, sp = c["id"].split("/")
                if not idx.startswith(name + "@") or (k in allowed) != (
                    stage == "test"
                ):
                    continue
                if stage != "test" and (float(mu), int(sp)) not in contacts:
                    continue
                cs.append(
                    dict(
                        c,
                        options=dict(
                            c["options"],
                            horizon={"train": 4, "val": 6, "test": 60}[stage],
                        ),
                    )
                )
            assert len({c["id"].split("/")[1] for c in cs}) == 2
            tasks = jobs(cs, pairs, recipes, pitch, fit, stage)
            if stage == "test":
                tasks = [
                    j
                    for j in tasks
                    if j[0]["id"].endswith(("/prior/prior/1", "/refit/refit/0.5"))
                ]
            wrapped = []
            for c, p, a, k in tasks:
                motor = c["id"].split("/")[-3]
                gain = 0.92 if (motor == "prior") != (stage == "val") else 1.17
                wrapped.append(
                    (dict(c, options=dict(c["options"], roll_angle_gain=gain)), p, a, k)
                )
            return wrapped

        for i, test in enumerate(folds):
            tr, va = folds[(i + 1) % 3], folds[(i + 2) % 3]
            pairs = [
                (k, a)
                for k in recipes
                for a in ("current", "track--10-0", "2-1-0-7", "1-2-16--3")
            ]

            def run(name, stage, combinations):
                rs = list(
                    pool.map(evaluate, batch(name, stage, combinations), chunksize=5)
                )
                write_rows(out / f"sphere-{name}-{stage}.jsonl.gz", rs)
                return score(rs)

            order, _ = run(tr, "train", pairs)
            shortlist = list(dict.fromkeys([("current", "current"), *order[:12]]))
            order, stats = run(va, "val", shortlist)
            best = order[0] if stats[order[0]] > 1 / 120 else ("current", "current")
            saved[test] = {
                "train": tr,
                "validation": va,
                "held_record": test,
                "selected": list(best),
                "prepare": recipes[best[0]],
                "config": actor[best[1]],
                "scores": [[list(k), stats[k]] for k in order],
            }
            targets = {
                "baseline": ("current", "current"),
                "selected": best,
                "same-prep-fixed": (best[0], "fixed"),
            }
            for label, pair in targets.items():
                held.extend(
                    (c, p, a, label) for c, p, a, _ in batch(test, "test", [pair])
                )
        save(out / "sphere-policy.json", saved)
        cpu = list(pool.map(evaluate, held, chunksize=3))
    result = gpu_checks(
        held,
        cpu,
        ctrl["config"],
        batch_size=48,
        actor_configs=dict(actor, fixed=ctrl["config"]),
    )
    assert len(result) == len(held)
    write_rows(out / "sphere-policy-held.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
