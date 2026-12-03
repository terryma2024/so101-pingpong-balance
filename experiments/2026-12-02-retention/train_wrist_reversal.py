"""Fit a short, reversible wrist stroke on measured surface and motor ensembles."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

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
from train_table_pair_wrist import jobs


def policies(base):
    bank = {"current": base}
    # A fresh release view starts the first stroke. An opposite stroke requires
    # two timestamped camera observations. Compare elapsed time with the observed ball displacement.
    for first, second in (
        (2, 1),
        (1, 2),
        (4, 3),
        (3, 4),
        (8, 5),
        (7, 6),
        (6, 7),
        (5, 8),
    ):
        for feature, thresholds in ((0, (4, 7, 10)), (16, (-3, 3)), (17, (-3, 3))):
            for threshold in thresholds:
                left, right = (first, second) if threshold > 0 else (second, first)
                bank[f"{first}-{second}-{feature}-{threshold}"] = dict(
                    base,
                    position_opening={"action": first},
                    position_opening_settings={"ticks": 24},
                    visual_replan={
                        "ticks": [2, 1, 24],
                        "tree": {
                            "feature": feature,
                            "threshold": threshold,
                            "left": {"action": left},
                            "right": {"action": right},
                        },
                    },
                )
    return bank


def ranked(rows):
    ref = {
        r["id"]: r["time_s"]
        for r in rows
        if r["recipe"] == "current" and r["policy"] == "current"
    }
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["recipe"], r["policy"]].append(r)
    scores = {}
    for k, vs in grouped.items():
        assert len(ref) == len(vs)
        if any(
            not r["admitted"]
            or r["latched_low"]
            or r["stop"] in ("encoder", "tracking")
            for r in vs
        ):
            continue
        by = defaultdict(list)
        for r in vs:
            origin = r["id"].split("/")[1].split("@")[1]
            by[origin].append(r["time_s"] - ref[r["id"]])
        gains = [mean(a) for a in by.values()]
        scores[k] = min(gains) + 0.25 * mean(gains)
    return sorted(scores, key=scores.get, reverse=True), scores


def main(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    prior = out.parent / "table-pair6"
    raw, _, _ = sources(prior)
    optics = read(prior / "side-camera-calibration.json")
    for k, v in optics["fits"].items():
        raw[k + "@diameter"] = dict(
            raw[k + "@side"], xy=v[str(optics["focal"])]["joint"]["xy"]
        )
    motor = read(prior / "high-roll-records.json")
    _, pitch, _ = inputs(out.parent / "surveyed-tip6")
    chosen = read(prior / "side-table-control-selection.json")["chosen"]
    actors = policies(chosen["0"]["config"])
    assert chosen["0"]["config"] == chosen["1"]["config"]
    surfaces = {g: read(prior / f"joint-{g}-frozen.json") for g in ("table", "tip")}
    physics = {
        g: load(prior / name)
        for g, name in [
            ("tip", "joint-physics-verified.jsonl.gz"),
            ("table", "joint-table-verified.jsonl.gz"),
        ]
    }
    for r in physics["table"]:
        index, camera_index = divmod(r["index"], 2)
        source = ("wrist", "side")[camera_index]
        r["index"] = f"table-{index}@{source}"
    camera = load(prior / "camera-physics.jsonl.gz")
    held_keys = read(prior / "camera-transfer-shapes.json")
    save(out / "actions.json", actors)
    held, selection = [], {}
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actors,)
    ) as pool:
        for name, test_name in [
            ("table-0", "table-0"),
            ("table-1", "table-1"),
            ("tip-1", "tip-2"),
            ("tip-2", "tip-1"),
        ]:
            g, i = name.split("-")
            rows = physics[g]
            names = [
                k
                for k in surfaces[g]
                if k not in held_keys[g]
                and all(r["in_window"] for r in rows if r["key"] == k)
            ]
            assert len(names) >= 5
            ref = chosen[i if g == "table" else "1"]["prepare"]
            recipes = {"current": ref}
            for waypoint, roll in ((2085, 2099), (2089, 2095), (2091, 2101)):
                recipes[f"{waypoint}-{roll}"] = dict(
                    ref, empty_roll_waypoint=waypoint, empty_release_roll=roll
                )

            def scenes(data, prefix, keys, contacts, seed, horizon, bank=surfaces[g]):
                ans = []
                for r in data:
                    index, k = r["index"], r["key"]
                    if (
                        not index.startswith(prefix + "@")
                        or k not in keys
                        or (r["mu"], r["spin"]) not in contacts
                    ):
                        continue
                    c = scene(
                        raw[index],
                        index,
                        k,
                        bank[k],
                        r["mu"],
                        r["spin"],
                        r["v"],
                        horizon,
                    )
                    ans.append(perturb(c, seed) if seed else c)
                return ans

            def run(cs, pairs, mode, bank=recipes, prefix=name):
                work = jobs(cs, pairs, bank, pitch, motor, mode)
                result = list(pool.map(evaluate, work, chunksize=6))
                write_rows(out / f"{prefix}-{mode}.jsonl.gz", result)
                return ranked(result)

            train = scenes(rows, name, names[:2], FIT, 858193, 6)
            order, _ = run(train, list(product(recipes, actors)), "train")
            refkey = ("current", "current")
            finalists = list(
                dict.fromkeys(
                    [refkey, *order[:12], *[k for k in order if k[0] != "current"][:6]]
                )
            )
            valid = scenes(rows, name, names[2:], RESERVE, 690349, 10)
            order, scores = run(valid, finalists, "val")
            best = order[0] if scores[order[0]] > 1 / 60 else refkey
            # Keep the strongest two-stage action as a separate diagnostic even
            # when validation favors no change. The held evaluation cannot select it.
            challenger = next((k for k in order if k[1] != "current"), refkey)
            selection[test_name] = {
                "trained_on": name,
                "train": names[:2],
                "validation": names[2:],
                "test": held_keys[g],
                "selected": list(best),
                "challenger": list(challenger),
                "scores": [[list(k), scores[k]] for k in order],
            }
            ready = {
                "current": ref,
                "selected": recipes[best[0]],
                "reversal": recipes[challenger[0]],
            }
            comparisons = [
                ("current", "current"),
                ("selected", best[1]),
                ("reversal", challenger[1]),
                ("reversal", "fixed"),
            ]
            test = scenes(camera, test_name, held_keys[g], (*FIT, *RESERVE), 0, 60)
            assert len(test) == 24
            held += [
                j
                for j in jobs(test, comparisons, ready, pitch, motor, "test")
                if j[0]["id"].endswith(("/prior/prior/1", "/refit/refit/0.5"))
            ]
        save(out / "frozen.json", selection)
        native = list(pool.map(evaluate, held, chunksize=4))
    write_rows(out / "held-cpu.jsonl.gz", native)
    paired = gpu_checks(
        held,
        native,
        actors["current"],
        batch_size=48,
        actor_configs=dict(actors, fixed=actors["current"]),
    )
    assert len(paired) == len(held)
    write_rows(out / "held-paired.jsonl.gz", paired)
    examples = [
        j
        for j in held
        if "@diameter/" in j[0]["id"]
        and "/0.04/0/" in j[0]["id"]
        and j[3] in ("current", "reversal")
    ]
    write_rows(
        out / "wrist-traces.jsonl.gz",
        [run_trace(j, actors.get(j[2], actors["current"])) for j in examples],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    a = parser.parse_args()
    main(a.out, a.workers)
