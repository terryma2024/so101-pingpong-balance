"""Use the measured upward pitch response to return from an empty lift to a chosen readback."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from fit_joint_tip_origins import sources
from fit_table_pair import forecast, scene
from fit_wrist_response import load
from refine_tip_departures import FIT, RESERVE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_surveyed_return import perturb
from train_table_pair_wrist import jobs


def actions(base):
    bank = {"current": base}
    for desired in (-12, -10, -8, -6, -4, -2):
        for keep in (0, 9):
            bank[f"track-{desired}-{keep}"] = dict(
                base,
                visual_replan={
                    "ticks": [2, 1, 30],
                    "tree": {
                        "feature": 13,
                        "threshold": desired - 1.5,
                        "left": {"action": 3},
                        "right": {
                            "feature": 13,
                            "threshold": desired + 1.5,
                            "left": {"action": keep},
                            "right": {"action": 4},
                        },
                    },
                },
            )
    return bank


def score(rows):
    base = {
        r["id"]: r["time_s"]
        for r in rows
        if (r["recipe"], r["policy"]) == ("current", "current")
    }
    groups = defaultdict(list)
    for r in rows:
        groups[r["recipe"], r["policy"]].append(r)
    result = {}
    for k, rs in groups.items():
        if any(
            not r["admitted"]
            or r["latched_low"]
            or r["stop"] in ("encoder", "tracking")
            for r in rs
        ):
            continue
        cells = defaultdict(list)
        for r in rs:
            _, index, shape, *_ = r["id"].split("/")
            cells[index, shape].append(min(r["time_s"], 3) - min(base[r["id"]], 3))
        assert len(rs) == len(base)
        vals = [mean(x) for x in cells.values()]
        result[k] = float(0.5 * min(vals) + mean(vals))
    return sorted(result, key=result.get, reverse=True), result


def main(out, workers):
    prior = out.parent / "table-pair6"
    raw, _, _ = sources(prior)
    camera = read(prior / "side-camera-calibration.json")
    paths = read(prior / "side-paths.json")
    high = read(prior / "side-table-control-selection.json")["chosen"]["1"]
    actor = actions(high["config"])
    motor = read(prior / "high-roll-records.json")
    _, pitch, _ = inputs(prior.parent / "surveyed-tip6")
    ref = high["prepare"]
    bank = {"current": ref}
    for mode, target in product(("direct", "lift", "short"), range(2340, 2353)):
        cfg = dict(ref, empty_release_pitch=target)
        if mode == "direct":
            del cfg["empty_pitch_lift_offset"]
            cfg.update(empty_wrist_directions=[0, 0], empty_pitch_waypoint=2314)
        if mode == "short":
            cfg["empty_pitch_lift_offset"] = 5
        bank[f"{mode}-{target}"] = cfg
    hold_keys = read(prior / "camera-transfer-shapes.json")
    all_phys = load(prior / "camera-physics.jsonl.gz")

    def cases(records, keys, contacts, prefix, horizon, seed=0):
        cs = []
        for r in records:
            i, k = r["index"], r["key"]
            if (
                not i.startswith(prefix + "@")
                or k not in keys
                or (r["mu"], r["spin"]) not in contacts
            ):
                continue
            c = scene(raw[i], i, k, shapes[k], r["mu"], r["spin"], r["v"], horizon)
            cs.append(perturb(c, seed) if seed else c)
        return cs

    settings = {}
    work = []
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actor,)
    ) as pool:
        for key in ("table-1", "tip-1", "tip-2"):
            g = key.split("-")[0]
            testkey = key if g == "table" else ("tip-2" if key == "tip-1" else "tip-1")
            shapes = read(prior / f"joint-{g}-frozen.json")
            data = load(
                prior
                / (
                    "joint-table-verified.jsonl.gz"
                    if g == "table"
                    else "joint-physics-verified.jsonl.gz"
                )
            )
            if g == "table":
                for r in data:
                    k, m = divmod(r["index"], 2)
                    r["index"] = f"table-{k}@" + ("wrist", "side")[m]
            keys = [
                k
                for k in shapes
                if k not in hold_keys[g]
                and all(r["in_window"] for r in data if r["key"] == k)
            ]
            # Reconstruct the wrist origin at the first supported side-frame time.
            # Its velocity is fitted again from three positions at the shared timestamps.
            for n in sorted({key, testkey}):
                opt = paths[n]
                t = np.array(opt["t"])
                t = t[t <= opt["wrist_t"][-1]]
                xy = np.column_stack(
                    [
                        np.interp(t, opt["wrist_t"], a)
                        for a in np.array(opt["wrist_xy"]).T
                    ]
                )
                raw[n + "@sync"] = dict(
                    raw[n + "@side"], time=(t - t[0]).tolist(), xy=xy.tolist()
                )
                raw[n + "@diameter"] = dict(
                    raw[n + "@side"],
                    xy=camera["fits"][n][str(camera["focal"])]["joint"]["xy"],
                )
            # Training and selection are always specified on a common camera clock.
            pair = ["sync", "side"]
            args = [
                (raw[key + "@sync"], key + "@sync", k, shapes[k], mu, spin)
                for k in keys
                for mu, spin in (*FIT, *RESERVE)
            ]
            train_data = [r for r in data if r["index"].endswith("@side")] + list(
                pool.map(forecast, args, chunksize=2)
            )
            assert {
                r["index"] for r in train_data if r["index"].startswith(key + "@")
            } == {key + "@" + o for o in pair}

            def batch(cs, pairs, stage, label, prefix=key):
                tasks = jobs(cs, pairs, bank, pitch, motor, stage)
                rs = list(pool.map(evaluate, tasks, chunksize=4))
                write_rows(out / f"pitch-{prefix}-{label}.jsonl.gz", rs)
                return score(rs)

            cs = cases(train_data, keys[:2], FIT, key, 5, 950753)
            order, _ = batch(cs, [(k, "current") for k in bank], "train", "ready")
            ready = list(dict.fromkeys(["current", *(k for k, _ in order[:8])]))
            order, _ = batch(cs, list(product(ready, actor)), "train", "actor")
            refkey = ("current", "current")
            short = list(
                dict.fromkeys(
                    [refkey, *order[:18], *[k for k in order if k[1] == "current"][:4]]
                )
            )
            order, dist = batch(
                cases(train_data, keys[2:], RESERVE, key, 8, 542167),
                short,
                "val",
                "val",
            )
            winner = order[0] if dist[order[0]] > 0.005 else refkey
            k, a = winner
            settings[testkey] = {
                "train": key,
                "train_shapes": keys[:2],
                "val_shapes": keys[2:],
                "test_shapes": hold_keys[g],
                "recipe": k,
                "prepare": bank[k],
                "actor": a,
                "config": actor[a],
                "scores": [[list(s), dist[s]] for s in order],
            }
            args = [
                (raw[testkey + "@sync"], testkey + "@sync", k, shapes[k], mu, spin)
                for k in hold_keys[g]
                for mu, spin in (*FIT, *RESERVE)
            ]
            records = all_phys + list(pool.map(forecast, args, chunksize=2))
            cs = cases(records, hold_keys[g], (*FIT, *RESERVE), testkey, 60)
            assert len(cs) == 32
            work.extend(
                j
                for j in jobs(
                    cs,
                    [("current", "current"), ("selected", a), ("selected", "fixed")],
                    {"current": ref, "selected": bank[k]},
                    pitch,
                    motor,
                    "test",
                )
                if j[0]["id"].endswith(
                    (
                        "/prior/prior/1",
                        "/refit/refit/0.5",
                        "/refit/prior/1",
                        "/prior/refit/0.5",
                    )
                )
            )
        save(out / "pitch-frozen.json", settings)
        native = list(pool.map(evaluate, work, chunksize=4))
    write_rows(out / "pitch-held-cpu.jsonl.gz", native)
    pairs = gpu_checks(
        work,
        native,
        actor["current"],
        batch_size=48,
        actor_configs=dict(actor, fixed=actor["current"]),
    )
    assert len(pairs) == len(native)
    write_rows(out / "pitch-held-paired.jsonl.gz", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
