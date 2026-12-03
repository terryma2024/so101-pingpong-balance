"""Replay wrists across the optical rotation gains observed in the archived empty-fan sweeps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fit_joint_tip_origins import sources
from fit_table_pair import scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_table_pair_wrist import jobs


def main(out, workers):
    prior = out.parent / "table-pair6"
    raw, _, _ = sources(prior)
    calib = read(prior / "side-camera-calibration.json")
    for k, r in calib["fits"].items():
        raw[k + "@diameter"] = dict(
            raw[k + "@side"], xy=r[str(calib["focal"])]["joint"]["xy"]
        )
    rows = load(prior / "camera-physics.jsonl.gz")
    bank = {k: read(prior / f"joint-{k}-frozen.json") for k in ("tip", "table")}
    control = read(prior / "side-table-control-selection.json")["chosen"]
    act = control["0"]["config"]
    actors = {
        "current": act,
        "positive": dict(
            act, position_opening={"action": 1}, position_opening_settings={"ticks": 24}
        ),
    }
    _, pitch, _ = inputs(out.parent / "surveyed-tip6")
    motor = read(prior / "high-roll-records.json")
    w = []
    for r in rows:
        index = r["index"]
        if not index.endswith("@diameter"):
            continue
        group, i = index.split("@")[0].split("-")
        ref = control[i if group == "table" else "1"]["prepare"]
        recipes = {
            "current": ref,
            "primed": dict(ref, empty_roll_waypoint=2085, empty_release_roll=2099),
        }
        for gain in (0.92, 1.0, 1.17):
            c = scene(
                raw[index],
                index,
                r["key"],
                bank[group][r["key"]],
                r["mu"],
                r["spin"],
                r["v"],
                60,
            )
            c["id"] += f"/gain-{gain}"
            c["options"]["roll_angle_gain"] = gain
            work = jobs(
                [c],
                [("current", "current"), ("primed", "fixed"), ("primed", "positive")],
                recipes,
                pitch,
                motor,
                "test",
            )
            w.extend(
                j
                for j in work
                if j[0]["id"].endswith(("/prior/prior/1", "/refit/refit/0.5"))
            )
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actors,)
    ) as pool:
        cpu = list(pool.map(evaluate, w, chunksize=4))
    rs = gpu_checks(w, cpu, act, batch_size=48, actor_configs=dict(actors, fixed=act))
    assert len(rs) == len(w) == 576
    write_rows(out / "optical-gain-paired.jsonl.gz", rs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
