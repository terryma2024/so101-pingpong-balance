"""Cross the two measured positions and fitted velocities at identical camera times on the high table pose."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_joint_camera_wrist import representatives
from fit_joint_tip_origins import sources
from fit_table_pair import forecast, scene
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_table_pair_wrist import bounded_controls, jobs


def main(out, workers):
    obs = read(out / "side-paths.json")["table-1"]
    origins, _, _ = sources(out)
    side = origins["table-1@side"]
    times = np.array(obs["t"])
    valid = times <= obs["wrist_t"][-1]
    xy = np.array(obs["wrist_xy"])
    wrist_xy = np.column_stack(
        [np.interp(times[valid], obs["wrist_t"], axis) for axis in xy.T]
    )
    record = {
        "wrist": dict(
            side, xy=wrist_xy.tolist(), time=(times[valid] - times[0]).tolist()
        ),
        "side": side,
    }
    shapes = representatives(out, "table")
    base, par, _ = inputs(out.parent / "surveyed-tip6")
    actors = bounded_controls(base) | {"incumbent": base}
    ctrl = read(out / "side-table-control-selection.json")["chosen"]["1"]
    motor = read(out / "high-roll-records.json")
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(actors,)
    ) as pool:
        rr = list(
            pool.map(
                forecast,
                [
                    (rec, source, k, sh, mu, s)
                    for source, rec in record.items()
                    for k, sh in shapes.items()
                    for mu, s in product((0.04, 0.06), (0, 1))
                ],
            )
        )
        work = []
        for r in rr:
            for p, rec in record.items():
                k = r["key"]
                c = scene(
                    rec,
                    p + "-" + r["index"],
                    k,
                    shapes[k],
                    r["mu"],
                    r["spin"],
                    r["v"],
                    60,
                )
                w = jobs(
                    [c],
                    [
                        ("recorded", "incumbent"),
                        ("selected", ctrl["actor"]),
                        ("selected", "fixed"),
                    ],
                    {"recorded": {}, "selected": ctrl["prepare"]},
                    par,
                    motor,
                    "test",
                )
                work.extend(
                    j
                    for j in w
                    if j[0]["id"].endswith(("/prior/prior/1", "/refit/refit/0.5"))
                )
        cpu = list(pool.map(evaluate, work, chunksize=2))
    paired = gpu_checks(
        work, cpu, base, batch_size=48, actor_configs=dict(actors, fixed=base)
    )
    assert len(paired) == len(work)
    save(
        out / "same-clock-inputs.json",
        {
            "side_frame": obs["frames"][0],
            "times_s": times[:3].tolist(),
            "wrist_mm": wrist_xy[:3].tolist(),
            "side_mm": side["xy"][:3],
            "forecasts": rr,
        },
    )
    write_rows(out / "same-clock-wrist.jsonl.gz", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
