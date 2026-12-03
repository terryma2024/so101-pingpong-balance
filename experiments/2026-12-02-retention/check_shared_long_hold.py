"""Extend all dual-backend successes from the synchronized camera assay and perturb their initial state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_joint_tip_origins import sources
from fit_table_pair import scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_table_pair_wrist import jobs


def main(out, workers, cadence=False):
    prior = out.parent / "table-pair6"
    raw, _, _ = sources(prior)
    settings = read(prior / "side-table-control-selection.json")["chosen"]
    motor = read(prior / "high-roll-records.json")
    _, pitch, _ = inputs(out.parent / "surveyed-tip6")
    challenge = {}
    shifts = {"original": [0.0, 0.0, 0.0, 0.0]}
    for j, (name, size) in enumerate(
        zip(("right_mm", "tip_mm", "right_mm_s", "tip_mm_s"), (1, 1, 5, 5), strict=True)
    ):
        for s in (-1, 1):
            v = [0] * 4
            v[j] = size * s
            shifts[name + str(s)] = v
    for method in ("camera", "sphere", "affine"):
        physics = {r["id"]: r for r in load(out / f"shared-{method}-physics.jsonl.gz")}
        common = read(out / f"shared-{method}-inputs.json")
        success = [
            r
            for r in load(out / f"shared-{method}-control.jsonl.gz")
            if r["censored"] and r["gpu"]["censored"]
        ]
        for r in success:
            source = r["id"].rsplit("/", 3)[0]
            _, label, k, mu, sp = source.split("/")
            name, mode = label.split("@")
            # Match exactly the position used by each synchronized reconstruction.
            loc = common[name]
            xy = loc["diameter"][0] if mode.startswith("diameter") else loc["wrist"][0]
            if mode.startswith("midpoint"):
                xy = np.mean([loc["diameter"][0], loc["wrist"][0]], axis=0)
            g = name.split("-")[0]
            shape = read(prior / f"joint-{g}-frozen.json")[k]
            cfg = settings["0" if name == "table-0" else "1"]
            for tag, change in shifts.items():
                delta = np.array(change)
                c = scene(
                    dict(raw[name + "@side"], xy=[np.array(xy) + delta[:2]]),
                    label,
                    k,
                    shape,
                    float(mu),
                    int(sp),
                    np.array(physics[source]["velocity"]) + delta[2:],
                    3,
                )
                c["id"] += f"/{method}/{tag}"
                challenge[c["id"]] = (
                    c,
                    r["id"].rsplit("/", 3)[1:],
                    cfg,
                    loc["loss"],
                    tag,
                )
    active = settings["0"]["config"]
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": active},)
    ) as pool:
        if cadence:
            tasks = []
            for c, ending, cfg, _, tag in challenge.values():
                if tag != "original":
                    continue
                for period in (1, 2, 4):
                    case = dict(
                        c,
                        id=c["id"] + f"/cadence-{period}",
                        options=dict(
                            c["options"], contact_update_substeps=period, horizon=60
                        ),
                    )
                    for j in jobs(
                        [case],
                        [("recorded", "fixed"), ("prepared", "fixed")],
                        {"recorded": {}, "prepared": cfg["prepare"]},
                        pitch,
                        motor,
                        "test",
                    ):
                        if j[0]["id"].rsplit("/", 3)[1:] == ending:
                            tasks.append(j)
            write_rows(
                out / "shared-long-cadence.jsonl.gz", list(pool.map(evaluate, tasks))
            )
            return
        fixed = [(c, {}, "fixed", "recorded") for c, *_ in challenge.values()]
        rows = list(pool.map(evaluate, fixed))
        phys = gpu_checks(fixed, rows, None, batch_size=48)
        saved = []
        work = []
        for r in phys:
            c, ending, cfg, (lo, hi), tag = challenge[r["id"]]
            ok = all(lo <= t <= hi for t in (r["time_s"], r["gpu"]["time_s"]))
            saved.append(dict(r, matched=ok, window=[lo, hi]))
            if not ok:
                continue
            c = dict(
                c, options=dict(c["options"], horizon=300 if tag == "original" else 60)
            )
            candidates = jobs(
                [c],
                [("prepared", "active"), ("prepared", "fixed")],
                {"prepared": cfg["prepare"]},
                pitch,
                motor,
                "test",
            )
            work.extend(
                j for j in candidates if j[0]["id"].rsplit("/", 3)[1:] == ending
            )
        write_rows(out / "shared-long-physics.jsonl.gz", saved)
        cpu = list(pool.map(evaluate, work, chunksize=1))
    paired = gpu_checks(
        work,
        cpu,
        active,
        batch_size=48,
        actor_configs={"active": active, "fixed": active},
    )
    assert len(paired) == len(work)
    write_rows(out / "shared-long-control.jsonl.gz", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--cadence", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.cadence)
