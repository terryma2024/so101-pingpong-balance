"""Check wrist-selected physics and wrist policies using an independent side-camera launch reconstruction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from fit_table_pair import forecast, optical_record, scene
from fit_wrist_response import load
from refine_tip_departures import FIT, RESERVE
from settled_roll_study import write_rows
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_table_pair_wrist import controls, jobs

from sim.retention_surface import measured_profile


def geometry(out):
    old = out.parent / "surveyed-tip6"
    recs = read(out / "recordings.json")
    bank = read(out / "table-frozen.json")
    wr = load(out / "table-verified.jsonl.gz")
    table = {
        k: v
        for k, v in bank.items()
        if all(r["in_window"] for r in wr if r["key"] == k)
    }
    side = read(out / "side-table-frozen.json")
    checked = load(out / "side-table-verified.jsonl.gz")
    table.update(
        {
            k: v
            for k, v in side.items()
            if all(r["in_window"] for r in checked if r["key"] == k)
        }
    )
    tips = {}
    surveyed = read(old / "refined-surfaces.json")
    for k, vs in read(old / "loss-refined-check.json").items():
        if all(r["both_in_window"] for checks in vs.values() for r in checks):
            tips[k] = surveyed[k]
    extra = read(old / "path-constrained-frozen.json")
    tips[extra["key"]] = extra["geometry"]
    clips = read(out.parent / "cross-profile6/clips.json")
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    windows = read(old / "tip-departures.json")
    raw = {f"table-{i}": dict(r, release_seed=681457 + i) for i, r in enumerate(recs)}
    for i, c in enumerate([c for c in clips if c["measured_profile"] == "tip-low"]):
        p = next(p for p in poses if p["clip"] == c["clip"])
        raw[f"tip-{i + 1}"] = {
            "release_seed": 580999 + poses.index(p),
            "start": p["start"],
            "hold": p["hold"],
            "joints": c["joints_deg"],
            "profile": "tip-low",
            "grade": measured_profile("tip-low", 0, 0)[0].tolist(),
            "side_loss_s": windows[i]["bracket_s"],
        }
    return raw, table, tips


def main(out, workers, mode):
    raw, table, tips = geometry(out)
    tracks = read(out / "side-paths.json")
    models = table | tips
    if mode == "physics":
        scenarios = []
        for key, r in raw.items():
            for camera in ("300/0", "400/0", "520/0"):
                rec = optical_record(r, tracks[key], camera)
                for k in table if key.startswith("table") else tips:
                    for mu, spin in (*FIT, *RESERVE):
                        scenarios.append(
                            (
                                rec,
                                key + "@" + camera.replace("/", "-"),
                                k,
                                models[k],
                                mu,
                                spin,
                            )
                        )
        with ProcessPoolExecutor(
            workers, initializer=initialize, initargs=({},)
        ) as pool:
            rr = list(pool.map(forecast, scenarios, chunksize=3))
            w = [
                (scene(*args, r["v"], 3), {}, "fixed", "passive")
                for args, r in zip(scenarios, rr, strict=True)
            ]
            result = list(pool.map(evaluate, w, chunksize=3))
        # All selected candidates use a non-flat centre and a common four-lobed collider topology.
        paired = gpu_checks(w, result, None, batch_size=48)
        vals = []
        for r, s in zip(rr, paired, strict=True):
            lo, hi = r["window"]
            assert abs(s["time_s"] - r["fall"]) < 1e-9
            vals.append(
                dict(
                    r,
                    gpu_s=s["gpu"]["time_s"],
                    in_window=all(
                        lo <= v <= hi for v in (r["fall"], s["gpu"]["time_s"])
                    ),
                )
            )
        write_rows(out / "optical-transfer.jsonl.gz", vals)
        return
    # Reuse only physics hypotheses which pass all four contacts at both paired real poses at the nominal focal.
    rr = load(out / "optical-transfer.jsonl.gz")
    policy = read(out / "table-control-selection.json")
    motor = read(out / "high-roll-records.json")
    base, par, _ = inputs(out.parent / "surveyed-tip6")
    policies = controls(base)
    work = []
    for group, shapes, keys in [
        ("table", table, ["table-0", "table-1"]),
        ("tip", tips, ["tip-1", "tip-2"]),
    ]:
        for family, bank in [
            ("wrist", [k for k in shapes if k.startswith(("t", "g", "path"))]),
            ("side", [k for k in shapes if k.startswith(("s", "prior"))]),
        ]:
            if not bank:
                continue
            choices = {}
            for k in bank:
                subset = [
                    r
                    for r in rr
                    if r["index"].split("@")[0] in keys
                    and r["index"].endswith("@400-0")
                    and r["key"] == k
                ]
                assert len(subset) == 8
                choices[k] = (
                    sum(r["in_window"] for r in subset),
                    -max(r["rmse"] if r["rmse"] is not None else 1000 for r in subset),
                )
            # Include the best time-matched representative even if this family fails; keep its qualification visible.
            k = max(choices, key=choices.get)
            for name, camera in product(keys, ("300/0", "400/0", "520/0")):
                choice = policy["chosen"][str(int(name != "table-0"))]
                for r in rr:
                    if (
                        r["index"] != name + "@" + camera.replace("/", "-")
                        or r["key"] != k
                    ):
                        continue
                    rec = optical_record(raw[name], tracks[name], camera)
                    c = scene(
                        rec, r["index"], k, shapes[k], r["mu"], r["spin"], r["v"], 60
                    )
                    c["id"] = family + "/" + c["id"]
                    recipes = {"recorded": {}, "selected": choice["prepare"]}
                    pairs = [
                        ("recorded", "active"),
                        ("selected", "fixed"),
                        ("selected", choice["actor"]),
                    ]
                    work.extend(jobs([c], pairs, recipes, par, motor, "test"))
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(policies,)
    ) as pool:
        cpu = list(pool.map(evaluate, work, chunksize=3))
    write_rows(out / "optical-wrist-cpu.jsonl.gz", cpu)
    # GPU transfer uses the independently fixed nominal camera. Native also covers both focal sensitivities.
    idx = [i for i, w in enumerate(work) if "@400-0/" in w[0]["id"]]
    paired = gpu_checks(
        [work[i] for i in idx],
        [cpu[i] for i in idx],
        base,
        batch_size=48,
        actor_configs=dict(policies, fixed=base),
    )
    assert len(paired) == len(idx)
    write_rows(out / "optical-wrist-paired.jsonl.gz", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    p.add_argument("--mode", choices=("physics", "control"), required=True)
    a = p.parse_args()
    main(a.out, a.workers, a.mode)
