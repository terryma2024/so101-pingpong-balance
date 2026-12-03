"""Fit wrist preparation and postrelease motion at two surveyed pitches; transfer to tip videos."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from fit_table_pair import scene
from fit_wrist_response import load
from refine_tip_departures import FIT, RESERVE
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_surveyed_return import perturb


def controls(base):
    bank = {"active": base}
    for ticks, action in product((4, 12, 24), (1, 2, 3, 4, 5, 6, 7, 8, 9)):
        bank[f"{ticks}-{action}"] = dict(
            base,
            position_opening={"action": action},
            position_opening_settings={"ticks": ticks},
        )
    return bank


def routes(high):
    recipes = {"recorded": {}}
    pitches = [
        (p, None)
        for p in ((2314, 2319, 2330) if high else (2314, 2318, 2322, 2325, 2327, 2328))
    ]
    if high:
        pitches += [(2314, v) for v in (3, 4, 6)]
    for (pitch, shift), roll, direction in product(
        pitches, (2079, 2085, 2091, 2094, 2095, 2097, 2101, 2106), (-1, 0)
    ):
        cfg = {
            "empty_wrist_directions": [direction, -int(shift is not None)],
            "empty_release_pitch": pitch,
            "empty_release_roll": roll,
        }
        if shift is not None:
            cfg["empty_pitch_lift_offset"] = shift
        recipes[f"{pitch}-{shift}-{roll}-{direction}"] = cfg
    return recipes


def portfolios(out, side=False):
    old = out.parent / "surveyed-tip6"
    prefix = "side-table" if side else "table"
    bank = read(out / f"{prefix}-frozen.json")
    rr = load(out / f"{prefix}-verified.jsonl.gz")
    verified = [k for k in bank if all(r["in_window"] for r in rr if r["key"] == k)]
    assert len(verified) >= 6
    recs = read(out / ("side-recordings.json" if side else "recordings.json"))

    def table(index, keys, settings, horizon):
        return [
            scene(
                recs[index],
                index,
                r["key"],
                bank[r["key"]],
                r["mu"],
                r["spin"],
                r["v"],
                horizon,
            )
            for r in rr
            if r["index"] == index
            and r["key"] in keys
            and (r["mu"], r["spin"]) in settings
        ]

    split = {
        "train": verified[1::3],
        "val": verified[2::3],
        "test": verified[::3],
        "tip": [],
    }
    if side:
        return table, split, []

    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    other = read(old / "refined-surfaces.json")
    extra = read(old / "path-constrained-frozen.json")
    other[extra["key"]] = extra["geometry"]
    metrics = read(old / "loss-refined-check.json")
    tip_keys = [
        next(
            k
            for k, v in metrics.items()
            if all(r["both_in_window"] for checks in v.values() for r in checks)
        ),
        extra["key"],
    ]
    tracks = load(old / "loss-refined-tracks.jsonl.gz") + load(
        old / "path-constrained-verified.jsonl.gz"
    )
    tips = [
        tip_scene(clips[r["repeat"]], r, other[r["key"]], poses, 60)
        for r in tracks
        if r["key"] in tip_keys
    ]
    split["tip"] = tip_keys
    return table, split, tips


def jobs(scenes, pairs, recipes, models, rollfit, stage):
    motor_settings = {
        "train": [("prior", "prior", 1), ("refit", "refit", 1)],
        "val": [("prior", "refit", 0.5), ("refit", "prior", 1)],
        "test": list(product(("prior", "refit"), ("prior", "refit"), (0.5, 1))),
    }[stage]
    work = []
    for c in scenes:
        for rm, pm, f in motor_settings:
            opts = c["options"].copy()
            if rm == "refit":
                opts.update(
                    roll_motor_fit=rollfit["refit"], roll_delay_ticks=rollfit["delay"]
                )
            case = dict(c, options=opts, id=c["id"] + f"/{rm}/{pm}/{f}")
            for recipe, actor in pairs:
                cfg = recipes[recipe]
                p, d = models[pm]
                prep = (
                    dict(
                        cfg,
                        empty_pitch_fit=p,
                        empty_pitch_delay_ticks=d,
                        empty_pitch_retained=f,
                    )
                    if cfg
                    else {}
                )
                work.append((case, prep, actor, recipe))
    return work


def ranked(rows, exclude_motor_stop=False):
    by = {}
    for r in rows:
        by.setdefault((r["recipe"], r["policy"]), []).append(r)
    scores = {}
    for k, vs in by.items():
        if all(
            r["admitted"]
            and not r["latched_low"]
            and (not exclude_motor_stop or r["stop"] not in ("encoder", "tracking"))
            for r in vs
        ):
            t = [r["time_s"] for r in vs]
            scores[k] = float(np.mean(t) + 0.5 * np.quantile(t, 0.25))
    return sorted(scores, key=scores.get, reverse=True), scores


def bounded_controls(base):
    bank = controls(base)
    for speed, bias in product((12, 24, 48), (0, 1)):
        p = list(base["parameters"])
        p[0] = speed
        bank[f"speed-{speed}-{bias}"] = dict(
            base, parameters=p, prepared_bias_scale=[bias, bias]
        )
    for motion in (3, 8, 15):
        bank[f"settle-{motion}"] = dict(
            base,
            position_opening={"action": 9},
            position_opening_settings={"ticks": 32, "motion_mm": [motion, motion]},
        )
    return {k: dict(v, ordinary_pitch_rise_limit=12) for k, v in bank.items()}


def main(out, workers, side=False):
    base, models, _ = inputs(out.parent / "surveyed-tip6")
    cfg = bounded_controls(base) if side else controls(base)
    if side:
        cfg["incumbent"] = base
    prefix = "side-" if side else ""
    table, split, tips = portfolios(out, side)
    fit = read(out / "high-roll-records.json")
    old = read(out.parent / "surveyed-tip6/matched-control-selection.json")
    selected = {}
    held = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(cfg,)) as pool:

        def run(work, name):
            rows = list(pool.map(evaluate, work, chunksize=4))
            write_rows(out / (prefix + name + ".jsonl.gz"), rows)
            return rows

        for index in (0, 1):
            rr = routes(bool(index))
            cs = [perturb(c, 54251) for c in table(index, split["train"], FIT, 6)]
            first = [(k, a) for k in rr for a in ("active", "12-1", "12-2")]
            rows = run(jobs(cs, first, rr, models, fit, "train"), f"prep-{index}")
            order, _ = ranked(rows, side)
            shortlist = ["recorded"]
            for a in ("active", "12-1", "12-2"):
                shortlist.extend([k for k, p in order if p == a][:3])
            short = list(dict.fromkeys(shortlist))
            pairs = list(product(short, [k for k in cfg if k != "incumbent"]))
            cs = [perturb(c, 188921) for c in table(index, split["train"], FIT, 10)]
            rows = run(jobs(cs, pairs, rr, models, fit, "train"), f"control-{index}")
            order, _ = ranked(rows, side)
            valpairs = list(
                dict.fromkeys(
                    [
                        ("recorded", "active"),
                        *order[:14],
                        *[(k, p) for k, p in order if p == "active"][:3],
                    ]
                )
            )
            cs = [perturb(c, 673189) for c in table(index, split["val"], RESERVE, 18)]
            rows = run(jobs(cs, valpairs, rr, models, fit, "val"), f"select-{index}")
            order, scores = ranked(rows, side)
            k, a = order[0]
            selected[index] = {
                "recipe": k,
                "prepare": rr[k],
                "actor": a,
                "config": cfg[a],
                "validation": [[list(v), scores[v]] for v in order],
            }
            recipes = {"recorded": {}, "selected": rr[k]}
            pairs = [
                ("recorded", "incumbent" if side else "active"),
                ("selected", "fixed"),
                ("selected", a),
            ]
            if index:
                recipes["direct"] = old["1"]["preparation"]
                recipes["lift"] = old["2"]["preparation"]
                pairs.extend([("direct", "active"), ("lift", "active")])
            test = table(index, split["test"], (*FIT, *RESERVE), 60)
            held.extend(jobs(test, pairs, recipes, models, fit, "test"))
            if index and not side:
                held.extend(jobs(tips, pairs, recipes, models, fit, "test"))
        save(
            out / (prefix + "table-control-selection.json"),
            {"split": split, "chosen": selected},
        )
        cpu = run(held, "wrist-held-cpu")
    paired = gpu_checks(
        held, cpu, base, batch_size=48, actor_configs=dict(cfg, fixed=base)
    )
    assert len(cpu) == len(paired)
    write_rows(out / (prefix + "wrist-held-paired.jsonl.gz"), paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=26)
    p.add_argument("--side", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.side)
