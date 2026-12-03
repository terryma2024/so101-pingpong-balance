"""Learn which axes to hold and when to release them across measured surface alternatives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_position_opening import cells
from train_projected_roll import init_generic
from train_release_displacement import noise_limit
from train_return_axis import read

from sim import eval_retention as ev

TRAIN = (255173, 796639, 392423)
VALID = (145259, 493417)
CHECK = (512959, 848647, 265421)


def population(out):
    chosen = read(out / "frozen.json")["representative"]
    fixed = read(out / f"{chosen}-policy.json")
    if "position_opening" not in fixed:
        raise ValueError("no learned first-view opening to refine")
    noise = (np.ceil(np.array(noise_limit()) * 10) / 10).tolist()
    policies = {"base": read(out / "base-policy.json"), "fixed": fixed}
    for ticks, axes, release in product((4, 8, 16), ([0], [1], [0, 1]), (False, True)):
        if (ticks, axes, release) == (8, [0, 1], False):
            continue
        opts = {"ticks": ticks, "axes": axes}
        if release:
            opts["motion_mm"] = noise
        label = f"{ticks}-{'both' if len(axes) == 2 else axes[0]}-{'motion' if release else 'timed'}"
        policies[label] = dict(fixed, position_opening_settings=opts)
    return policies


def domains(out):
    fit = read(out / "rounded-fit.json")
    bank = read(out / "rounded-shapes.json")
    chosen = {}
    for profile in fit:
        folds = fit[profile]["folds"]
        if all(
            f["held_mm"] is not None and f["held_mm"] < f["nominal_mm"] for f in folds
        ):
            chosen[profile] = [bank[f["selected"]] for f in folds]
    # The previous weaker right profile has lower full-track errors on both withheld releases.
    prior = read(out / "profile-tracks.json")["right-low"]["folds"]
    if all(
        a["held_rmse_mm"] < b["held_mm"]
        for a, b in zip(prior, fit["right-low"]["folds"], strict=True)
    ):
        if {a["selected"] for a in prior} != {"smooth-weaker", "chord-weaker"}:
            raise ValueError("unexpected selected prior right profile")
        chosen["right-low"] = [
            {
                "profile_relief_factor": 0.5,
                "chord_fraction": float(a["selected"] == "chord-weaker"),
            }
            for a in prior
        ]
    return chosen


def cases(seed, n, horizon, geometry):
    batch = []
    for j, c in enumerate(cells(seed, n, horizon)):
        profile = c["options"]["profile"]
        variants = geometry.get(profile)
        versions = (
            {"ruler": {}}
            if not variants
            else {"ruler": {}, "camera": variants[(j // 4) % 2]}
        )
        for tag, extra in versions.items():
            batch.append(dict(c, options=c["options"] | extra, id=f"{c['id']}/{tag}"))
    return batch


def run(pool, cs, keys):
    return list(pool.map(ev.run_one, [(c, k) for c in cs for k in keys], chunksize=2))


def scores(rows):
    metrics = {}
    reference = [r for r in rows if r["policy"] == "base"]
    for key in dict.fromkeys(r["policy"] for r in rows):
        rr = [r for r in rows if r["policy"] == key]
        assert [r["id"] for r in rr] == [r["id"] for r in reference]
        changes = []
        for moving, tag in product((True, False), ("ruler", "camera")):
            gains = [
                a["time_s"] - b["time_s"]
                for a, b in zip(rr, reference, strict=True)
                if a["moving"] == moving and a["id"].endswith("/" + tag)
            ]
            changes.append(float(np.mean(gains)))
        metrics[key] = {
            "delta": changes,
            "latches": sum(r["latched_low"] for r in rr),
            "score": float(
                np.average(changes, weights=[2, 2, 1, 1]) + 0.5 * min(changes)
            ),
        }
    return metrics


def main(out, workers):
    pol = population(out)
    geom = domains(out)
    save(out / "profile-policies.json", pol)
    save(out / "profile-domains.json", geom)
    with ProcessPoolExecutor(
        workers, initializer=init_generic, initargs=(list(pol.items()),)
    ) as pool:
        train = {}
        short = {}
        for seed in TRAIN:
            rr = run(pool, cases(seed, 36, 5, geom), pol)
            write_rows(out / f"profile-train-{seed}.jsonl.gz", rr)
            sc = train[seed] = scores(rr)
            ranks = sorted(
                (
                    k
                    for k in pol
                    if k not in ("base", "fixed") and sc[k]["latches"] == 0
                ),
                key=lambda k: sc[k]["score"],
                reverse=True,
            )
            short[seed] = ["base", "fixed", *ranks[:3]]
        options = list(dict.fromkeys(k for v in short.values() for k in v))
        val = {}
        for seed in VALID:
            rr = run(pool, cases(seed, 48, 9, geom), options)
            write_rows(out / f"profile-select-{seed}.jsonl.gz", rr)
            val[seed] = scores(rr)
        chosen = {}
        for seed, ks in short.items():
            eligible = [
                k
                for k in ks
                if not any(s[k]["latches"] for s in (train[seed], *val.values()))
            ]

            def rank(k):
                values = [s[k]["score"] for s in val.values()]
                return np.mean(values) + 0.5 * min(values)

            chosen[seed] = max(eligible, key=rank) if eligible else None
        save(
            out / "profile-selection.json",
            {"train": train, "short": short, "validation": val, "chosen": chosen},
        )
        keys = list(
            dict.fromkeys(["base", "fixed", *(k for k in chosen.values() if k)])
        )
        for k in keys:
            save(out / f"profile-{k}-policy.json", pol[k])
        # Independent release seeds; both surface versions retain their own physical state.
        for seed in CHECK:
            rr = run(pool, cases(seed, 48, 60, geom), keys)
            write_rows(out / f"profile-fresh-{seed}.jsonl.gz", rr)
        rr = run(pool, cells(None, 72, 60), keys)
        write_rows(out / "profile-dev.jsonl.gz", rr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
