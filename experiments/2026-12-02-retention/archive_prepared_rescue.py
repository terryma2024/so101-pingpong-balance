"""Audit the finite actuator search, correction trees and paired fresh-release check."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from archive_prepared_feedback import paired_differences
from archive_wrist_study import OUT, RUNS, index, pack, read_rows, require_keys
from prepared_rescue_search import DATA, inputs
from preposition_formal import paired_stats
from preposition_study import write
from train_branch_choice import fit
from train_prepared_correction import SEEDS, draws

from sim.eval_retention import cases, init_worker, run_one
from sim.retention_correction import DIRECTIONS
from sim.retention_sequence import tree_action

RUN = RUNS / "prepared-rescue6"
DEST = OUT / "prepared-rescue6"


def archive_rows(file):
    return [json.loads(s) for s in gzip.decompress(file.read_bytes()).splitlines()]


def search_summary():
    primary, failed = inputs()
    ref = {c["id"]: r for c, r in failed}
    all_prepared = index(read_rows(RUN / "search.jsonl"), lambda r: r["id"])
    bank = index(read_rows(RUN / "bank.jsonl"), lambda r: r["id"])
    require_keys(all_prepared, ref)
    require_keys(bank, ref)
    stats = {}
    for mode in (False, True):
        ids = [i for i, r in ref.items() if r["moving"] == mode]
        out = {
            "parent_held": 72 - len(ids),
            "failures": len(ids),
            "ordinary_rescues": 0,
            "extra_pulse_rescues": 0,
            "correction_bank_rescues": 0,
            "gpu_trials": 0,
            "cpu_rechecks": 0,
        }
        for i in ids:
            r = all_prepared[i]
            ordinary, pulse = r["ordinary"], r["pulse_allowed"]
            if (
                r["feedback_s"] != ref[i]["time_s"]
                or ordinary["sequence"][0] != -1
                or bank[i]["seconds"][0] != r["feedback_s"]
            ):
                raise ValueError("incorrect baseline or ordinary branch")
            for candidate in [ordinary] + ([pulse] if pulse is not None else []):
                if (
                    len(candidate["sequence"]) != 15
                    or not 0 <= candidate["seconds"] <= 60
                    or candidate["id"] != i
                ):
                    raise ValueError("incorrect retained sequence")
                out["gpu_trials"] += candidate["gpu_trials"]
                out["cpu_rechecks"] += candidate["cpu_rechecks"]
            out["ordinary_rescues"] += int(
                ordinary["seconds"] == 60 and not ordinary["latched_low"]
            )
            out["extra_pulse_rescues"] += int(
                pulse is not None
                and pulse["seconds"] == 60
                and not pulse["latched_low"]
            )
            out["correction_bank_rescues"] += int(
                max(bank[i]["seconds"]) == 60 and not any(bank[i]["locked"])
            )
        stats["moving" if mode else "rest"] = out
    recovered = {
        i
        for i, r in all_prepared.items()
        if any(
            s and s["seconds"] == 60 and not s["latched_low"]
            for s in (r["ordinary"], r["pulse_allowed"])
        )
    }
    timing = index(
        read_rows(RUN / "timing.jsonl"), lambda r: (r["id"], r["delay"], r["axes"])
    )
    switches = (
        (0, "both"),
        (3, "both"),
        (5, "both"),
        (8, "both"),
        (0, "roll"),
        (0, "pitch"),
    )
    require_keys(timing, {(i, t, a) for i in recovered for t, a in switches})
    for mode, key in ((False, "rest"), (True, "moving")):
        ids = [i for i in recovered if ref[i]["moving"] == mode]
        stats[key]["same_sequence_held"] = {
            f"{t}/{a}": sum(
                timing[i, t, a]["censored"] and not timing[i, t, a]["latched_low"]
                for i in ids
            )
            for t, a in switches
        }
        if stats[key]["same_sequence_held"]["0/both"] != len(ids):
            raise ValueError("a selected rescue failed its timing control")
    for name in ("search", "bank", "timing"):
        pack(RUN / (name + ".jsonl"), DEST / (name + ".jsonl.gz"))
    return primary, stats


def checked_preparations(primary):
    reference = index(archive_rows(DATA / (primary + ".jsonl.gz")), lambda r: r["id"])
    profiles = {
        c["id"]: c["options"].get("profile")
        for c in json.loads(
            gzip.decompress((DATA / "dev.manifest.json.gz").read_bytes())
        )["cases"]
    }
    hard = {i for i, r in reference.items() if r["group"] == "combined"}
    arms = index(
        read_rows(RUN / "empty-roll.jsonl"), lambda r: (r["id"], tuple(r["mode"]))
    )
    require_keys(arms, {(i, (d, -1)) for i in hard for d in (-1, 0, 1)})
    for i in hard:
        if any(arms[i, (0, -1)][k] != v for k, v in reference[i].items()):
            raise ValueError("original empty wrist preparation did not reproduce")
    if any(
        r["policy"] != primary or r["low_ticks"] or r["latched_low"]
        for r in arms.values()
    ):
        raise ValueError("different gain or ordinary range violation")
    portfolio = [
        r
        for f in ("controls", "gain1", "gain2", "gain3")
        for r in archive_rows(DATA / (f + ".jsonl.gz"))
    ]
    witnesses = read_rows(RUN / "search.jsonl")
    result = {}
    for m, k in ((False, "rest"), (True, "moving")):
        ids = {i for i in hard if reference[i]["moving"] == m}
        known = {
            r["id"]
            for r in portfolio
            if r["id"] in ids and r["censored"] and not r["latched_low"]
        }
        known.update(
            r["id"]
            for r in witnesses
            if r["id"] in ids
            and any(
                s and s["seconds"] == 60 and not s["latched_low"]
                for s in (r["ordinary"], r["pulse_allowed"])
            )
        )
        held = {d: {i for i in ids if arms[i, (d, -1)]["censored"]} for d in (-1, 0, 1)}
        result[k] = {
            "held_by_roll": {str(d): len(h) for d, h in held.items()},
            "prior_controls_and_search": len(known),
            "any_preparation": len(set.union(*held.values())),
            "union_of_all_witnesses": len(set.union(known, *held.values())),
            "held_by_profile": {
                (profile or "synthetic"): {
                    str(d): sum(i in h for i in ids if profiles[i] == profile)
                    for d, h in held.items()
                }
                for profile in ("left-low", "tip-low", "right-low", None)
            },
        }
    pack(RUN / "empty-roll.jsonl", DEST / "empty-roll.jsonl.gz")
    return result


def fresh_pair(fresh, primary, paths, workers):
    labels = [primary, "parent"]
    controllers = [(p, str(paths[p])) for p in labels]
    meta = {
        "cases": fresh,
        "controllers": {
            p: hashlib.sha256(paths[p].read_bytes()).hexdigest() for p in labels
        },
        "labels": labels,
    }
    f = RUN / "fresh.jsonl"
    manifest = RUN / "fresh.manifest.json"
    if (f.exists() and not manifest.exists()) or (
        manifest.exists() and json.loads(manifest.read_bytes()) != meta
    ):
        raise ValueError("fresh evaluation checkpoint or releases changed")
    write(manifest, meta)
    prior = index(read_rows(f), lambda r: (r["id"], r["policy"])) if f.exists() else {}
    jobs = [(c, p) for c in fresh for p in labels if (c["id"], p) not in prior]
    if jobs:
        with (
            ProcessPoolExecutor(
                workers, initializer=init_worker, initargs=(controllers, True)
            ) as pool,
            f.open("a") as stream,
        ):
            for row in pool.map(run_one, jobs):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    rows = index(read_rows(f), lambda r: (r["id"], r["policy"]))
    require_keys(rows, {(c["id"], p) for c in fresh for p in labels})
    if any(
        r["pulse_tick"] is not None or r["low_ticks"] or r["latched_low"]
        for r in rows.values()
    ):
        raise ValueError("fresh evaluation left ordinary range")
    pack(f, DEST / "fresh.jsonl.gz")
    pack(manifest, DEST / "fresh.manifest.json.gz")
    return {
        "results": paired_stats(rows, index(fresh, lambda c: c["id"]), labels, 60),
        "changed_releases_by_field": {
            k: sum(
                rows[c["id"], primary][k] != rows[c["id"], "parent"][k] for c in fresh
            )
            for k in ("time_s", "writes", "stop", "end_mm", "latched_low")
        },
        "paired": paired_differences(fresh, rows, labels, primary, ["parent"], 60)[
            "parent"
        ],
    }


def collect(workers):
    DEST.mkdir(exist_ok=True)
    original, search = search_summary()
    dev = list(cases("dev6", 72, 60, True))
    fresh = [
        dict(c, id=c["id"].replace("dev6-", "correction-confirm-"))
        for c in cases("dev6", 36, 60, True, release_seed=9538711)
    ]
    occupied = {c["seed"] for c in dev + fresh}
    if len(occupied) != 1080:
        raise ValueError("overlapping evaluation releases")
    for f in [
        DATA / "easy-dev.manifest.json.gz",
        *(OUT / "preposition-test5").glob("*.manifest.json.gz"),
    ]:
        occupied.update(
            c["seed"] for c in json.loads(gzip.decompress(f.read_bytes()))["cases"]
        )
    for n in (1, 2, 3):
        for r in archive_rows(DATA / f"train{n}.jsonl.gz"):
            occupied.update(c["seed"] for c in r["releases"])
    by_id = index(dev, lambda c: c["id"])
    summary = {}
    paths = {}
    for n, seed in enumerate(SEEDS, 1):
        label = f"choice{n}"
        paths[label] = RUN / (label + ".json")
        cfg = json.loads(paths[label].read_bytes())
        parent = DATA / f"gain{n}.json"
        releases = draws(seed)
        ids = [c["seed"] for c in releases]
        rows = read_rows(RUN / f"train{n}.jsonl")
        if (
            [r["seed"] for r in rows] != ids
            or len(set(ids)) != 624
            or set(ids) & occupied
        ):
            raise ValueError("training overlaps or unexpected paired releases")
        occupied.update(ids)
        for c, r in zip(releases, rows, strict=True):
            if (
                len(r["seconds"]) != len(DIRECTIONS)
                or any(r["locked"])
                or any(not 0 <= s <= 9 for s in r["seconds"])
                or c["group"] != r["group"]
                or c["moving"] != r["moving"]
            ):
                raise ValueError("incorrect matched returns")
        if (
            cfg["seed"] != seed
            or cfg["tree"] != fit(rows)
            or cfg["parameters"] != json.loads(parent.read_bytes())["parameters"]
            or cfg["parent_sha256"] != hashlib.sha256(parent.read_bytes()).hexdigest()
        ):
            raise ValueError("frozen trained tree differs from returns or parent")
        baseline = archive_rows(DATA / f"gain{n}.jsonl.gz")
        results = read_rows(RUN / f"dev{n}.jsonl")
        meta = json.loads((RUN / f"dev{n}.manifest.json").read_bytes())
        if meta != {
            "cases": dev,
            "controllers": {
                label: hashlib.sha256(paths[label].read_bytes()).hexdigest()
            },
            "labels": [label],
        }:
            raise ValueError("changed development releases or weights")
        lookup = index([*results, *baseline], lambda r: (r["id"], r["policy"]))
        names = [label, f"gain{n}"]
        require_keys(lookup, {(i, p) for i in by_id for p in names})
        if any(
            r["low_ticks"] or r["latched_low"] or r["pulse_tick"] is not None
            for r in results
        ):
            raise ValueError("development controller exited ordinary range")
        s = paired_stats(lookup, by_id, names, 60)[label]
        s["paired_vs_parent"] = paired_differences(
            dev, lookup, names, label, [names[1]], 60
        )[names[1]]
        s["tail_s"] = mean(sorted(r["time_s"] for r in results)[:72])
        s["training_nondefault"] = sum(
            r["features"] is not None and tree_action(cfg["tree"], r["features"]) != 0
            for r in rows
        )
        s["changed_dev_durations"] = sum(
            lookup[i, label]["time_s"] != lookup[i, names[1]]["time_s"] for i in by_id
        )
        summary[label] = s
        (DEST / (label + ".json")).write_bytes(paths[label].read_bytes())
        for name in (f"dev{n}", f"train{n}"):
            pack(RUN / (name + ".jsonl"), DEST / (name + ".jsonl.gz"))
    primary = max(
        summary,
        key=lambda p: (
            -summary[p]["low_latches"],
            summary[p]["mean_s"],
            summary[p]["tail_s"],
        ),
    )
    hard = ("slippery/rest", "slippery/moving", "combined/rest", "combined/moving")
    passed = summary[primary]["cells"]["nominal/rest"]["held"] >= 69 and all(
        not s["low_latches"] and min(s["cells"][k]["held"] for k in hard) >= 58
        for s in summary.values()
    )
    paths["parent"] = DATA / f"gain{primary[-1]}.json"
    report = {
        "searched_parent": original,
        "search": search,
        "empty_roll": checked_preparations(original),
        "primary": primary,
        "development_gate": passed,
        "results": summary,
        "training_trajectories": 3 * 624 * len(DIRECTIONS),
    }
    write(DEST / "selection.json", report)
    if workers:
        report["fresh"] = fresh_pair(fresh, primary, paths, workers)
        write(DEST / "selection.json", report)
    print(primary, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh-workers", type=int, default=0)
    collect(p.parse_args().fresh_workers)
