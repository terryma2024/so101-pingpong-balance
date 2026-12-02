"""Verify frozen empty-tray feedback networks and compare them to matched original networks."""

import argparse
import hashlib
import json
from collections import Counter
from statistics import mean

from archive_sequence import followup_cohorts
from archive_wrist_study import (
    OUT,
    RUNS,
    index,
    pack,
    policy_stats,
    read_rows,
    require_keys,
)
from preposition_evidence import held, ranking, read_gz
from preposition_study import FINE, PARENTS, RUNDIR, cohort, write

TRAIN_SEEDS = (5198327, 6468213, 9715927)
RUN = RUNS / "preposition-network"
DEST = OUT / "preposition-network"


def validate_eval(path, paths, manifest):
    meta = json.loads(path.with_suffix(".manifest.json").read_bytes())
    if meta["cases"] != manifest or meta["controllers"] != {
        k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()
    }:
        raise ValueError("incorrect development cases or weights")
    r = index(read_rows(path), lambda r: (r["id"], r["policy"]))
    require_keys(r, {(c["id"], k) for c in manifest for k in paths})
    return r


def collect(follow):
    DEST.mkdir(parents=True, exist_ok=True)
    original = cohort("dev")
    cs = index(original, lambda c: c["id"])
    seed_set = {c["seed"] for c in [*original, *cohort("fresh_dev"), *cohort("poses")]}
    for stage in ("sequence", "fine-sequence", "opening"):
        for f in (OUT / stage).glob("*-train.jsonl.gz"):
            seed_set.update(r["seed"] for r in read_gz(f))
    for base in (RUNDIR, RUNDIR.with_name("preposition-ordinary")):
        for f in base.glob("train*.jsonl"):
            seed_set.update(r["seed"] for r in read_rows(f))
    ref = index(read_gz(FINE / "dev.jsonl.gz"), lambda r: (r["id"], r["policy"]))
    basefiles = {f"base{n}": RUN / f"baseline{n}.json" for n in (2, 3)}
    independent = validate_eval(RUN / "baseline-dev.jsonl", basefiles, original)
    baseline = {
        r["id"]: r for r in read_rows(RUNDIR / "dev.jsonl") if r["policy"] == PARENTS[0]
    }
    if not all(r["mode"] == [0, -1] for r in baseline.values()):
        raise ValueError("parent 1 reference used a different starting posture")
    files = {f"prepared{n}": RUN / f"seed{n}/policy-8.json" for n in (1, 2, 3)}
    dev = validate_eval(RUN / "dev.jsonl", files, original)
    stats = {}
    episodes = 0
    for n, (label, path) in enumerate(files.items(), 1):
        parent = PARENTS[n - 1]
        cfg = json.loads(path.read_bytes())
        if (
            cfg["kind"] != "sequence-pulse-v1"
            or cfg["empty_wrist_directions"] != [0, -1]
            or not cfg["require_release_frame"]
            or cfg["iteration"] != 8
            or cfg["seed"] != TRAIN_SEEDS[n - 1]
            or cfg["parent_sha256"]
            != hashlib.sha256((FINE / (parent + ".json")).read_bytes()).hexdigest()
        ):
            raise ValueError("incorrect prepared feedback checkpoint")
        training = path.with_name("train.jsonl")
        rows = read_rows(training)
        fresh = index([r for r in rows if not r["replay"]], lambda r: r["seed"])
        if len(fresh) != 224 or fresh.keys() & seed_set:
            raise ValueError("incomplete or overlapping training releases")
        seed_set.update(fresh)
        saved = set()
        for step in range(1, 9):
            batch = [r for r in rows if r["update"] == step]
            new = [r for r in batch if not r["replay"]]
            replay = [r for r in batch if r["replay"]]
            if (
                Counter(r["pitch_retained"] for r in new)
                != {1: 14, 0.75: 7, 0.5: 4, 0: 3}
                or sum(r["pose_index"] is not None for r in new) != 4
                or len(replay) != min(6, len(saved))
                or not {r["seed"] for r in replay} <= saved
            ):
                raise ValueError(
                    "unexpected preparation distribution or repeated release"
                )
            for r in batch:
                if (
                    len(r["seconds"]) != 12
                    or len(r["locked"]) != 12
                    or r["horizon"] != (6 if step <= 4 else 9)
                ):
                    raise ValueError("incorrect matched training group")
            saved.update(
                r["seed"]
                for r in new
                if r["seconds"][0] + 0.5 < r["horizon"]
                and any(
                    t == r["horizon"] and not k
                    for t, k in zip(r["seconds"][1:], r["locked"][1:], strict=True)
                )
            )
        episodes += len(rows) * 12
        new = [dev[i, label] for i in cs]
        old = {i: ref[i, parent] for i in cs}
        same = baseline if n == 1 else {i: independent[i, f"base{n}"] for i in cs}
        s = policy_stats(new, old, cs)
        s["paired_vs_original"] = s.pop("paired_vs_v5")
        s["paired_vs_same_preparation"] = policy_stats(new, same, cs)["paired_vs_v5"]
        s["parent_same_preparation_full60"] = policy_stats(
            list(same.values()), old, cs
        )["full60"]
        s["parent_same_preparation_mean_s"] = mean(r["time_s"] for r in same.values())
        s["parent_same_preparation_locks"] = sum(
            r["latched_low"] for r in same.values()
        )
        s["worst_decile_s"] = mean(sorted(r["time_s"] for r in new)[:54])
        right = [
            i
            for i, c in cs.items()
            if c["group"] == "combined"
            and c["moving"]
            and c["options"].get("profile") == "right-low"
        ]
        s["right_low_moving_full60"] = sum(held(dev[i, label]) for i in right)
        stats[label] = s
        (DEST / (label + ".json")).write_bytes(path.read_bytes())
        pack(training, DEST / f"seed{n}-train.jsonl.gz")
    primary = max(stats, key=lambda l: ranking(stats[l]))
    cells = ("slippery/rest", "slippery/moving", "combined/rest", "combined/moving")
    passed = stats[primary]["full60"]["nominal/rest"] >= 52 and all(
        s["low_latches"] == 0 and min(s["full60"][k] for k in cells) >= 44
        for s in stats.values()
    )
    summary = {
        "primary": primary,
        "development_gate": passed,
        "training_releases": 672,
        "training_trajectories": episodes,
        "results": stats,
    }
    if follow:
        n = int(primary[-1])
        summary["followup_by_seed"] = {
            label: followup_cohorts(
                DEST,
                files[label],
                {i: dev[i, label] for i in cs},
                RUN / f"long{j}.jsonl",
                RUN / "poses.jsonl",
                label,
                f"long-{label}.jsonl.gz",
            )
            for j, label in enumerate(files, 1)
        }
        summary["followup"] = summary["followup_by_seed"][primary]
        original_long = read_rows(RUNDIR / "long.jsonl")
        original_pose = read_rows(RUNDIR / "poses.jsonl")
        arms = [
            r
            for r in original_long
            if r["policy"] == PARENTS[n - 1] and r["arm"] == "unchanged"
        ]
        pose = [
            r
            for r in original_pose
            if r["policy"] == PARENTS[n - 1] and r["arm"] == "unchanged"
        ]
        require_keys({r["id"] for r in arms}, {c["id"] for c in cohort("long")})
        by_pose = index(pose, lambda r: r["id"])
        require_keys(by_pose, {c["id"] for c in cohort("poses")})
        summary["parent_unchanged"] = {
            "held300": sum(held(r) for r in arms),
            "mean300_s": mean(r["time_s"] for r in arms),
            "five_pose_held": sum(
                all(held(by_pose[f"{i}-p{j}"]) for j in range(5))
                for i in {c["base_id"] for c in cohort("poses")}
            ),
            "pose_low_latches": sum(r["latched_low"] for r in pose),
        }
    for name in ("dev", "baseline-dev"):
        pack(RUN / (name + ".jsonl"), DEST / (name + ".jsonl.gz"))
    write(DEST / "selection.json", summary)
    print(primary, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--follow", action="store_true")
    collect(p.parse_args().follow)
