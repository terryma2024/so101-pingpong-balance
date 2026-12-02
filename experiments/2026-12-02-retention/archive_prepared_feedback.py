"""Check the prepared speed-feedback training and fresh four-profile CPU evaluation."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
from archive_sequence import pose_stats
from archive_wrist_study import OUT, RUNS, index, pack, read_rows, require_keys
from preposition_formal import paired_stats
from preposition_study import write
from summarize_retention import comparison
from train_prepared_feedback import SEEDS, OrdinaryFeedback, releases

from sim.eval_retention import cases, init_worker, run_one
from sim.retention_feedback import HIGH, INITIAL, LOW

RUN = RUNS / "prepared-feedback6"
DEST = OUT / "prepared-feedback6"


def training(n, seed, occupied):
    source = RUN / str(seed)
    log = read_rows(source / "train.jsonl")
    if len(log) != 8:
        raise ValueError("incomplete training")
    center = INITIAL.copy()
    for step, row in enumerate(log):
        horizon = 6 if step < 4 else 12
        batch = releases(seed, step, horizon)
        ids = [c["seed"] for c in batch]
        if len(set(ids)) != 48 or occupied.intersection(ids):
            raise ValueError("overlapping training or evaluation release")
        occupied.update(ids)
        if (
            row["generation"] != step + 1
            or row["horizon"] != horizon
            or row["releases"]
            != [
                {
                    "seed": c["seed"],
                    "domain": c["domain"],
                    "group": c["group"],
                    "moving": c["moving"],
                    "profile": c["options"].get("profile"),
                    "retained": c["options"]["empty_pitch_retained"],
                }
                for c in batch
            ]
        ):
            raise ValueError("unexpected training release distribution")
        pop = np.asarray(row["candidates"])
        times = np.asarray(row["seconds"])
        if (
            pop.shape != (16, 12)
            or not np.array_equal(pop[0], center)
            or not np.all((LOW <= pop) & (pop <= HIGH))
            or times.shape != (16, 48)
            or not np.all((times >= 0) & (times <= horizon))
        ):
            raise ValueError("invalid population or physical retention")
        terms = []
        for domain in ("dev6", "mobile6"):
            for hard in (False, True):
                ix = [
                    i
                    for i, c in enumerate(batch)
                    if c["domain"] == domain and (c["group"] == "combined") == hard
                ]
                terms.append(times[:, ix].mean(axis=1))
        elite = np.argsort(-np.mean(terms, axis=0), kind="stable")[:4]
        if elite.tolist() != row["elite"]:
            raise ValueError("selection does not match the four registered terms")
        center = 0.3 * center + 0.7 * pop[elite].mean(axis=0)
    path = source / "policy.json"
    cfg = json.loads(path.read_bytes())
    if (
        cfg["kind"] != "retention-feedback-v1"
        or cfg["seed"] != seed
        or cfg["empty_wrist_directions"] != [0, -1]
        or not np.array_equal(center, cfg["parameters"])
    ):
        raise ValueError("frozen feedback differs from its training history")
    (DEST / f"gain{n}.json").write_bytes(path.read_bytes())
    pack(source / "train.jsonl", DEST / f"train{n}.jsonl.gz")
    return path


def cpu_cohort(manifest, paths, prefix):
    by_id = index(manifest, lambda c: c["id"])
    all_rows = {}
    for name in ["controls", "gain1", "gain2", "gain3"]:
        controls = name == "controls"
        labels = ["fixed", "rule", "pulse-rule", "previous"] if controls else [name]
        meta = {
            "labels": labels,
            "controllers": {
                k: hashlib.sha256(paths[k].read_bytes()).hexdigest()
                for k in labels
                if k in paths
            },
            "cases": manifest,
        }
        if controls:
            meta["baseline_preparation"] = [0, -1]
        f = RUN / f"{prefix}{name}.manifest.json"
        if json.loads(f.read_bytes()) != meta:
            raise ValueError("different CPU scenario, baseline preparation or weights")
        rows = index(
            read_rows(RUN / f"{prefix}{name}.jsonl"), lambda r: (r["id"], r["policy"])
        )
        require_keys(rows, {(c, k) for c in by_id for k in labels})
        for (i, p), r in rows.items():
            if (
                not 0 <= r["time_s"] <= 60
                or (r["censored"] and r["time_s"] != 60)
                or any(r[k] != by_id[i][k] for k in ("group", "moving", "family"))
                or (
                    p != "pulse-rule"
                    and (
                        r["latched_low"]
                        or r["low_ticks"]
                        or r["pulse_tick"] is not None
                    )
                )
            ):
                raise ValueError("invalid CPU outcome or loaded control")
        all_rows.update(rows)
        pack(RUN / f"{prefix}{name}.jsonl", DEST / f"{prefix}{name}.jsonl.gz")
        if controls:
            pack(f, DEST / f"{prefix}dev.manifest.json.gz")
    names = ["fixed", "rule", "pulse-rule", "previous", "gain1", "gain2", "gain3"]
    stats = paired_stats(all_rows, by_id, names, 60)
    for p in names:
        stats[p]["tail_s"] = mean(
            sorted(all_rows[i, p]["time_s"] for i in by_id)[: len(by_id) // 10]
        )
        stats[p]["combined_moving_by_profile"] = {
            profile or "synthetic": sum(
                all_rows[i, p]["censored"] and not all_rows[i, p]["latched_low"]
                for i, c in by_id.items()
                if c["group"] == "combined"
                and c["moving"]
                and c["options"]["profile"] == profile
            )
            for profile in ("left-low", "right-low", "tip-low", None)
        }
    return names, stats, all_rows


def paired_differences(manifest, rows, names, primary, references, horizon):
    groups = {}
    for c in manifest:
        group = groups.setdefault((c["group"], c["moving"]), {p: [] for p in names})
        for p in names:
            group[p].append(rows[c["id"], p])
    return {
        p: comparison(list(groups.values()), p, primary, horizon) for p in references
    }


def collect(long_workers):
    DEST.mkdir(exist_ok=True)
    manifest = list(cases("dev6", 72, 60, True))
    occupied = {c["seed"] for c in manifest}
    easy = list(cases("dev6-mobile", 24, 60, True))
    easy_ids = {c["seed"] for c in easy}
    if len(occupied) != 720 or len(easy_ids) != 240 or easy_ids & occupied:
        raise ValueError("development releases overlap")
    occupied.update(easy_ids)
    for split in ("formal300", "stress5", "mobile5"):
        meta = json.loads(
            gzip.decompress(
                (OUT / "preposition-test5" / f"{split}.manifest.json.gz").read_bytes()
            )
        )
        seeds = {c["seed"] for c in meta["cases"]}
        if seeds & occupied:
            raise ValueError("previous formal releases overlap")
        occupied.update(seeds)
    paths = {"previous": OUT / "preposition-ordinary/policy1.json"}
    for n, seed in enumerate(SEEDS, 1):
        paths[f"gain{n}"] = training(n, seed, occupied)
    names, stats, all_rows = cpu_cohort(manifest, paths, "")
    _, easy_stats, easy_rows = cpu_cohort(easy, paths, "easy-")
    primary = max(
        names[-3:],
        key=lambda p: (
            -stats[p]["low_latches"],
            stats[p]["mean_s"],
            stats[p]["tail_s"],
        ),
    )
    hard = ["slippery/rest", "slippery/moving", "combined/rest", "combined/moving"]
    passed = stats[primary]["cells"]["nominal/rest"]["held"] >= 69 and all(
        not stats[p]["low_latches"]
        and min(stats[p]["cells"][k]["held"] for k in hard) >= 58
        for p in names[-3:]
    )
    summary = {
        "primary": primary,
        "development_gate": passed,
        "training_releases": 1152,
        "training_trajectories": 18432,
        "results": stats,
        "paired_vs_controls": paired_differences(
            manifest, all_rows, names, primary, names[:4], 60
        ),
        "easy_results": easy_stats,
        "easy_paired_vs_controls": paired_differences(
            easy, easy_rows, names, primary, names[:4], 60
        ),
    }
    if long_workers:
        summary["poses"] = {}
        for p in names[-3:]:
            f = RUN / f"poses-{p}.jsonl"
            summary["poses"][p] = pose_stats(
                f, p, hashlib.sha256(paths[p].read_bytes()).hexdigest()
            )
            pack(f, DEST / f"poses-{p}.jsonl.gz")
            meta = f.with_suffix(".manifest.json.gz")
            (DEST / meta.name).write_bytes(meta.read_bytes())
        summary["long"] = long_cohort(manifest, primary, paths, all_rows, long_workers)
    write(DEST / "selection.json", summary)
    print(primary, passed)


class OneAxisFeedback(OrdinaryFeedback):
    def __init__(self, config):
        gains, active_axis = config
        super().__init__(gains)
        self.held_axis = 1 - active_axis

    def step(self, obs):
        action = np.array(super().step(obs))
        action[self.held_axis] = 0.0
        return action


def init_long(controllers, primary):
    from sim import eval_retention

    init_worker(controllers, True, [0, -1])
    for axis, name in enumerate(("roll-only", "pitch-only")):
        eval_retention.PULSES[name] = (
            OneAxisFeedback,
            (eval_retention.POLICIES[primary], axis),
        )
        eval_retention.PREPARATIONS[name] = [0, -1]


def initial_motion(chosen, controllers, primary, long_rows):
    from sim import eval_retention

    init_long(controllers, primary)
    records = []
    try:
        for c in chosen:
            first = dict(c, options=dict(c["options"], horizon=6.0))
            trace = []
            outcome = run_one((first, primary), trace)
            if outcome["time_s"] != min(6, long_rows[c["id"], primary]["time_s"]):
                raise ValueError("motion replay differs from the first six seconds")
            data = np.asarray(trace)
            start = eval_retention.ENV.preparation["encoder"]
            goals = c["options"].get("hold_counts", [2093, 2319])
            records.append(
                {
                    "id": c["id"],
                    "duration_s": outcome["time_s"],
                    "max_goal_change_counts": np.abs(data[:, 7:9] - goals)
                    .max(axis=0)
                    .tolist(),
                    "max_encoder_change_counts": np.abs(data[:, 5:7] - start)
                    .max(axis=0)
                    .tolist(),
                }
            )
    finally:
        eval_retention.ENV.close()
    write(DEST / "first-six-seconds.json", records)
    return {
        "releases": len(records),
        "goal_moved": np.count_nonzero(
            [r["max_goal_change_counts"] for r in records], axis=0
        ).tolist(),
        "encoder_moved_one_count": np.sum(
            np.array([r["max_encoder_change_counts"] for r in records]) >= 1, axis=0
        ).tolist(),
    }


def long_cohort(manifest, primary, paths, short, workers):
    chosen = []
    for n in range(10):
        cell = [c for c in manifest if int(c["id"].split("-")[1]) == n]
        rng = np.random.default_rng([3014789, n])
        for j in sorted(rng.choice(len(cell), 6, replace=False)):
            c = cell[j]
            chosen.append(dict(c, options=dict(c["options"], horizon=300.0)))
    labels = ["fixed", "rule", "previous", primary, "roll-only", "pitch-only"]
    controllers = [(p, str(paths[p])) for p in labels if p in paths]
    file = RUN / "long.jsonl"
    expected_meta = {
        "cases": chosen,
        "labels": labels,
        "baseline_preparation": [0, -1],
        "one_axis_parent": primary,
        "controllers": {
            p: hashlib.sha256(paths[p].read_bytes()).hexdigest() for p, _ in controllers
        },
    }
    meta = RUN / "long.manifest.json"
    if meta.exists() and json.loads(meta.read_bytes()) != expected_meta:
        raise ValueError("long cohort changed")
    if file.exists() and not meta.exists():
        raise ValueError("missing long cohort metadata")
    write(meta, expected_meta)
    prior = (
        index(read_rows(file), lambda r: (r["id"], r["policy"]))
        if file.exists()
        else {}
    )
    jobs = [(c, p) for c in chosen for p in labels if (c["id"], p) not in prior]
    if jobs:
        with (
            ProcessPoolExecutor(
                workers, initializer=init_long, initargs=(controllers, primary)
            ) as pool,
            file.open("a") as f,
        ):
            for row in pool.map(run_one, jobs):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
    rows = index(read_rows(file), lambda r: (r["id"], r["policy"]))
    require_keys(rows, {(c["id"], p) for c in chosen for p in labels})
    for key, r in rows.items():
        if (
            (key in short and min(60, r["time_s"]) != short[key]["time_s"])
            or r["low_ticks"]
            or r["latched_low"]
            or not 0 <= r["time_s"] <= 300
            or (r["censored"] and r["time_s"] != 300)
        ):
            raise ValueError("long episode differs from frozen development trajectory")
    pack(file, DEST / "long.jsonl.gz")
    pack(meta, DEST / "long.manifest.json.gz")
    stats = paired_stats(rows, index(chosen, lambda c: c["id"]), labels, 300)
    return {
        "results": stats,
        "first_six_seconds": initial_motion(chosen, controllers, primary, rows),
        "paired_vs_controls": paired_differences(
            chosen, rows, labels, primary, [p for p in labels if p != primary], 300
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-workers", type=int, default=0)
    collect(parser.parse_args().long_workers)
