"""Fit an unconditional empty-tray wrist preparation on fresh releases; score frozen pairs."""

import argparse
import gzip
import hashlib
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from statistics import mean

from archive_wrist_study import OUT, ROOT, index, require_keys

from sim.eval_retention import cases, init_worker, run_one
from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv
from sim.retention_sequence import PreparedSequencePolicy
from sim.train_retention_pulse import finish_batch, outcome

FINE = OUT / "fine-sequence"
PARENTS = json.loads((FINE / "selection.json").read_bytes())["winners"]
SEEDS = (116391, 349167, 871369)
MODES = list(itertools.product((-1, 0, 1), repeat=2))
RUNDIR = ROOT.parents[1] / "outputs/retention-training/preposition"


def write(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def fresh(seed):
    regular = list(cases("dev5", 18, 9.0, True, release_seed=seed))
    extra = [
        c
        for c in cases("dev5", 54, 9.0, True, release_seed=seed + 1)
        if c["group"] == "combined" and c["options"].get("profile") == "right-low"
    ]
    return regular + extra


def frozen_policy(recipe):
    raw = (FINE / (recipe["policy"] + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != recipe["policy_sha256"]:
        raise ValueError("frozen wrist checkpoint differs")
    return {
        "kind": "prepared-wrist-sequence-v1",
        "parent": json.loads(raw),
        "parent_sha256": recipe["policy_sha256"],
        "empty_wrist_directions": recipe["mode"],
        "allow_loaded_pulse": recipe.get("allow_loaded_pulse", True),
    }


def setup(n, ordinary_only):
    if ordinary_only:
        return SEEDS[n - 1] + 618271, [(0, 0), (-1, -1), (0, -1), (1, -1)]
    return SEEDS[n - 1], MODES


def train(n, out, ordinary_only):
    from sim.retention_mjwarp import WarpRelease

    env = PulseEnv()
    label = PARENTS[n - 1]
    raw = (FINE / (label + ".json")).read_bytes()
    model = json.loads(raw)
    seed, modes = setup(n, ordinary_only)
    scenes = fresh(seed)
    actor = {"parent": model, "allow_loaded_pulse": not ordinary_only}
    rows = []
    with (out / f"train{n}.jsonl").open("x") as f:
        for offset in range(0, len(scenes), 6):
            groups = {}
            for c in scenes[offset : offset + 6]:
                for mode in modes:
                    _, info = env.reset(
                        seed=c["seed"],
                        options=dict(
                            c["options"],
                            contact=Contact(*c["contact"]),
                            empty_wrist_directions=mode,
                        ),
                    )
                    source = copy(env)
                    source.m, source.d = copy(env.m), copy(env.d)
                    groups.setdefault(frozenset(source.support_ids), []).append(
                        (c, mode, info["preparation"], source)
                    )
            for group in groups.values():
                sources = [row[-1] for row in group]
                batch = WarpRelease(sources[0], 1, sources[1:])
                finish_batch(batch, [PreparedSequencePolicy(actor) for _ in group])
                for (c, mode, motion, _), world in zip(
                    group, batch.worlds, strict=True
                ):
                    row = dict(
                        outcome(world),
                        seed=c["seed"],
                        group=c["group"],
                        moving=c["moving"],
                        mode=mode,
                        pose=motion,
                        profile=c["options"].get("profile"),
                    )
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    rows.append(row)
    env.close()
    require_keys(
        index(rows, lambda r: (r["seed"], tuple(r["mode"]))),
        {(c["seed"], m) for c in scenes for m in modes},
    )
    candidates = []
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        hard = [
            mean(
                r["censored"] and not r["latched_low"]
                for r in group
                if r["group"] == "combined" and r["moving"] == m
            )
            for m in (False, True)
        ]
        candidates.append(
            {
                "mode": mode,
                "locks": sum(r["latched_low"] for r in group),
                "combined_rates": hard,
                "mean_s": mean(r["time_s"] for r in group),
            }
        )
    best = max(
        candidates,
        key=lambda r: (
            -r["locks"],
            min(r["combined_rates"]),
            r["mean_s"],
            r["mode"] == (0, 0),
        ),
    )
    write(
        out / f"recipe{n}.json",
        {
            "policy": label,
            "policy_sha256": hashlib.sha256(raw).hexdigest(),
            "release_seed": seed,
            "allow_loaded_pulse": not ordinary_only,
            "mode": best["mode"],
            "candidates": candidates,
        },
    )
    write(
        out / f"policy{n}.json",
        frozen_policy(json.loads((out / f"recipe{n}.json").read_bytes())),
    )


def cohort(name):
    if name == "fresh_dev":
        return [
            dict(c, id=c["id"].replace("dev5-", "prepare-confirm-"))
            for c in cases("dev5", 54, 60, True, release_seed=1523709)
        ]
    if name == "long":
        from development_long_hold import manifest

        return manifest()
    file = ROOT / (
        "evaluation/poses.manifest.json.gz"
        if name == "poses"
        else "mjwarp-robust-policy/dev.manifest.json.gz"
    )
    return json.loads(gzip.decompress(file.read_bytes()))["cases"]


def evaluate(job):
    c, label, mode, arm = job
    task = dict(c, options=dict(c["options"], empty_wrist_directions=mode))
    row = run_one((task, label))
    from sim.eval_retention import ENV

    return dict(
        row, mode=mode, arm=arm, release_seed=c["seed"], preparation=ENV.preparation
    )


def run_eval(name, out, workers, labels):
    cs = cohort(name)
    if name == "drift":
        label = json.loads((FINE / "selection.json").read_bytes())["primary"]
        jobs = [
            (
                dict(c, options=dict(c["options"], empty_pitch_retained=f)),
                label,
                (0, -1),
                str(f),
            )
            for c in cs
            if c["group"] == "combined"
            for f in (0.0, 0.5, 0.75, 1.0)
        ]
    elif name in ("diagnose", "sensitivity"):
        if name == "sensitivity":
            from preposition_pitch_fit import fit

            parameters = fit()["parameters"]
            cs = [
                dict(c, options=dict(c["options"], empty_pitch_fit=parameters))
                for c in cs
                if c["group"] == "combined"
            ]
        label = json.loads((FINE / "selection.json").read_bytes())["primary"]
        jobs = [
            (c, label, m, "diagnostic")
            for c in cs
            for m in (MODES if c["group"] == "combined" else [(0, 0)])
        ]
    else:
        recipes = [json.loads((out / f"recipe{n}.json").read_bytes()) for n in labels]
        arms = (
            ("prepared", "unchanged")
            if name in ("long", "poses", "fresh_dev")
            or not all(r.get("allow_loaded_pulse", True) for r in recipes)
            else ("prepared",)
        )
        jobs = [
            (c, r["policy"], (r["mode"] if arm == "prepared" else (0, 0)), arm)
            for c in cs
            for r in recipes
            for arm in arms
        ]
    sources = [
        (label, str(FINE / (label + ".json")))
        for label in sorted({job[1] for job in jobs})
    ]
    if name not in ("diagnose", "sensitivity", "drift"):
        sources = []
        for n, r in zip(labels, recipes, strict=True):
            path = out / f"policy{n}.json"
            model = frozen_policy(r)
            if not path.exists():
                write(path, model)
            elif json.loads(path.read_bytes()) != model:
                raise ValueError("checkpoint differs from the selected preparation")
            sources.append((r["policy"], str(path)))
    with (
        (out / (name + ".jsonl")).open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=init_worker, initargs=(sources, True)
        ) as pool,
    ):
        for row in pool.map(evaluate, jobs, chunksize=2):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task",
        choices=(
            "train",
            "dev",
            "long",
            "poses",
            "diagnose",
            "sensitivity",
            "drift",
            "fresh_dev",
        ),
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    p.add_argument("--out", type=Path, default=RUNDIR)
    p.add_argument("--ordinary-only", action="store_true")
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.task == "train":
        for n in a.seeds:
            train(n, a.out, a.ordinary_only)
    else:
        run_eval(a.task, a.out, a.workers, a.seeds)
