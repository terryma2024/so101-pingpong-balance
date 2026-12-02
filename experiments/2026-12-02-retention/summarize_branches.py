"""Verify aligned release IDs and archive the option, timing and positioning experiments."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from search_single_pulse import ROOT


def rows(path):
    data = (
        gzip.decompress(path.read_bytes())
        if path.suffix == ".gz"
        else path.read_bytes()
    )
    return [json.loads(l) for l in data.splitlines()]


def main():
    runs = ROOT.parents[1] / "outputs/retention-training"
    out = ROOT / "evaluation/release-control"
    out.mkdir(exist_ok=True)
    archive = ROOT / "mjwarp-robust-policy"
    references = rows(archive / "dev.jsonl.gz")
    baseline = {r["id"]: r for r in references if r["policy"] == "v5"}
    gpu = {r["id"]: r for r in references if r["policy"] == "s2-8"}
    dev = json.loads(gzip.decompress((archive / "dev.manifest.json.gz").read_bytes()))[
        "cases"
    ]
    combined = {c["id"] for c in dev if c["group"] == "combined"}
    trials = rows(runs / "dev5-hard-search.jsonl")
    extra = rows(runs / "dev5-free-approach.jsonl")
    uncovered = {r["id"] for r in trials}
    still = {
        r["id"] for r in trials if not (r["seconds"] == 60 and not r["latched_low"])
    }
    if (
        len(uncovered) != len(trials)
        or still != {r["id"] for r in extra}
        or len(extra) != len(still)
    ):
        raise ValueError("incomplete targeted search")
    slopes = json.loads((runs / "dev5-slope-authority.json").read_text())
    outcomes = rows(runs / "dev5-branch-replay.jsonl")
    model = json.loads((runs / "branch-fit-1.json").read_text())
    expected = {
        (case, at, opt)
        for case in combined
        for at in (6, 12)
        for opt in model["options"][1:]
    }
    if expected != {(r["case"], r["at"], r["option"]) for r in outcomes} or len(
        outcomes
    ) != len(expected):
        raise ValueError("incomplete branch comparisons")
    prefixes = {}
    for r in outcomes:
        key = (r["case"], r["at"])
        if prefixes.setdefault(key, r["features"]) != r["features"]:
            raise ValueError("option affected observation before selection")
    caps = {}
    for at in (6, 12):
        possible = {r["case"] for r in outcomes if r["at"] == at and r["full60"]}
        caps[at] = [
            sum(
                baseline[i]["censored"] or i in possible
                for i in combined
                if baseline[i]["moving"] == mov
            )
            for mov in (False, True)
        ]
    train = rows(runs / "branch-fit-1.jsonl")
    validation = rows(runs / "branch-eval-1.jsonl")
    seeds = {r["release_seed"] for r in train}
    if (
        len(train) != 360
        or len(seeds) != len(train)
        or seeds & {c["seed"] for c in dev}
    ):
        raise ValueError("invalid training partition")
    if len(validation) != len(baseline) or {r["case"] for r in validation} != set(
        baseline
    ):
        raise ValueError("incomplete policy validation")
    pose = rows(runs / "mjwarp-robust-v1/pose-study.jsonl")
    poses = json.loads(
        gzip.decompress(
            (runs / "mjwarp-robust-v1/pose-study.manifest.json.gz").read_bytes()
        )
    )
    if len(pose) != 240 or {r["id"] for r in pose} != {c["id"] for c in poses["cases"]}:
        raise ValueError("incomplete identical-command pose study")
    prep = rows(runs / "dev5-preload.jsonl")
    modes = ("reference", "roll", "pitch", "both")
    if len(prep) != 4 * len(dev) or {(r["case"], r["mode"]) for r in prep} != {
        (c["id"], m) for c in dev for m in modes
    }:
        raise ValueError("incomplete preload comparisons")
    if any(
        (r["time_s"], r["latched_low"], r["pulse_tick"])
        != (
            gpu[r["case"]]["time_s"],
            gpu[r["case"]]["latched_low"],
            gpu[r["case"]]["pulse_tick"],
        )
        for r in prep
        if r["mode"] == "reference"
    ):
        raise ValueError("reference changed")
    results = {
        "privileged_search": {
            k: {
                "cases": len(rs),
                "gpu_trials": sum(r["gpu_trials"] for r in rs),
                "cpu_rechecks": sum(r["cpu_rechecks"] for r in rs),
                "saved": [
                    r["id"] for r in rs if r["seconds"] == 60 and not r["latched_low"]
                ],
                "max_unsaved_s": max(r["seconds"] for r in rs if r["seconds"] < 60),
            }
            for k, rs in [("immediate_staging", trials), ("free_approach", extra)]
        },
        "initially_uncovered_guard_s_median": median(
            gpu[k]["stop_s"] for k in uncovered
        ),
        "above_optimistic_static_limit": [
            r["id"] for r in slopes if r["id"] in still and r["above_static_limit"]
        ],
        "post_release_branch_best_in_hindsight_rest_moving": caps,
        "branch_training": {
            "releases": len(train),
            "rollouts": len(train) * len(model["options"]),
            "improvement_over_half_second": sum(
                max(r["seconds"]) - r["seconds"][0] > 0.5 for r in train
            ),
        },
        "branch_policy": {
            "development_releases": len(validation),
            "mean_s": mean(r["time_s"] for r in validation),
            "low_latches": sum(r["latched_low"] for r in validation),
            "max_change_vs_v5_s": max(
                abs(r["time_s"] - baseline[r["case"]]["time_s"]) for r in validation
            ),
        },
        "identical_command": {
            "all_five": sum(
                all(s["censored"] for s in pose if s["id"].rsplit("-", 1)[0] == k)
                for k in {r["id"].rsplit("-", 1)[0] for r in pose}
            ),
            "low_latches": sum(r["latched_low"] for r in pose),
            "full60": {
                f"{g}/{m}": sum(
                    r["censored"] for r in pose if r["group"] == g and r["moving"] == m
                )
                for g in ("combined", "repeatability")
                for m in (False, True)
            },
        },
        "preload": {},
    }
    for mode in modes:
        rs = [r for r in prep if r["mode"] == mode]
        results["preload"][mode] = {
            "mean_s": mean(r["time_s"] for r in rs),
            "low_latches": sum(r["latched_low"] for r in rs),
            "full60": {
                f"{g}/{'moving' if m else 'rest'}": sum(
                    r["full60"] for r in rs if r["group"] == g and r["moving"] == m
                )
                for g in sorted({r["group"] for r in rs})
                for m in (False, True)
            },
        }
    for name in (
        "dev5-hard-search.jsonl",
        "dev5-free-approach.jsonl",
        "dev5-slope-authority.json",
        "dev5-branch-replay.jsonl",
        "branch-fit-1.jsonl",
        "branch-eval-1.jsonl",
        "dev5-preload.jsonl",
        "mjwarp-robust-v1/pose-study.jsonl",
    ):
        (out / (Path(name).name + ".gz")).write_bytes(
            gzip.compress((runs / name).read_bytes(), mtime=0)
        )
    for name in ("branch-fit-1.json", "mjwarp-robust-v1/pose-study.manifest.json.gz"):
        (out / Path(name).name).write_bytes((runs / name).read_bytes())
    results["files"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.glob("*"))
        if p.name != "summary.json"
    }
    (out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
