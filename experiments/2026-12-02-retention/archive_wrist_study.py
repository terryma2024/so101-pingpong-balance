"""Verify release pairing and archive the CPU and MJWarp wrist-policy comparisons."""

import argparse
import gzip
import itertools
import json
from collections import Counter
from statistics import mean, median

import numpy as np
from roll_authority_policy import ROOT
from summarize_retention import comparison

RUNS = ROOT.parents[1] / "outputs/retention-training"
OUT = ROOT / "evaluation/wrist-policy"


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def pack(path, dest):
    dest.write_bytes(gzip.compress(path.read_bytes(), mtime=0))


def index(rows, key):
    indexed = {key(r): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate release key")
    return indexed


def require_keys(data, expected):
    if set(data) != set(expected):
        raise ValueError("incomplete or unexpected releases")


def policy_stats(records, base, cases):
    fitted = index(records, lambda r: r["id"])
    require_keys(fitted, cases)
    cells = {}
    counts = {}
    for i, case in cases.items():
        cell = case["group"] + ("/moving" if case["moving"] else "/rest")
        bucket = cells.setdefault(cell, {"base": [], "new": []})
        r = fitted[i]
        if not 0 <= r["time_s"] <= 60:
            raise ValueError("invalid duration")
        bucket["new"].append(r)
        bucket["base"].append(base[i])
        counts[cell] = counts.get(cell, 0) + int(
            r["time_s"] == 60 and not r["latched_low"]
        )
    if any(len(c["new"]) != 54 for c in cells.values()) or len(cells) != 10:
        raise ValueError("incomplete development cell")
    return {
        "mean_s": mean(r["time_s"] for r in records),
        "low_latches": sum(r["latched_low"] for r in records),
        "paired_vs_v5": comparison(list(cells.values()), "base", "new", 60),
        "full60": counts,
    }


def verify_additional(results, cases, archived_rows):
    from development_long_hold import manifest as long_manifest

    pose_cases = json.loads(
        gzip.decompress((ROOT / "evaluation/poses.manifest.json.gz").read_bytes())
    )["cases"]
    case_map = {r["id"]: r for r in pose_cases}
    groups = {}
    for label in (
        "endpoint2-five-poses",
        "endpoint2-guarded-poses",
        "endpoint2-preloaded-poses",
    ):
        pose = index(read_rows(RUNS / (label + ".jsonl")), lambda r: r["id"])
        require_keys(pose, case_map)
        all_five, subs = {}, {}
        for i, r in pose.items():
            c = case_map[i]
            success = r["time_s"] == 60 and not r["latched_low"]
            all_five.setdefault(c["base_id"], []).append(success)
            key = c["group"] + ("/moving" if c["moving"] else "/rest")
            subs[key] = subs.get(key, 0) + int(success)
        if len(all_five) != 48 or any(len(rs) != 5 for rs in all_five.values()):
            raise ValueError("incomplete matched placement group")
        groups[label] = {
            "compliant_in_all_five": sum(all(rs) for rs in all_five.values()),
            "low_latches": sum(r["latched_low"] for r in pose.values()),
            "full60": subs,
        }
        pack(RUNS / (label + ".jsonl"), OUT / (label + ".jsonl.gz"))
    results["five_poses"] = groups
    regular = {r["id"]: r for r in read_rows(RUNS / "endpoint-matched-2/dev.jsonl")}
    guard = read_rows(RUNS / "endpoint2-guarded-dev.jsonl")
    results["visible_launch"] = dict(
        policy_stats(guard, regular, cases),
        affected=sum(r["vetoes"] > 0 for r in guard),
    )
    results["visible_launch"]["paired_vs_unguarded"] = results["visible_launch"].pop(
        "paired_vs_v5"
    )
    pack(RUNS / "endpoint2-guarded-dev.jsonl", OUT / "endpoint2-guarded-dev.jsonl.gz")
    prep = read_rows(RUNS / "endpoint2-preloaded-dev.jsonl")
    results["pitch_preload"] = policy_stats(prep, regular, cases)
    results["pitch_preload"]["paired_vs_original_register"] = results[
        "pitch_preload"
    ].pop("paired_vs_v5")
    pack(
        RUNS / "endpoint2-preloaded-dev.jsonl", OUT / "endpoint2-preloaded-dev.jsonl.gz"
    )
    long = index(
        read_rows(RUNS / "long-dev-endpoint.jsonl"), lambda r: (r["id"], r["policy"])
    )
    labels = ("endpoint2", "v5", "fixed", "rule")
    selected = {c["id"] for c in long_manifest()}
    require_keys(long, itertools.product(selected, labels))
    references = {(r["id"], r["policy"]): r for r in archived_rows}
    by_policy = {}
    for policy in labels:
        rs = [long[i, policy] for i in sorted(selected)]
        for r in rs:
            reference = (
                regular[r["id"]]
                if policy == "endpoint2"
                else references[r["id"], policy]
            )
            if min(60, r["time_s"]) != reference["time_s"]:
                raise ValueError("300s follow-up failed to reproduce initial 60s")
        by_policy[policy] = {
            "mean300_s": mean(r["time_s"] for r in rs),
            "full300": sum(r["time_s"] == 300 for r in rs),
            "new_falls_after_60": sum(60 <= r["time_s"] < 300 for r in rs),
            "low_latches": sum(r["latched_low"] for r in rs),
        }
    results["long_development"] = {
        "paired_releases": len(selected),
        "policies": by_policy,
    }
    pack(RUNS / "long-dev-endpoint.jsonl", OUT / "long-dev-endpoint.jsonl.gz")


def main(runs, extended=False):
    OUT.mkdir(exist_ok=True)
    archive = ROOT / "mjwarp-robust-policy"
    cases = index(
        json.loads(gzip.decompress((archive / "dev.manifest.json.gz").read_bytes()))[
            "cases"
        ],
        lambda r: r["id"],
    )
    ref = [
        json.loads(l)
        for l in gzip.decompress((archive / "dev.jsonl.gz").read_bytes()).splitlines()
    ]
    base = {r["id"]: r for r in ref if r["policy"] == "v5"}
    seen_seeds = set()
    results = {}
    for name in runs:
        folder = RUNS / name
        train = read_rows(folder / "train.jsonl")
        model = json.loads((folder / "policy.json").read_text())
        seeds = {r["seed"] for r in train}
        if seeds & (seen_seeds | {c["seed"] for c in cases.values()}):
            raise ValueError("overlapping training or evaluation releases")
        seen_seeds |= seeds
        keys = index(
            train, lambda r: (r["seed"], r.get("relief_factor"), r.get("chord", 0))
        )
        augmented = model.get("ruler_family", False)
        if len(keys) != (756 if augmented else 540) or len(seeds) != (
            612 if augmented else 540
        ):
            raise ValueError("training release count mismatch")
        if any(
            len(r["seconds"]) != len(model["options"])
            or len(r["locked"]) != len(r["seconds"])
            for r in train
        ):
            raise ValueError("incomplete option bank")
        records = read_rows(folder / "dev.jsonl")
        results[name] = dict(
            policy_stats(records, base, cases),
            train_rollouts=len(train) * len(model["options"]),
            unique_training_releases=len(seeds),
            matched_backends=dict(Counter(r["backend"] for r in train)),
        )
        (OUT / (name + ".json")).write_bytes((folder / "policy.json").read_bytes())
        for file in ("train", "dev"):
            pack(folder / (file + ".jsonl"), OUT / f"{name}-{file}.jsonl.gz")
    data = read_rows(RUNS / "right-low-sensitivity.jsonl")
    ids = {
        c["id"] for c in cases.values() if c["options"].get("profile") == "right-low"
    }
    rows = index(data, lambda r: (r["id"], r["policy"], r["chord"], r["relief_factor"]))
    factors = (0.5, 0.75, 1.0, 1.25, 1.5)
    require_keys(rows, itertools.product(ids, ("v5", "fixed", "rule"), (0, 1), factors))
    for r in ref:
        if r["id"] in ids and r["policy"] in ("fixed", "v5", "rule"):
            matched = rows[r["id"], r["policy"], 0, 1.0]
            if any(
                r[k] != matched[k]
                for k in ("time_s", "latched_low", "stop", "true_guard_s", "pulse_tick")
            ):
                raise ValueError("archived standard geometry changed")
    forecasts = json.loads((RUNS / "right-low-ruler.json").read_text())
    clips = json.loads((ROOT / "evaluation/right-low-camera-clips.json").read_text())
    keys = index(
        forecasts,
        lambda r: (
            r["clip"],
            r["profile"],
            r["relief_scale"],
            r["fit_frames"],
            r["spin_ratio"],
            *r["contact"][:2],
        ),
    )
    families = [(None, 1.0)] + list(
        itertools.product(("right-low", "right-low-chord"), factors)
    )
    require_keys(
        keys,
        (
            (c["clip"], p, f, n, s, mu, drag)
            for c in clips
            for p, f in families
            for n, s, mu, drag in itertools.product(
                (2, 3), (0, 1), (0.04, 0.06), (0.00030, 0.00035)
            )
        ),
    )
    cv = []
    for clip, other in ((clips[0], clips[1]), (clips[1], clips[0])):

        def loss(c, family):
            return median(
                float(np.linalg.norm(r["error_mm"]))
                for r in forecasts
                if r["clip"] == c["clip"]
                and r["fit_frames"] == 3
                and (r["profile"], r["relief_scale"]) == family
            )

        selected = min(families[1:], key=lambda family: loss(clip, family))
        cv.append(
            {
                "fit_clip": clip["clip"],
                "other_clip": other["clip"],
                "family": selected,
                "other_error_mm": loss(other, selected),
                "other_reference_error_mm": loss(other, ("right-low", 1.0)),
            }
        )
    grid = read_rows(RUNS / "uncovered-terminal-grid.jsonl")
    missing = {
        json.loads(l)["id"]
        for l in gzip.decompress(
            (
                ROOT / "evaluation/release-control/dev5-free-approach.jsonl.gz"
            ).read_bytes()
        ).splitlines()
    }
    require_keys(
        index(grid, lambda r: (r["id"], r["roll"])),
        itertools.product(missing, range(2076, 2107, 2)),
    )
    if any(len(r["trials"]) != 32 for r in grid):
        raise ValueError("incomplete integer-target search")
    results["target_search"] = {
        "cpu_screened": sum(len(r["trials"]) for r in grid),
        "saved": {
            r["id"]: r["best"]["command"]
            for r in grid
            if r["best"]["time_s"] == 60 and not r["best"]["locked"]
        },
        "transfer": policy_stats(
            read_rows(RUNS / "terminal-transfer.jsonl"), base, cases
        ),
    }
    initial = read_rows(RUNS / "dev5-endpoint4.jsonl")
    from roll_authority_policy import options

    require_keys(
        index(initial, lambda r: (r["id"], tuple(r["option"] or []))),
        itertools.product(
            (i for i in cases if cases[i]["group"] == "combined"),
            (tuple(o or []) for o in options()),
        ),
    )
    results["camera_leave_one_release_out"] = cv
    for name in (
        "right-low-sensitivity.jsonl",
        "right-low-ruler.json",
        "terminal-transfer.jsonl",
        "uncovered-terminal-grid.jsonl",
        "dev5-endpoint4.jsonl",
    ):
        pack(RUNS / name, OUT / (name + ".gz"))
    if extended:
        verify_additional(results, cases, ref)
    (OUT / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    main(args.runs, args.extended)
