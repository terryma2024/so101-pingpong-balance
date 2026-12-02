"""Verify and archive the frozen ordinary-wrist policy on the withheld fifth split."""

import hashlib
import json
from statistics import mean

from archive_wrist_study import OUT, ROOT, RUNS, index, pack, read_rows, require_keys
from preposition_study import write
from summarize_retention import comparison, summarize

from sim.eval_retention import cases

RUN = RUNS / "preposition-test5"
DEST = OUT / "preposition-test5"
POLICIES = OUT / "preposition-ordinary"
BASELINES = ["fixed", "rule", "pulse-rule"]
MODELS = {
    "primary": POLICIES / "policy1.json",
    "original": POLICIES / "original-posture.json",
    "replica2": POLICIES / "policy2.json",
    "replica3": POLICIES / "policy3.json",
    "v4": ROOT / "pulse-policy/s3-8.json",
}


def audit(name, split, per_cell, horizon, learned, baselines):
    path = RUN / (name + ".jsonl")
    meta_path = path.with_suffix(".manifest.json")
    meta = json.loads(meta_path.read_bytes())
    frozen = json.loads((DEST / "freeze.json").read_bytes())
    if (
        hashlib.sha256(meta_path.read_bytes()).hexdigest()
        != frozen["manifests"][meta_path.name]["sha256"]
    ):
        raise ValueError(f"{name}: manifest differs from the opening commitment")
    labels = (BASELINES if baselines else []) + learned
    expected = {
        "labels": labels,
        "controllers": {
            label: hashlib.sha256(MODELS[label].read_bytes()).hexdigest()
            for label in learned
        },
        "cases": list(cases(split, per_cell, horizon, True)),
    }
    if baselines:
        expected["baseline_preparation"] = [0, -1]
    if meta != expected:
        raise ValueError(f"{name}: changed releases, preparation or controller")
    manifest = index(meta["cases"], lambda r: r["id"])
    rows = index(read_rows(path), lambda r: (r["id"], r["policy"]))
    require_keys(rows, {(i, label) for i in manifest for label in labels})
    for (i, label), r in rows.items():
        if (
            any(r[k] != manifest[i][k] for k in ("moving", "family", "group"))
            or not 0 <= r["time_s"] <= horizon
            or (r["censored"] and r["time_s"] != horizon)
        ):
            raise ValueError(f"{name}: invalid outcome")
        if label in ("primary", "original", "replica2", "replica3") and (
            r["pulse_tick"] is not None or r["low_ticks"] or r["latched_low"]
        ):
            raise ValueError(f"{name}: ordinary-only controller exited its range")
    pack(meta_path, DEST / (meta_path.name + ".gz"))
    pack(path, DEST / (path.name + ".gz"))
    return rows, manifest, labels


def paired_stats(rows, manifest, labels, horizon):
    groups = {}
    for i, c in manifest.items():
        cell = groups.setdefault((c["group"], c["moving"]), {p: [] for p in labels})
        for p in labels:
            cell[p].append(rows[i, p])
    counts = {}
    for p in labels:
        sample = [rows[i, p] for i in manifest]
        counts[p] = {
            "n": len(sample),
            "held": sum(r["censored"] and not r["latched_low"] for r in sample),
            "physical_full": sum(r["censored"] for r in sample),
            "low_latches": sum(r["latched_low"] for r in sample),
            "mean_s": mean(r["time_s"] for r in sample),
            "cells": {
                g + ("/moving" if m else "/rest"): {
                    "held": sum(
                        r["censored"] and not r["latched_low"] for r in cell[p]
                    ),
                    "n": len(cell[p]),
                }
                for (g, m), cell in groups.items()
            },
        }
        if "primary" in labels and p != "primary":
            counts[p]["primary_minus_this_s"] = comparison(
                list(groups.values()), p, "primary", horizon
            )
    return counts


def main():
    stages = ["preposition", "preposition-ordinary", "preposition-network"]
    passed = [
        s
        for s in stages
        if json.loads((OUT / s / "selection.json").read_bytes())["development_gate"]
    ]
    if passed != ["preposition-ordinary"]:
        raise ValueError("selected stage differs from frozen development results")
    actor = json.loads(MODELS["primary"].read_bytes())
    neutral = json.loads(MODELS["original"].read_bytes())
    if (
        actor["empty_wrist_directions"] != [0, -1]
        or actor["allow_loaded_pulse"]
        or dict(actor, empty_wrist_directions=[0, 0]) != neutral
    ):
        raise ValueError("original posture must control exactly one factor")
    DEST.mkdir(parents=True, exist_ok=True)
    long = audit("formal300", "test5", 200, 300, ["primary", "original"], True)
    short = audit("formal60", "test5", 200, 60, ["replica2", "replica3", "v4"], False)
    result = summarize(
        [RUN / "formal300.jsonl", RUN / "formal60.jsonl"],
        "primary",
        ["replica2", "replica3"],
        200,
    )
    result["gates"]["no_low_latches"] = all(
        not row["latched_low"]
        for cohort in (long, short)
        for (_, p), row in cohort[0].items()
        if p in ("primary", "replica2", "replica3")
    )
    result["passed"] = all(result["gates"].values())
    result["paired300"] = paired_stats(*long, 300)
    result["additional60"] = paired_stats(*short, 60)
    used = {c["seed"] for c in long[1].values()}
    for name in ("stress5", "mobile5"):
        rows, manifest, labels = audit(name, name, 24, 60, ["primary"], True)
        seeds = {c["seed"] for c in manifest.values()}
        if len(seeds) != len(manifest) or used & seeds:
            raise ValueError("overlapping independent release seeds")
        used.update(seeds)
        result[name] = paired_stats(rows, manifest, labels, 60)
        if name == "stress5":
            states = {}
            for (i, p), r in rows.items():
                pushed = manifest[i]["options"].get("nudge")
                state = r["nudge_state"] or (
                    "fell_before_push" if pushed else "slow_motor"
                )
                counter = states.setdefault(p, {}).setdefault(
                    state, {"n": 0, "held": 0}
                )
                counter["n"] += 1
                counter["held"] += int(r["censored"] and not r["latched_low"])
            result["stress_push_states"] = states
    write(DEST / "acceptance.json", result)
    print(
        "formal gates:",
        result["passed"],
        [k for k, v in result["gates"].items() if not v],
    )


if __name__ == "__main__":
    main()
