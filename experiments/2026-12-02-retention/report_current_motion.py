"""Verify cohorts and score camera feedback, including held-out real-derived takeover states."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from summarize_retention import comparison
from train_camera_feedback import PARENT, save
from train_frame_feedback import SEEDS


def read(path):
    with gzip.open(path) as f:
        return list(map(json.loads, f))


def metrics(rows):
    times = sorted(r["time_s"] for r in rows)
    return {
        "n": len(rows),
        "full": sum(r.get("censored", r.get("held")) for r in rows),
        "mean_s": float(np.mean(times)),
        "tail_s": float(np.mean(times[: max(1, len(times) // 10)])),
        "low_latches": sum(r.get("latched_low", False) for r in rows),
    }


def main(out):
    dev = read(out / "dev.jsonl.gz")
    parent = read(PARENT.parent / "gain3.jsonl.gz")
    reference = {r["id"]: r for r in parent}
    measured = json.loads((out / "qualified.json").read_bytes())
    report = {}
    by_policy = {}
    for label in map(str, SEEDS):
        rows = [r for r in dev if r["policy"] == label]
        if len(rows) != 720 or {r["id"] for r in rows} != set(reference):
            raise ValueError("incomplete development evaluation")
        groups = defaultdict(list)
        for r in rows:
            groups[r["group"] + ("/moving" if r["moving"] else "/rest")].append(r)
        cells = [
            {"new": group, "parent": [reference[r["id"]] for r in group]}
            for group in groups.values()
        ]
        by_policy[label] = {
            "all": metrics(rows),
            "groups": {k: metrics(v) for k, v in groups.items()},
            "gain_over_parent_s": comparison(cells, "parent", "new", 60),
        }
    best = min(
        by_policy,
        key=lambda k: (
            by_policy[k]["all"]["low_latches"],
            -by_policy[k]["all"]["mean_s"],
            -by_policy[k]["all"]["tail_s"],
        ),
    )
    report["dev"] = by_policy
    report["primary"] = best
    report["stage1_passed"] = by_policy[best]["groups"]["nominal/rest"][
        "full"
    ] >= 69 and all(
        p["all"]["low_latches"] == 0
        and all(
            p["groups"][g]["full"] >= 58
            for g in (
                "slippery/rest",
                "slippery/moving",
                "combined/rest",
                "combined/moving",
            )
        )
        for p in by_policy.values()
    )
    gates = read(out / "qualified-gate.jsonl.gz")
    gate_ids = {
        i for i, r in reference.items() if r["group"] == "combined" and r["moving"]
    }
    if len(gate_ids) != 72 or any(
        {r["id"] for r in gates if r["policy"] == str(seed)} != gate_ids
        or sum(r["policy"] == str(seed) for r in gates) != len(gate_ids)
        for seed in SEEDS
    ):
        raise ValueError("incomplete hard-moving evaluation")
    report["qualified_gate"] = {
        str(s): metrics([r for r in gates if r["policy"] == str(s)]) for s in SEEDS
    }
    for name in ("current", "qualified-current"):
        rows = read(out / f"{name}.jsonl.gz")
        summary = {}
        ids = {r["id"] for r in rows if r["policy"] == "parent"}
        if len(ids) != {"current": 189, "qualified-current": 150}[name]:
            raise ValueError("incomplete current-mount release set")
        for label in ("parent", "fixed", "rule", *map(str, SEEDS)):
            subset = [r for r in rows if r["policy"] == label]
            if len(subset) != len(ids) or {r["id"] for r in subset} != ids:
                raise ValueError("incomplete current-mount comparisons")
            summary[label] = {
                "all": metrics(subset),
                "directions": {
                    d: metrics([r for r in subset if r["direction"] == d])
                    for d in sorted({r["direction"] for r in subset})
                },
            }
        report[name] = summary
    takeover = read(out / "takeover.jsonl.gz")
    states = json.loads((out / "takeover-states.json").read_bytes())
    labels = ("hold-register", "encoder-fixed", "parent", *map(str, SEEDS))
    by_state = {}
    for c in states:
        group = [
            r for r in takeover if r["name"] == c["name"] and r["radius"] == c["radius"]
        ]
        cells = {k: [r for r in group if r["policy"] == k] for k in labels}
        for v in cells.values():
            if len(v) != len(measured["ensemble"]) * 6 or len(
                {(r["spin"], r["model"], r["delay"]) for r in v}
            ) != len(v):
                raise ValueError("incomplete takeover pairing")
        errors = [r["forecast_mm"] for r in group if r["policy"] == "recorded"]
        by_state[f"{c['name']}/{c['radius']:g}"] = {
            "forecasts_mm": errors,
            "results": {k: metrics(v) for k, v in cells.items()},
        }
    report["takeover"] = by_state
    save(out / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
