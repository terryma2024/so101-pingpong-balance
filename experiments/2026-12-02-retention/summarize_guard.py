"""Summarize paired outcomes, separating continued active control from retention after a stop."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def rows(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def counts(data):
    return {
        "releases": len(data),
        "full": sum(r["censored"] for r in data),
        "full_without_stop": sum(r["censored"] and r["stop"] is None for r in data),
        "mean_seconds": sum(r["time_s"] for r in data) / len(data),
        "low_latches": sum(r["latched_low"] for r in data),
    }


def pairs(a, b):
    if len(a) != len(b) or any(x["id"] != y["id"] for x, y in zip(a, b, strict=True)):
        raise ValueError("Pair identities differ")
    return {
        "joint": counts(a),
        "candidate": counts(b),
        "gained": sum(
            y["censored"] and not x["censored"] for x, y in zip(a, b, strict=True)
        ),
        "lost": sum(
            x["censored"] and not y["censored"] for x, y in zip(a, b, strict=True)
        ),
    }


def main(out):
    summary = {"generic": {}, "training_bound": {}, "other_dev": {}, "handoff": {}}
    for name, loc in (("late", out), ("early", out / "early")):
        for f in sorted(loc.glob("generic-check-*.jsonl.gz")):
            data = rows(f)
            summary["generic"][name + "/" + f.name.split(".")[0].split("-")[-1]] = (
                pairs(data[::2], data[1::2])
            )
        for key in (
            "terminal-train",
            "legacy-train",
            "generic-train-337829",
            "generic-train-691193",
        ):
            rs = rows(loc / (key + ".jsonl.gz"))
            if any(r["policy"] != f"{i % 24 // 12}/{i % 12}" for i, r in enumerate(rs)):
                raise ValueError("Action order differs")
            summary["training_bound"][name + "/" + key] = {
                "releases": len(rs) // 24,
                "joint_full": sum(r["time_s"] >= 8 for r in rs[::24]),
                "any_full": sum(
                    max(r["time_s"] for r in rs[i : i + 24]) >= 8
                    for i in range(0, len(rs), 24)
                ),
            }
    archive = Path(__file__).resolve().parent / "evaluation/wrist-policy/moving-roll6"
    base = {r["id"]: r for r in rows(archive / "joint-other.jsonl.gz")}
    cells = defaultdict(list)
    for r in rows(out / "guard-other.jsonl.gz"):
        cells[(r["policy"], r["group"], r["moving"])].append(r)
    for (policy, group, moving), rs in cells.items():
        summary["other_dev"][f"{policy}/{group}/{'moving' if moving else 'rest'}"] = (
            pairs([base[r["id"]] for r in rs], rs)
        )
    for key, file, first, second in (
        ("handoff", "optical-handoff-60.jsonl.gz", "surface", "origin"),
        ("multirate_handoff", "multirate-handoff-60.jsonl.gz", "hz", "method"),
    ):
        grouped = defaultdict(list)
        for r in rows(out / file):
            grouped[(r[first], r[second], r["cpu"]["policy"])].append(r)
        summary[key] = {
            f"{x}/{y}/{pol}": {
                "cases": len(rs),
                **{k: sum(r[k]["time_s"] >= 60 for r in rs) for k in ("cpu", "gpu")},
            }
            for (x, y, pol), rs in grouped.items()
        }
    summary["previous_rules"] = {}
    for seed in (593387, 925183, 364711):
        prev = rows(out / f"incumbent-{seed}.jsonl.gz")
        current = rows(out / "early" / f"generic-check-{seed}.jsonl.gz")[1::2]
        for i in (0, 1):
            old = prev[i::2]
            changes = pairs(old, current)
            summary["previous_rules"][f"{seed}/{old[0]['policy']}"] = {
                "previous": changes["joint"],
                "early": changes["candidate"],
                "gained": changes["gained"],
                "lost": changes["lost"],
            }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
