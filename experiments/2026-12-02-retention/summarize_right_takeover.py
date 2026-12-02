"""Summarize matched controls and verify equivalent rollouts across three evaluators."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(out, name):
    with gzip.open(out / (name + ".jsonl.gz")) as f:
        return list(map(json.loads, f))


def held(row):
    return row.get("censored", row.get("held"))


def stats(rows):
    return {
        "n": len(rows),
        "held": sum(held(r) for r in rows),
        "mean_s": mean(r["time_s"] for r in rows),
        "latched_low": sum(r.get("latched_low", False) for r in rows),
    }


def counts(rows):
    return {b: stats([r[b] for r in rows]) for b in ("cpu", "gpu")}


def paired(out, name, key, baseline, axes=False):
    groups = defaultdict(lambda: defaultdict(list))
    for r in read(out, name):
        meta = r if axes else r["cpu"]
        groups[meta[key]][meta["axes" if axes else "policy"]].append(r)
    results = {}
    for group, policies in groups.items():
        ref = policies[baseline]
        entry = {}
        for label, rows in policies.items():
            report = counts(rows)
            for b in report:
                pairs = [
                    (held(r[b]), held(c[b])) for r, c in zip(rows, ref, strict=True)
                ]
                report[b]["gained"] = sum(x and not y for x, y in pairs)
                report[b]["lost"] = sum(y and not x for x, y in pairs)
            entry[label] = report
        results[group] = entry
    return results


def verify_axes(out):
    spread = {"cpu": 0.0, "gpu": 0.0}
    first = [r for r in read(out, "nine-axes") if r["axes"] == "reference"]
    second = [r for r in read(out, "nine-original-axes") if r["axes"] == "both"]
    third = [r for r in read(out, "decision-transfer") if r["cpu"]["policy"] == "base"]
    for r, s, t in zip(first, second, third, strict=True):
        if r["draw"] != s["draw"] or not r["source"] == s["source"] == t["cpu"]["name"]:
            raise ValueError("different release order")
        for b in ("cpu", "gpu"):
            outcomes = [v[b] for v in (r, s, t)]
            times = [v["time_s"] for v in outcomes]
            spread[b] = max(spread[b], max(times) - min(times))
            if len({(held(v), v["pulse_tick"]) for v in outcomes}) != 1:
                raise ValueError("inconsistent reference rollout")
    if spread["cpu"] > 1e-6 or spread["gpu"] > 1 / 30:
        raise ValueError("reference times differ by more than a control step")
    return spread


def main(out):
    spread = verify_axes(out)
    report = {
        name: paired(out, name, field, baseline, axes)
        for name, field, baseline, axes in (
            ("right-long", "model", "base", False),
            ("decision-long", "model", "base", False),
            ("local-axes", "source", "reference", True),
            ("nine-axes", "source", "reference", True),
            ("nine-original-axes", "source", "both", True),
            ("decision-transfer", "name", "base", False),
        )
    }
    for name in ("gate", "decision-gate-dev6", "decision-gate-fresh"):
        groups = defaultdict(list)
        for row in read(out, name):
            groups[row["policy"]].append(row)
        report[name] = {k: stats(v) for k, v in groups.items()}
    full = read(out, "decision-dev") + [
        r for r in read(out, "decision-gate-dev6") if r["policy"] == "decision"
    ]
    if len(full) != 720 or len({r["id"] for r in full}) != len(full):
        raise ValueError("incomplete dev6 manifest")
    report["decision-dev6"] = stats(full)
    report["reference_time_spread_s"] = spread
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
