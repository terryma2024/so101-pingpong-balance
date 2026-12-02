"""Summarize frozen controls by release, physics, onset frame, axis and backend."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def rows(out, name):
    with gzip.open(out / (name + ".jsonl.gz")) as f:
        return list(map(json.loads, f))


def held(r):
    return r.get("held", r.get("censored"))


def report(continuations, base):
    result = {}
    for label, rs in continuations.items():
        result[label] = {}
        for b in ("cpu", "gpu"):
            pairs = [(r[b], t[b]) for r, t in zip(rs, continuations[base], strict=True)]
            result[label][b] = {
                "n": len(rs),
                "held": sum(held(r) for r, _ in pairs),
                "gained": sum(held(r) and not held(t) for r, t in pairs),
                "lost": sum(held(t) and not held(r) for r, t in pairs),
                "mean_s": mean(r["time_s"] for r, _ in pairs),
                "latched_low": sum(r.get("latched_low", False) for r, _ in pairs),
            }
    return result


def group(out, file, manifest, axes=False):
    jobs = json.loads((out / (manifest + ".json")).read_bytes())["cases"]
    data = rows(out, file)
    group = defaultdict(lambda: defaultdict(list))
    labels = list(
        dict.fromkeys(r["axes"] if axes else r["cpu"]["policy"] for r in data)
    )
    if len(data) != len(jobs) * len(labels):
        raise ValueError("unmatched rollout count")
    for j, r in enumerate(data):
        case = jobs[j // len(labels)]
        c = case["anchor"]
        label = r["axes"] if axes else r["cpu"]["policy"]
        if label != labels[j % len(labels)] or (axes and r["draw"] != j // len(labels)):
            raise ValueError("invalid rollout order")
        if not axes and (
            r["cpu"]["name"] != c["name"]
            or r["cpu"]["model"] != case["model"]
            or r["cpu"]["spin"] != case["spin"]
        ):
            raise ValueError("inconsistent rollout state")
        keys = [
            "all",
            case["model"],
            c["name"],
            f"frame-{c['count']}",
            f"{c['name']}/frame-{c['count']}",
        ]
        if axes:
            keys.extend([c["velocity_source"], c["name"] + "/" + c["velocity_source"]])
        for k in keys:
            group[k][label].append(r)
    return {k: report(v, "reference" if axes else "base") for k, v in group.items()}


def main(out):
    total = {}
    for raw, manifest, axes in (
        ("long", "held", False),
        ("timing-axes", "timing-inputs", True),
        ("optical-control", "optical-inputs", False),
    ):
        total[raw] = group(out, raw, manifest, axes)
    seed = str(json.loads((out / "training.json").read_bytes())["seed"])
    for key in ("dev6", "fresh"):
        batch = rows(out, "gate-" + key)
        total["gate-" + key] = {
            p: {
                "held": sum(r["censored"] for r in batch if r["policy"] == p),
                "n": sum(r["policy"] == p for r in batch),
            }
            for p in {r["policy"] for r in batch}
        }
    dev = rows(out, "dev") + [r for r in rows(out, "gate-dev6") if r["policy"] == seed]
    if len(dev) != 720 or len({r["id"] for r in dev}) != 720:
        raise ValueError("incomplete dev6")
    total["development"] = {
        "held": sum(r["censored"] for r in dev),
        "n": len(dev),
        "mean_s": mean(r["time_s"] for r in dev),
        "latched_low": sum(r["latched_low"] for r in dev),
    }
    (out / "summary.json").write_text(
        json.dumps(total, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
