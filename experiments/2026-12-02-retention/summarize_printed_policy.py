"""Report paired survival at the cap, restricted mean time and real wrist-start provenance."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from train_camera_feedback import save


def read(out, name):
    with gzip.open(out / (name + ".jsonl.gz")) as f:
        return list(map(json.loads, f))


def metrics(rows, held):
    return {
        "n": len(rows),
        "at_cap": sum(r[held] for r in rows),
        "mean_s": float(np.mean([r["time_s"] for r in rows])),
        "low_latches": sum(r["latched_low"] for r in rows),
    }


def main(out):
    result = {}
    pairs = {}
    for name, meta, labels in (
        ("policy-long", "policy-holdout", ["ordinary", "base", "selected"]),
        ("joint-long", "joint-holdout", ["ordinary", "base", "joint"]),
        ("closest-long", "closest-holdout", ["ordinary", "base", "joint"]),
        ("spin-ablation", "policy-holdout", ["base"]),
    ):
        cases = json.loads((out / (meta + ".json")).read_bytes())
        if isinstance(cases, dict):
            cases = cases["comparison" if name == "spin-ablation" else "cases"]
        rows = read(out, name)
        if len(rows) != len(cases) * len(labels):
            raise ValueError("missing paired outcome")
        pools = {}
        by_pair = {}
        for j, case in enumerate(cases):
            for k, label in enumerate(labels):
                row = rows[len(labels) * j + k]
                a = row["cpu"]
                if (a["model"], a["spin"], a["delay"], a["policy"]) != (
                    case["model"],
                    case["spin"],
                    case["delay"],
                    label,
                ):
                    raise ValueError("paired case mismatch")
                policy = str(case["spin"]) if name == "spin-ablation" else label
                for b, held in (("cpu", "held"), ("gpu", "censored")):
                    for model in (case["model"], "all"):
                        pools.setdefault((model, b, policy, held), []).append(row[b])
                    if label in (labels[-1], "base") and len(labels) > 1:
                        by_pair.setdefault((b, j), []).append(row[b][held])
        result[name] = {}
        for (model, b, label, held), rs in pools.items():
            result[name].setdefault(model, {}).setdefault(b, {})[label] = metrics(
                rs, held
            )
        if by_pair:
            pairs[name] = {
                b: {
                    "gain": sum(
                        not x and y
                        for (backend, _), (x, y) in by_pair.items()
                        if backend == b
                    ),
                    "loss": sum(
                        x and not y
                        for (backend, _), (x, y) in by_pair.items()
                        if backend == b
                    ),
                }
                for b in ("cpu", "gpu")
            }
    for name in ("policy-gate", "joint-gate", "joint-dev", "independent-gate"):
        rows = read(out, name)
        result[name] = {
            l: metrics([r for r in rows if r["policy"] == l], "censored")
            for l in sorted({r["policy"] for r in rows})
        }
    full = read(out, "joint-gate") + read(out, "joint-dev")
    assert len(full) == len({r["id"] for r in full}) == 720
    result["full-dev6"] = metrics(full, "censored")
    save(out / "policy-summary.json", {"results": result, "paired_at_300s": pairs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
