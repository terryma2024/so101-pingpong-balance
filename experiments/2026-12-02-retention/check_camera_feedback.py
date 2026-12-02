"""Check the combined-moving development gate and summarize matched validation cases."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from train_camera_feedback import PARENT, SEEDS, save

from sim.eval_retention import cases, init_worker, run_one


def metrics(rows):
    return {
        "n": len(rows),
        "mean_s": float(np.mean([r["time_s"] for r in rows])),
        "held": sum(r["censored"] and not r["latched_low"] for r in rows),
        "low_latches": sum(r["latched_low"] for r in rows),
    }


def check(out, workers):
    labels = [str(s) for s in SEEDS]
    paths = [(s, out / f"gain-{s}.json") for s in labels]
    manifest = [
        c
        for c in cases("dev6", 72, 60, True)
        if c["group"] == "combined" and c["moving"]
    ]
    with ProcessPoolExecutor(
        workers, initializer=init_worker, initargs=(paths, True)
    ) as pool:
        results = list(
            pool.map(run_one, ((c, s) for c in manifest for s in labels), chunksize=2)
        )
    (out / "gate.jsonl.gz").write_bytes(
        gzip.compress(
            (
                "\n".join(json.dumps(r, allow_nan=False) for r in results) + "\n"
            ).encode(),
            mtime=0,
        )
    )
    with gzip.open(PARENT.parent / "gain3.jsonl.gz", "rt") as stream:
        ref = {
            r["id"]: r
            for r in map(json.loads, stream)
            if r["group"] == "combined" and r["moving"]
        }
    assert ref.keys() == {c["id"] for c in manifest}
    gates = {"parent": metrics(list(ref.values()))}
    for label in labels:
        group = [r for r in results if r["policy"] == label]
        assert {r["id"] for r in group} == ref.keys() and len(group) == 72
        gates[label] = metrics(group)
    save(out / "gate.json", gates)


def summarize(out):
    with gzip.open(out / "validation.jsonl.gz", "rt") as stream:
        records = list(map(json.loads, stream))
    manifest = json.loads((out / "validation-cases.json").read_bytes())
    cohorts = {}
    for domain in ("dev6", "dev6-mobile"):
        for moving in (False, True):
            for geom in ("nominal", "weak-smooth", "weak-chord"):
                keys = {
                    (c["seed"], geom)
                    for c in manifest
                    if c["id"].startswith(domain + "-0")
                    and c["moving"] == moving
                    and c["geometry"] == geom
                }
                for scope in ("all", "right") if geom == "nominal" else ("right",):
                    selected = [
                        r
                        for r in records
                        if (r["seed"], r["geometry"]) in keys
                        and (scope == "all" or r["profile"] == "right-low")
                    ]
                    name = "/".join(
                        (domain, "moving" if moving else "rest", geom, scope)
                    )
                    cohorts[name] = {}
                    parent = {r["seed"]: r for r in selected if r["policy"] == "parent"}
                    for label in ["parent", *map(str, SEEDS)]:
                        rows = [r for r in selected if r["policy"] == label]
                        assert len(parent) == len(rows) == (36 if scope == "all" else 9)
                        assert set(parent) == {r["seed"] for r in rows}
                        cell = metrics(rows)
                        cell["gained"] = sum(
                            r["censored"] and not parent[r["seed"]]["censored"]
                            for r in rows
                        )
                        cell["lost"] = sum(
                            not r["censored"] and parent[r["seed"]]["censored"]
                            for r in rows
                        )
                        cohorts[name][label] = cell
    save(out / "validation-summary.json", cohorts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gate", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if args.gate:
        check(args.out, args.workers)
    else:
        summarize(args.out)
