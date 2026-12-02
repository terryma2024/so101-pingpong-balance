"""Screen complete policy-search generations against the same development manifest."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from freeze_candidate import score

DIRECTORY = Path(__file__).resolve().parent


def evaluate(directory, split, policies, name, baselines, workers):
    out = directory / (name + ".jsonl")
    cmd = [
        sys.executable,
        "-m",
        "sim.eval_retention",
        "--split",
        split,
        "--per-cell",
        "32",
        "--horizon",
        "60",
        "--measured-domain",
        "--workers",
        str(workers),
        "--out",
        str(out),
    ]
    if not baselines:
        cmd.append("--skip-baselines")
    for label, path in policies:
        cmd.extend(["--policy", f"{label}={path}"])
    subprocess.run(cmd, check=True)
    return out


def screen(root, workers, trainer_pids, recipe):
    root = Path(root)
    directory = root / (recipe + "-screen")
    split = "dev2" if recipe == "feedback" else "dev3"
    base = evaluate(
        directory,
        split,
        [("ppo-s1", DIRECTORY / "policy/seed1.pt")],
        "baselines",
        True,
        workers,
    )
    expected = json.loads(base.with_suffix(".manifest.json").read_text())["cases"]
    ranks = {s: [] for s in (1, 2, 3)}
    generations = range(4, 25, 4) if recipe == "feedback" else range(100, 501, 100)
    for gen in generations:
        policies = []
        for seed in ranks:
            path = (
                root / "feedback" / f"s{seed}-{gen:02d}.json"
                if recipe == "feedback"
                else root.parent
                / "controller"
                / f"dec02-retention-residual-s{seed}"
                / f"candidate-{gen:04d}.pt"
            )
            policies.append((f"s{seed}-{gen:02d}", path))
        while not all(p.is_file() for _, p in policies):
            if not trainer_pids or not any(
                Path(f"/proc/{pid}").exists() for pid in trainer_pids
            ):
                raise RuntimeError(f"missing training generation {gen}")
            time.sleep(8)
        path = evaluate(
            directory, split, policies, f"generation-{gen:02d}", False, workers
        )
        m = json.loads(path.with_suffix(".manifest.json").read_text())
        if m["cases"] != expected:
            raise ValueError("unpaired development results")
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        for (label, model), seed in zip(policies, ranks, strict=True):
            g = [r for r in rows if r["policy"] == label]
            if len(g) != 320 or {r["id"] for r in g} != {c["id"] for c in expected}:
                raise ValueError("incomplete development releases")
            if (
                hashlib.sha256(model.read_bytes()).hexdigest()
                != m["controllers"][label]
            ):
                raise ValueError("weights differ")
            cells = {}
            for group, moving in (
                ("nominal", False),
                ("slippery", False),
                ("slippery", True),
                ("combined", False),
                ("combined", True),
            ):
                sub = [r for r in g if r["group"] == group and r["moving"] == moving]
                cells[group + ("/moving" if moving else "/rest")] = float(
                    np.mean([r["censored"] for r in sub])
                )
            ranks[seed].append(
                {
                    "label": label,
                    "metrics": score(g),
                    "cells": cells,
                    "sha256": m["controllers"][label],
                }
            )
    winners = {
        s: max(records, key=lambda x: x["metrics"]) for s, records in ranks.items()
    }
    primary = max(winners, key=lambda s: winners[s]["metrics"])
    ready = winners[primary]["cells"]["nominal/rest"] >= 0.95 and all(
        rate >= 0.8
        for x in winners.values()
        for k, rate in x["cells"].items()
        if not k.startswith("nominal")
    )
    report = {
        "primary": primary,
        "winners": winners,
        "open_final": bool(ready),
        "all": ranks,
    }
    (directory / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "all"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--trainer-pid", type=int, action="append", default=[])
    p.add_argument("--recipe", choices=["feedback", "residual"], default="feedback")
    args = p.parse_args()
    screen(args.root, args.workers, args.trainer_pid, args.recipe)
