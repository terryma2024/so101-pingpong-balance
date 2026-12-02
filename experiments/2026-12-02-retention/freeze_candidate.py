"""Freeze the three independently trained PPO actors selected on the 80 development releases."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def score(rows):
    durations = np.array([r["time_s"] for r in rows])
    return (
        float(durations.mean()),
        float(np.sort(durations)[: len(rows) // 10].mean()),
        -float(np.mean([r["writes"] for r in rows])),
    )


def freeze(output):
    if output.exists():
        raise FileExistsError(output)
    evaluation = ROOT / "outputs/retention-training"
    baselines = [
        json.loads(s)
        for s in (evaluation / "dev-measured-baselines.jsonl").read_text().splitlines()
    ]
    cases = {r["id"] for r in baselines if r["policy"] == "fixed"}
    launches = json.loads(
        (evaluation / "dev-measured-baselines.manifest.json").read_text()
    )["cases"]
    if len(cases) != 80:
        raise ValueError("80 matched development releases required")
    winners = {}
    ranking = []
    for version, directory in (("v2", "screen"), ("v3", "screen-v3")):
        best = {}
        for it in range(25, 501, 25):
            label = f"{it:04d}"
            path = evaluation / directory / f"{label}.jsonl"
            manifest = json.loads(path.with_suffix(".manifest.json").read_text())
            if manifest["cases"] != launches:
                raise ValueError(f"development releases differ: {path}")
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            for seed in (1, 2, 3):
                policy = f"s{seed}-{label}"
                group = [r for r in rows if r["policy"] == policy]
                if len(group) != len(cases) or {r["id"] for r in group} != cases:
                    raise ValueError(f"incomplete {version}/{policy}")
                metrics = score(group)
                item = {
                    "version": version,
                    "seed": seed,
                    "iteration": it,
                    "metrics": metrics,
                    "sha256": manifest["controllers"][policy],
                }
                ranking.append(item)
                if seed not in best or metrics > best[seed]["metrics"]:
                    best[seed] = item
        winners[version] = list(best.values())
    version = max(
        winners, key=lambda name: np.mean([r["metrics"][0] for r in winners[name]])
    )
    chosen = winners[version]
    best = max(chosen, key=lambda r: r["metrics"])
    output.mkdir(parents=True)
    for x in chosen:
        path = (
            ROOT
            / f"outputs/controller/dec02-retention-{version}-s{x['seed']}/candidate-{x['iteration']:04d}.pt"
        )
        if hashlib.sha256(path.read_bytes()).hexdigest() != x["sha256"]:
            raise ValueError(f"checkpoint mismatch {path}")
        shutil.copyfile(path, output / f"seed{x['seed']}.pt")
    report = {
        "rule": "Within seed: descending mean 60s retention, worst-decile mean, fewer writes. "
        "Choose one recipe by the three-seed mean; then primary by the same within-seed ordering.",
        "primary": best["seed"],
        "version": version,
        "winners": winners,
        "development_scores": ranking,
    }
    (output / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    r = freeze(args.output)
    print(r["version"], r["primary"], r["winners"][r["version"]])
