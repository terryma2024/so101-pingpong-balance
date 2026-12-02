"""Compare frozen feedback and residual policies across both paired development manifests."""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from summarize_retention import comparison

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parents[1] / "outputs/retention-training"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def evaluate_domain(recipe, other):
    directory = ROOT / (recipe + "-policy")
    manifest = read(directory / "dev.manifest.json.gz")
    rows = [
        json.loads(line)
        for line in gzip.decompress(
            (directory / "dev.jsonl.gz").read_bytes()
        ).splitlines()
    ]
    extra = RUNS / (other + "-other-dev.jsonl")
    second = json.loads(extra.with_suffix(".manifest.json").read_text())
    if manifest["cases"] != second["cases"]:
        raise ValueError("paired development manifests differ")
    for label, sha in second["controllers"].items():
        seed = label.split("-s")[1]
        ext = ".pt" if other == "residual" else ".json"
        path = ROOT / (other + "-policy") / ("seed" + seed + ext)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("cross-evaluation checkpoint mismatch")
    rows.extend(json.loads(line) for line in extra.read_text().splitlines())
    labels = manifest["labels"] + second["labels"]
    ids = {c["id"] for c in manifest["cases"]}
    cells = {}
    output = {}
    for label in labels:
        subset = sorted(
            (r for r in rows if r["policy"] == label), key=lambda r: r["id"]
        )
        if len(subset) != 320 or {r["id"] for r in subset} != ids:
            raise ValueError("missing or duplicated releases")
        counts = {}
        for r in subset:
            key = r["group"] + ("/moving" if r["moving"] else "/rest")
            cells.setdefault(key, {}).setdefault(label, []).append(r)
            counts[key] = counts.get(key, 0) + int(r["censored"])
        output[label] = {
            "mean60_s": mean(r["time_s"] for r in subset),
            "full60": counts,
        }
    for cell in cells.values():
        if any(len(v) != 32 for v in cell.values()):
            raise ValueError("unbalanced cell")
    for label in labels:
        if label not in ("fixed", "rule", "ppo-s1"):
            output[label]["paired_vs"] = {
                baseline: comparison(cells.values(), baseline, label, 60)
                for baseline in ("fixed", "rule", "ppo-s1")
            }
    for path in (extra, extra.with_suffix(".manifest.json")):
        (directory / (path.name + ".gz")).write_bytes(
            gzip.compress(path.read_bytes(), mtime=0)
        )
    return output


if __name__ == "__main__":
    save(
        ROOT / "evaluation/followup-development.json",
        {
            "dev2": evaluate_domain("feedback", "residual"),
            "dev3": evaluate_domain("residual", "feedback"),
        },
    )
