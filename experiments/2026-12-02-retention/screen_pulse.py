"""Audit matched single-pulse development runs before unsealing its independent tests."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from freeze_candidate import score
from summarize_retention import comparison

DIRECTORY = Path(__file__).resolve().parent
RUNS = DIRECTORY.parents[1] / "outputs/retention-training"


def summarize(version=4):
    screen = RUNS / f"pulse-v{version}-dev"
    training = RUNS / f"pulse-v{version}"
    if version == 7:
        training = screen = RUNS / "mjwarp-robust-v1"
    frozen = (
        DIRECTORY
        / {
            4: "pulse-policy",
            5: "launch-pulse-policy",
            6: "robust-pulse-policy",
            7: "mjwarp-robust-policy",
        }[version]
    )
    stages = (4, 8) if version == 4 else (4, 8, 12)
    per_cell = 32 if version == 4 else 54
    baselines = (
        ("fixed", "rule", "pulse-rule")
        + (("v4",) if version >= 5 else ())
        + (("v5",) if version >= 6 else ())
        + (("v6",) if version == 7 else ())
    )
    if version >= 6:
        # Reuse previously verified releases and frozen baseline weights on open dev5.
        source = DIRECTORY / (
            "launch-pulse-policy" if version == 6 else "robust-pulse-policy"
        )
        dataset = json.loads(
            gzip.decompress((source / "dev.manifest.json.gz").read_bytes())
        )
        old_rows = [
            json.loads(l)
            for l in gzip.decompress(
                (source / "dev.jsonl.gz").read_bytes()
            ).splitlines()
        ]
        chosen = json.loads((source / "selection.json").read_text())["primary"]
        old_rows = [
            dict(r, policy=baselines[-1] if r["policy"] == chosen else r["policy"])
            for r in old_rows
            if r["policy"] in (*baselines[:-1], chosen)
        ]
        dataset["labels"] = list(baselines)
        dataset["controllers"] = {
            **{
                p: dataset["controllers"][p]
                for p in baselines[:-1]
                if p in dataset["controllers"]
            },
            baselines[-1]: dataset["controllers"][chosen],
        }
        (screen / "baselines.manifest.json").write_text(json.dumps(dataset) + "\n")
        (screen / "baselines.jsonl").write_text(
            "\n".join(map(json.dumps, old_rows)) + "\n"
        )
    frozen.mkdir(exist_ok=True)
    rows = []
    models = {}
    cases = None
    for name in ("baselines", *(f"gen{g}" for g in stages)):
        path = screen / (name + ".jsonl")
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        if cases is None:
            cases = manifest["cases"]
        if len(cases) != 10 * per_cell or cases != manifest["cases"]:
            raise ValueError("incomplete or different scenes")
        models.update(manifest["controllers"])
        batch = [json.loads(line) for line in path.read_text().splitlines()]
        present = {(r["id"], r["policy"]) for r in batch}
        expected = {(c["id"], p) for c in cases for p in manifest["labels"]}
        if present != expected or len(present) != len(batch):
            raise ValueError("incomplete or duplicated outcomes")
        rows.extend(batch)
    cells = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: r["id"]):
        cells[(r["group"] + ("/moving" if r["moving"] else "/rest"))][
            r["policy"]
        ].append(r)
    if len(cells) != 10 or any(
        len(v) != per_cell for cell in cells.values() for v in cell.values()
    ):
        raise ValueError("unbalanced development cells")
    metrics = {}
    for p in ("fixed", "rule", "pulse-rule", *models):
        rs = [r for r in rows if r["policy"] == p]
        metrics[p] = {
            "score": score(rs)[:2],
            "guarded_low": sum(r["latched_low"] for r in rs),
            "pulse_count": sum(r["pulse_tick"] is not None for r in rs),
            "full60": {
                key: sum(r["censored"] for r in g[p]) for key, g in cells.items()
            },
            "mean60": {
                key: mean(r["time_s"] for r in g[p]) for key, g in cells.items()
            },
            "vs": {
                b: comparison(cells.values(), b, p, 60) for b in baselines if b != p
            },
        }

    def rank(p):
        return (-metrics[p]["guarded_low"], *metrics[p]["score"])

    winners = [max((f"s{seed}-{g}" for g in stages), key=rank) for seed in (1, 2, 3)]
    primary = max(winners, key=rank)
    rates = ("slippery/rest", "slippery/moving", "combined/rest", "combined/moving")
    ready = metrics[primary]["full60"]["nominal/rest"] >= 0.95 * per_cell and all(
        metrics[p]["guarded_low"] == 0
        and all(metrics[p]["full60"][g] >= 0.8 * per_cell for g in rates)
        for p in winners
    )
    result = {
        "split": "dev4" if version == 4 else "dev5",
        "per_cell": per_cell,
        "primary": primary,
        "winners": winners,
        "open_final": ready,
        "metrics": metrics,
        "models": models,
    }
    for p, sha in models.items():
        source = (
            DIRECTORY / "pulse-policy/s3-8.json"
            if p == "v4"
            else training / (p + ".json")
        )
        if p == "v5":
            source = DIRECTORY / "launch-pulse-policy/s1-12.json"
        if p == "v6":
            old = DIRECTORY / "robust-pulse-policy"
            previous = json.loads((old / "selection.json").read_text())["primary"]
            source = old / (previous + ".json")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("checkpoint changed")
        (frozen / (p + ".json")).write_bytes(data)
    (frozen / "curve.jsonl").write_bytes((training / "curve.jsonl").read_bytes())
    (frozen / "selection.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (frozen / "dev.manifest.json.gz").write_bytes(
        gzip.compress(
            json.dumps(
                {"cases": cases, "controllers": models, "labels": list(metrics)}
            ).encode(),
            mtime=0,
        )
    )
    (frozen / "dev.jsonl.gz").write_bytes(
        gzip.compress(("\n".join(map(json.dumps, rows)) + "\n").encode(), mtime=0)
    )
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("models", "metrics")})
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=(4, 5, 6, 7), type=int, default=4)
    summarize(parser.parse_args().version)
