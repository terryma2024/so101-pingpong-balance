"""Audit matched fourth-generation development runs before unsealing its independent tests."""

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


def summarize():
    screen = RUNS / "pulse-v4-dev"
    training = RUNS / "pulse-v4"
    frozen = DIRECTORY / "pulse-policy"
    frozen.mkdir(exist_ok=True)
    rows = []
    models = {}
    cases = None
    for name in ("baselines", "gen4", "gen8"):
        path = screen / (name + ".jsonl")
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        if cases is None:
            cases = manifest["cases"]
        if len(cases) != 320 or cases != manifest["cases"]:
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
                b: comparison(cells.values(), b, p, 60)
                for b in ("fixed", "rule", "pulse-rule")
                if b != p
            },
        }

    def rank(p):
        return (-metrics[p]["guarded_low"], *metrics[p]["score"])

    winners = [max((f"s{seed}-4", f"s{seed}-8"), key=rank) for seed in (1, 2, 3)]
    primary = max(winners, key=rank)
    rates = ("slippery/rest", "slippery/moving", "combined/rest", "combined/moving")
    ready = metrics[primary]["full60"]["nominal/rest"] >= 31 and all(
        metrics[p]["guarded_low"] == 0
        and all(metrics[p]["full60"][g] >= 26 for g in rates)
        for p in winners
    )
    result = {
        "split": "dev4",
        "per_cell": 32,
        "primary": primary,
        "winners": winners,
        "open_final": ready,
        "metrics": metrics,
        "models": models,
    }
    for p, sha in models.items():
        data = (training / (p + ".json")).read_bytes()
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
    summarize()
