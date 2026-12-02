"""Compare frozen roll preparations and gain fits on identical CPU releases."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from settled_roll_study import SEEDS
from summarize_retention import comparison
from train_camera_feedback import PARENT, save
from train_settled_feedback import TUNE, target_for


def read(path):
    with gzip.open(path) as stream:
        return [json.loads(line) for line in stream]


def stats(pairs):
    hold = lambda r: r["censored"] and not r["latched_low"]
    groups = defaultdict(lambda: {"parent": [], "new": []})
    for a, b in pairs:
        if a["id"] != b["id"] or a["moving"] != b["moving"]:
            raise ValueError("unpaired release")
        domain = b["id"].split("-0")[0]
        cell = groups[domain, b["group"], b["moving"]]
        cell["parent"].append(a)
        cell["new"].append(b)
    times = sorted(b["time_s"] for _, b in pairs)
    return {
        "n": len(pairs),
        "held": sum(hold(b) for _, b in pairs),
        "mean_s": float(np.mean(times)),
        "tail_s": float(np.mean(times[: max(len(times) // 10, 1)])),
        "gained": sum(hold(b) and not hold(a) for a, b in pairs),
        "lost": sum(hold(a) and not hold(b) for a, b in pairs),
        "low_latches": sum(b["latched_low"] for _, b in pairs),
        "mean_delta_s": comparison(list(groups.values()), "parent", "new", 60),
    }


def main(out):
    recipes = json.loads((out / "recipes.json").read_bytes())
    parent_dev = {r["id"]: r for r in read(PARENT.parent / "gain3.jsonl.gz")}
    summary = {}
    for name in ("fresh", "dev"):
        recorded = read(out / f"{name}-gains.jsonl.gz")
        raw = {(r["seed"], r["geometry"], r["policy"]): r for r in recorded}
        if len(raw) != len(recorded):
            raise ValueError("duplicate outcome")
        starts = read(out / f"{name}.jsonl.gz")
        base = {(r["seed"], r["geometry"]): r for r in starts if r["target"] == 2093}
        if name == "dev":
            for r in base.values():
                p = parent_dev[r["id"]]
                if any(
                    r[k] != p[k]
                    for k in ("time_s", "censored", "low_ticks", "guard_s", "writes")
                ):
                    raise ValueError("original prepared policy no longer reproduces")
        table = {}
        for recipe_id, tune in zip(SEEDS, TUNE, strict=True):
            rec = recipes[f"setup-{recipe_id}"]
            fixed = [r for r in recorded if r["policy"] == f"{tune}-fixed"]
            if len(fixed) != (216 if name == "fresh" else 720):
                raise ValueError("incomplete controls")
            for known, label in ((False, "fixed"), (True, "setup")):
                pairs = defaultdict(list)
                for fr in fixed:
                    target = target_for(rec, fr["profile"], known)
                    b = (
                        fr
                        if target == fr["target"]
                        else raw[fr["seed"], fr["geometry"], f"{tune}-setup"]
                    )
                    if b["target"] != target:
                        raise ValueError("wrong preparation")
                    a = (
                        parent_dev[fr["id"]]
                        if name == "dev"
                        else base[fr["seed"], fr["geometry"]]
                    )
                    geom = fr["geometry"]
                    pairs[geom].append((a, b))
                    if geom == "nominal":
                        pairs[
                            fr["group"] + ("/moving" if fr["moving"] else "/rest")
                        ].append((a, b))
                table[f"{tune}-{label}"] = {k: stats(v) for k, v in pairs.items()}
        summary[name] = table
    order = sorted(
        TUNE,
        key=lambda s: (
            summary["dev"][f"{s}-fixed"]["nominal"]["low_latches"],
            -summary["dev"][f"{s}-fixed"]["nominal"]["mean_s"],
            -summary["dev"][f"{s}-fixed"]["nominal"]["tail_s"],
        ),
    )
    primary = order[0]
    summary["primary_fixed_seed"] = primary
    summary["ordinary_gates_met"] = summary["dev"][f"{primary}-fixed"]["nominal/rest"][
        "held"
    ] >= 69 and all(
        summary["dev"][f"{s}-fixed"]["nominal"]["low_latches"] == 0
        and all(
            summary["dev"][f"{s}-fixed"][cell]["held"] >= 58
            for cell in (
                "combined/moving",
                "combined/rest",
                "slippery/moving",
                "slippery/rest",
            )
        )
        for s in TUNE
    )
    save(out / "feedback-summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
