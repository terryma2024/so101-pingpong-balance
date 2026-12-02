"""Check both training folds, frozen parents and paired CPU evaluation of the opening."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from archive_sequence import followup_cohorts, pose_stats
from archive_wrist_study import (
    OUT,
    ROOT,
    RUNS,
    index,
    pack,
    policy_stats,
    read_rows,
    require_keys,
)
from train_opening import training_cases

from sim.retention_sequence import tree_action


def zipped_rows(path):
    return [
        json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()
    ]


def archive(dev, long_file, pose):
    out = OUT / "opening"
    out.mkdir(exist_ok=True)
    fine = OUT / "fine-sequence"
    fine_summary = json.loads((fine / "selection.json").read_bytes())
    parents = zipped_rows(fine / "dev.jsonl.gz")
    original = ROOT / "mjwarp-robust-policy"
    manifest = json.loads(
        gzip.decompress((original / "dev.manifest.json.gz").read_bytes())
    )["cases"]
    meta = json.loads(dev.with_suffix(".manifest.json").read_bytes())
    if meta["cases"] != manifest:
        raise ValueError("different development releases")
    cases = index(manifest, lambda r: r["id"])
    seen = {c["seed"] for c in manifest}
    seen.update(
        c["seed"]
        for c in json.loads(
            gzip.decompress((ROOT / "evaluation/poses.manifest.json.gz").read_bytes())
        )["cases"]
    )
    for stage in ("sequence", "fine-sequence"):
        for path in (OUT / stage).glob("seed*-train.jsonl.gz"):
            seen.update(r["seed"] for r in zipped_rows(path))
    v5 = {
        r["id"]: r
        for r in zipped_rows(original / "dev.jsonl.gz")
        if r["policy"] == "v5"
    }
    results = {}
    records = index(read_rows(dev), lambda r: (r["id"], r["policy"]))
    labels = [f"opening{i}" for i in (1, 2, 3)]
    require_keys(records, {(i, k) for i in cases for k in labels})
    require_keys(meta["controllers"], labels)
    for n, (label, parent) in enumerate(
        zip(labels, fine_summary["winners"], strict=True), 1
    ):
        src = RUNS / f"opening-{n}"
        raw = (src / "policy.json").read_bytes()
        cfg = json.loads(raw)
        old = (fine / (parent + ".json")).read_bytes()
        if (
            hashlib.sha256(raw).hexdigest() != meta["controllers"][label]
            or hashlib.sha256(old).hexdigest() != cfg["parent_sha256"]
            or cfg["parent"] != json.loads(old)
        ):
            raise ValueError("controller or parent differs")
        data = read_rows(src / "train.jsonl")
        indexed = index(data, lambda r: r["seed"])
        if seen & indexed.keys():
            raise ValueError("release reused across training stages or dev cohorts")
        seen.update(indexed)
        for fold in (0, 1):
            ids = {r["seed"] for r in data if r["fold"] == fold}
            require_keys(
                ids, {c["seed"] for c in training_cases(cfg["seed"] + fold * 20)}
            )
            if len(ids) != 684:
                raise ValueError("incomplete training fold")
        pack(src / "train.jsonl", out / (label + "-train.jsonl.gz"))
        (out / (label + ".json")).write_bytes(raw)
        new = [records[i, label] for i in cases]
        base = {r["id"]: r for r in parents if r["policy"] == parent}
        stats = policy_stats(new, v5, cases)
        stats["parent"] = parent
        stats["paired_vs_parent"] = policy_stats(new, base, cases)["paired_vs_v5"]
        stats["worst_decile_s"] = float(np.mean(sorted(r["time_s"] for r in new)[:54]))
        right = [
            i
            for i, c in cases.items()
            if c["moving"]
            and c["group"] == "combined"
            and c["options"].get("profile") == "right-low"
        ]
        stats["right_low_moving_full60"] = sum(
            records[i, label]["censored"] and not records[i, label]["latched_low"]
            for i in right
        )
        stats["different_dev_durations"] = sum(
            r["time_s"] != base[r["id"]]["time_s"] for r in new
        )
        stats["opened_on_train"] = sum(
            r["x0"] is not None and tree_action(cfg["trees"][0], r["x0"]) == 1
            for r in data
        )
        stats["paired_opening_outcomes_on_train"] = {
            "rescue": sum(
                r["seconds"][0] < 8.5
                and any(
                    t == 9 and not lock
                    for t, lock in zip(r["seconds"][1:], r["locked"][1:], strict=True)
                )
                for r in data
            ),
            "both_opening_branches_lost_or_locked": sum(
                r["seconds"][0] == 9
                and not r["locked"][0]
                and all(
                    t < 8.5 or lock
                    for t, lock in zip(r["seconds"][1:], r["locked"][1:], strict=True)
                )
                for r in data
            ),
        }
        results[label] = stats
    primary = max(
        labels,
        key=lambda k: (
            -results[k]["low_latches"],
            results[k]["mean_s"],
            results[k]["worst_decile_s"],
        ),
    )
    cells = ("slippery/rest", "slippery/moving", "combined/rest", "combined/moving")
    passed = results[primary]["full60"]["nominal/rest"] >= 52 and all(
        results[k]["low_latches"] == 0
        and min(results[k]["full60"][cell] for cell in cells) >= 44
        for k in labels
    )
    summary = {
        "primary": primary,
        "open_final": passed,
        "training_releases": 4104,
        "training_trajectories": 12312,
        "results": results,
    }
    if long_file or pose:
        if not (long_file and pose):
            raise ValueError("both follow-up cohorts required")
        summary["primary_followup"] = followup_cohorts(
            out,
            out / (primary + ".json"),
            {i: records[i, primary] for i in cases},
            long_file,
            pose,
            primary,
        )
        summary["pose_by_seed"] = {
            label: pose_stats(pose, label, meta["controllers"][label])
            for label in labels
        }
    pack(dev, out / "dev.jsonl.gz")
    (out / "selection.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(primary, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev", type=Path)
    p.add_argument("--long", type=Path)
    p.add_argument("--pose", type=Path)
    a = p.parse_args()
    archive(a.dev, a.long, a.pose)
