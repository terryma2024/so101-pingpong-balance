"""Summarize paired changes against the prior pitch hold and the closed-loop versus fixed-wrist results."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from train_camera_feedback import save
from train_guard_approach import CROSS
from train_return_axis import read
from train_wrist_response import HOLD, TRAIN


def counts(rs, h):
    return {
        "n": len(rs),
        "full": sum(r["time_s"] >= h for r in rs),
        "full_without_stop": sum(r["time_s"] >= h and r["stop"] is None for r in rs),
        "mean_s": float(np.mean([r["time_s"] for r in rs])),
        "low_latches": sum(r.get("latched_low", False) for r in rs),
        "rejected": sum(not r.get("admitted", True) for r in rs),
    }


def compare(a, b, h):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("release order differs")
    return {
        "before": counts(a, h),
        "after": counts(b, h),
        "gained": sum(
            y["time_s"] >= h > x["time_s"] for x, y in zip(a, b, strict=True)
        ),
        "lost": sum(x["time_s"] >= h > y["time_s"] for x, y in zip(a, b, strict=True)),
    }


def paired(out, key, h):
    grouped = defaultdict(list)
    for r in load(out / (key + ".jsonl.gz")):
        grouped[r["cpu"]["policy"]].append(r)
    return {
        k: {b: counts([r[b] for r in rs], h) for b in ("cpu", "gpu")}
        for k, rs in grouped.items()
    }


def main(out):
    result = {}
    bank = {}
    for k in (*TRAIN, "side", "wrist"):
        rs = load(out / f"train-{k}.jsonl.gz")
        t = np.array([r["seconds"] for r in rs]).reshape(-1, 9, 9)
        low = np.array([r["low"] for r in rs]).reshape(t.shape)
        full = (t >= 6) & ~low.astype(bool)
        bank[str(k)] = {
            "n": len(rs),
            "base": int(full[:, 0, 0].sum()),
            "first_only": int(full[:, :, 0].any(1).sum()),
            "second_only": int(full[:, 0, :].any(1).sum()),
            "two": int(full.any((1, 2)).sum()),
        }
    result["training"] = bank
    primary = read(out / "selection.json")["selected"]
    generic = {}
    for seed in ("dev", *HOLD):
        rs = load(out / f"check-{seed}.jsonl.gz")
        a = [r for r in rs if r["policy"] == "base"]
        b = [r for r in rs if r["policy"] == primary]
        generic[str(seed)] = compare(a, b, 60)
    result["dev_and_new"] = generic
    frozen = {r["id"]: r for r in load(CROSS / "axis-other.jsonl.gz")}
    other = load(out / "response-other.jsonl.gz")
    result["other"] = compare([frozen[r["id"]] for r in other], other, 60)
    result["handoff"] = {
        f.stem.split(".")[0]: paired(out, f.name[:-9], 300 if "-300." in f.name else 60)
        for f in sorted(out.glob("check-record-*.jsonl.gz"))
    }
    result["ablation"] = paired(out, "ablation-60", 60)
    result["prepared"] = {}
    fix = load(out / "prepared-fixed.jsonl.gz")
    for seed in ("dev", 862373, 528391, 396773):
        rs = load(out / f"prepared-check-{seed}.jsonl.gz")
        a = [r for r in rs if r["policy"] == "response"]
        b = [r for r in rs if r["policy"] == "prepared"]
        result["prepared"][str(seed)] = {
            "preparation": compare(a, b, 60),
            "active": compare([r for r in fix if r["release_seed"] == seed], b, 60),
        }
    rest = load(out / "prepared-other.jsonl.gz")
    result["prepared_other"] = compare([frozen[r["id"]] for r in rest], rest, 60)
    grouped = defaultdict(list)
    for r in load(out / "archive-launch-60.jsonl.gz"):
        grouped[(r["preparation"], r["policy"])].append(r)
    result["archived_launches"] = {
        f"{prep}/{pol}": {
            "admitted": sum(r["cpu"]["admitted"] for r in rs),
            "releases": len(rs),
            **{
                b: sum(r[b] is not None and r[b]["time_s"] >= 60 for r in rs)
                for b in ("cpu", "gpu")
            },
        }
        for (prep, pol), rs in grouped.items()
    }
    result["moving_entry_handoff"] = paired(out, "moving-entry-handoff", 60)
    fresh = load(out / "moving-entry-generic.jsonl.gz")
    result["moving_entry_generic"] = compare(
        [r for r in fresh if r["policy"] == "base"],
        [r for r in fresh if r["policy"] == "moving-entry"],
        60,
    )
    upward = load(out / "upward-check-633643.jsonl.gz")
    result["upward_trial"] = {}
    for i in (0, 1):
        part = [r for r in upward if r["option"] == i]
        result["upward_trial"][str(i)] = {
            "n": len(part),
            "full": sum(r["full"] for r in part),
            "mean_s": float(np.mean([r["time_s"] for r in part])),
            "low_latches": sum(r["latch"] for r in part),
            "rejected": sum(not r["admitted"] for r in part),
        }
    save(out / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
