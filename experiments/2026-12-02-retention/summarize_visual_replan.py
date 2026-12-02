"""Audit paired retention, short-action reachability and recorded handoff eligibility."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from recorded_takeover import DATA, stop_time
from train_camera_feedback import save
from train_return_axis import read
from train_visual_replan import CHECK, TRAIN


def cell(rows, horizon):
    return {
        "n": len(rows),
        "full": sum(r["time_s"] >= horizon for r in rows),
        "active_full": sum(r["time_s"] >= horizon and r["stop"] is None for r in rows),
        "latches": sum(r["latched_low"] for r in rows),
        "mean_s": float(np.mean([r["time_s"] for r in rows])),
    }


def paired(rows):
    by_policy = {}
    for r in rows:
        by_policy.setdefault(r["policy"], []).append(r)
    ref = by_policy["base"]
    if len({r["id"] for r in ref}) != len(ref):
        raise ValueError("duplicate reference release ids")
    output = {}
    for name, group in by_policy.items():
        if [r["id"] for r in group] != [r["id"] for r in ref]:
            raise ValueError("unpaired release ids")
        output[name] = dict(
            cell(group, 60),
            rescued=sum(
                a["time_s"] >= 60 > b["time_s"] for a, b in zip(group, ref, strict=True)
            ),
            lost=sum(
                a["time_s"] < 60 <= b["time_s"] for a, b in zip(group, ref, strict=True)
            ),
        )
    return output


def main(out):
    gathered = {}
    for iteration in (1, 2):
        rows = [
            r
            for seed in TRAIN
            for r in load(out / f"train-{iteration}-{seed}.jsonl.gz")
        ]
        reached = [r for r in rows if r["view"] is not None]
        if any(r["view"][0] != r["tick"] for r in reached):
            raise ValueError("training decision reused a stale feature")
        rescues = [
            r
            for r in reached
            if r["seconds"][0] < 6
            and any(
                t >= 6 and not latched
                for t, latched in zip(r["seconds"], r["latch"], strict=True)
            )
        ]
        gathered[iteration] = {
            "releases": len({r["case_seed"] for r in rows}),
            "scheduled": len(rows),
            "observed": len(reached),
            "action_rollouts": len(reached) * 12,
            "short_rescue_states": len(rescues),
            "short_rescue_releases": len({r["case_seed"] for r in rescues}),
            "observed_by_tick": dict(
                sorted(Counter(r["tick"] for r in reached).items())
            ),
        }
    checks = {}
    allchecks = []
    for seed in CHECK:
        rr = load(out / f"check-{seed}.jsonl.gz")
        checks[seed] = paired(rr)
        if checks[seed]["base"]["n"] != 72:
            raise ValueError("incomplete independent release set")
        allchecks.extend(dict(r, id=f"{seed}/{r['id']}") for r in rr)
    dev = load(out / "dev.jsonl.gz")
    cells = {
        f"{group}-{'moving' if moving else 'static'}": paired(
            [r for r in dev if (r["group"], r["moving"]) == (group, moving)]
        )
        for group, moving in sorted({(r["group"], r["moving"]) for r in dev})
    }
    if len(cells) != 10 or any(v["base"]["n"] != 72 for v in cells.values()):
        raise ValueError("incomplete development cells")
    historical = load(out.parent / "pitch-waypoint6/entry-brake-dev.jsonl.gz")
    keys = ("id", "time_s", "stop", "latched_low", "writes", "pulse_tick")

    def signals(rows):
        return sorted(tuple(r[k] for k in keys) for r in rows)

    if signals(historical) != signals([r for r in dev if r["policy"] == "base"]):
        raise ValueError(
            "incumbent no longer matches the recorded development outcomes"
        )
    onset = [r["onset_tick"] for r in allchecks if "onset_tick" in r]
    observed = [
        r["onset"]["tick"] if r["onset"] is not None else None
        for r in load(out / "onset-authority.jsonl.gz")
    ]
    if onset != observed:
        raise ValueError(
            "short actuator traces disagree with the 60-second onset schedule"
        )
    replay = {}
    for tag in ("roll-prestop", "cold-archive"):
        rows = load(out / f"{tag}.jsonl.gz")
        names = [r.get("policy", r["cpu"].get("policy")) for r in rows]
        replay[tag] = {
            k: {
                b: cell([r[b] for r, n in zip(rows, names, strict=True) if n == k], 60)
                for b in ("cpu", "gpu")
            }
            for k in sorted(set(names))
        }
    old = {}
    for name, horizon in (
        ("simple-brake-right", 60),
        ("conservative-right", 60),
        ("direction-long", 300),
    ):
        prefix = out.parent / "pitch-waypoint6"
        spec = read(prefix / f"roll-{name}-inputs.json")["cases"]
        rr = load(prefix / f"roll-{name}.jsonl.gz")
        n = len({r["cpu"]["policy"] for r in rr})
        if len(rr) != len(spec) * n:
            raise ValueError("archived handoff ordering mismatch")
        data = {}
        for j, r in enumerate(rr):
            a = spec[j // n]["anchor"]
            assert (r["name"], r["stage"]) == (a["name"], a["stage"])
            eligible = a["receipt_s"] < stop_time(read(DATA / (a["name"] + ".json")))
            for b in ("cpu", "gpu"):
                key = f"{r['cpu']['policy']}/{b}/{'pre' if eligible else 'post'}"
                data.setdefault(key, []).append(r[b])
        old[name] = {k: cell(v, horizon) for k, v in data.items()}
    save(
        out / "results.json",
        {
            "training": gathered,
            "independent": checks,
            "independent_total": paired(allchecks),
            "dev": cells,
            "dev_total": paired(dev),
            "recorded": replay,
            "previous_handoff_timing": old,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
