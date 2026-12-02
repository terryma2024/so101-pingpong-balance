"""Assemble paired formal results, stress outcomes and reproducible example trajectories."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from report_acceptance import report as write_report
from summarize_retention import summarize

from sim.eval_retention import init_worker, run_one
from sim.fan_tray import BALL_STOP_RADIUS_MM, SAMPLES, edge_radius

DIRECTORY = Path(__file__).resolve().parent


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def stress_results(rows, cases):
    by_case = {c["id"]: c for c in cases}
    result = {}
    for policy in ["fixed", "rule", "ppo-s1"]:
        subset = [r for r in rows if r["policy"] == policy]
        if len(subset) != len(cases) or {r["id"] for r in subset} != set(by_case):
            raise ValueError("incomplete stress outcomes")
        groups = {}
        for r in subset:
            nudge = by_case[r["id"]]["options"].get("nudge")
            state = r["nudge_state"] or ("fell_before_push" if nudge else "slow_motor")
            if state == "fell_before_push" and r["time_s"] >= nudge[0]:
                raise ValueError("missing scheduled push")
            groups.setdefault(state, []).append(r)
        out = {}
        for state, g in groups.items():
            t = np.array([r["time_s"] for r in g])
            out[state] = {
                "n": len(t),
                "retained_60": sum(r["censored"] for r in g),
                "rmst60_s": float(t.mean()),
                "mean_seconds_after_push_capped_at_40": (
                    float((t - 20).mean())
                    if state in ("stationary", "moving")
                    else None
                ),
                "entered_patch": sum(r["patch_crossed"] for r in g),
            }
        result[policy] = out
    return result


def write_traces(out, rows, cases):
    by_case = {c["id"]: c for c in cases}
    indexed = {(r["id"], r["policy"]): r for r in rows}
    wanted = {}
    for group in ("warp", "slippery", "combined"):
        fail = [
            r
            for r in rows
            if r["policy"] == "ppo-s1" and r["group"] == group and r["time_s"] < 60
        ]
        if fail:
            wanted[f"{group}-loss"] = min(fail, key=lambda r: (r["time_s"], r["id"]))[
                "id"
            ]
    rescue = [
        r
        for r in rows
        if r["policy"] == "ppo-s1"
        and r["censored"]
        and indexed[r["id"], "fixed"]["time_s"] < 60
    ]
    if rescue:
        wanted["rescue"] = min(
            rescue, key=lambda r: (indexed[r["id"], "fixed"]["time_s"], r["id"])
        )["id"]
    worse = [
        r
        for r in rows
        if r["policy"] == "ppo-s1"
        and r["time_s"] < 60
        and indexed[r["id"], "fixed"]["censored"]
    ]
    if worse:
        wanted["hold-wins"] = min(worse, key=lambda r: (r["time_s"], r["id"]))["id"]
    init_worker([("ppo-s1", str(DIRECTORY / "policy/seed1.pt"))])
    data = {}
    for kind, cid in wanted.items():
        for p in ("fixed", "rule", "ppo-s1"):
            trajectory = []
            actual = run_one((by_case[cid], p), trajectory)
            original = indexed[cid, p]
            if any(
                actual[k] != original[k]
                for k in ("censored", "time_s", "stop", "writes")
            ):
                raise ValueError(f"replay differs from frozen evaluation: {cid}/{p}")
            data[f"{kind}_{p}"] = np.array(trajectory)
    np.savez_compressed(out / "trajectories.npz", **data)
    angles = np.linspace(0, 2 * np.pi, SAMPLES + 1)
    rim = (
        np.column_stack((np.cos(angles), np.sin(angles)))
        * np.array([1000 * edge_radius(angle) for angle in angles])[:, None]
    )
    save_json(
        out / "trajectories.json",
        {
            "cases": wanted,
            "rim_xy_mm": rim.tolist(),
            "stop_radius_mm": BALL_STOP_RADIUS_MM,
            "releases": {
                cid: by_case[cid]["options"]["start_mm"] for cid in wanted.values()
            },
            "outcomes": {
                cid: {p: indexed[cid, p] for p in ("fixed", "rule", "ppo-s1")}
                for cid in wanted.values()
            },
            "columns": [
                "control_s",
                "true_right_mm",
                "true_tip_mm",
                "seen_right_mm",
                "seen_tip_mm",
                "roll_encoder",
                "pitch_encoder",
                "roll_goal",
                "pitch_goal",
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src, out = args.results, args.output
    long, replicas, stress = [
        src / (name + ".jsonl") for name in ("formal300", "formal60", "stress60")
    ]
    report = summarize([long, replicas], "ppo-s1", ["ppo-s2", "ppo-s3"], 200)
    stress_cases = json.loads(stress.with_suffix(".manifest.json").read_text())["cases"]
    stresses = stress_results(read_rows(stress), stress_cases)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "acceptance.json", report)
    save_json(out / "stress.json", stresses)
    manifest = json.loads(long.with_suffix(".manifest.json").read_text())
    rows = read_rows(long)
    write_traces(out, rows, manifest["cases"])
    for path in (
        long,
        replicas,
        stress,
        *(p.with_suffix(".manifest.json") for p in (long, replicas, stress)),
        src / "historical.json",
    ):
        (out / (path.name + ".gz")).write_bytes(
            gzip.compress(path.read_bytes(), mtime=0)
        )
    write_report(out)


if __name__ == "__main__":
    main()
