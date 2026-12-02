"""Pair intermediate empty-tray pitch preparations with the original guarded loaded waveform."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_projected_roll import init_generic
from train_return_axis import hard
from train_wrist_response import base

from sim import eval_retention as ev


def recipes():
    options = {"original": {}, "ready": {"empty_release_pitch": 2315}}
    for peak in (2339, 2341, 2343, 2345):
        for end in (2315, 2319):
            options[f"{peak}-{end}"] = {
                "empty_pitch_waypoint": peak,
                "empty_release_pitch": end,
            }
    return options


def initialize():
    cfg = base()
    # An unreachable velocity trigger disables only waveform staging and initiation.
    no_pulse = dict(cfg, pulse_gate=[1e9, *cfg["pulse_gate"][1:]])
    init_generic([("original", cfg), ("ordinary", no_pulse)])


class PulseTrace:
    def __init__(self):
        self.before = None
        self.window = []

    def append(self, frame):
        e = ev.ENV
        sample = [round(frame[6]), int(frame[8])]
        if e.pulse_start is None:
            self.before = sample
        elif e.tick <= e.pulse_start + 12:
            self.window.append(sample)


def run(task):
    c, name, options, policy = task
    trace = PulseTrace()
    result = ev.run_one((dict(c, options=dict(c["options"], **options)), policy), trace)
    return {
        "id": c["id"],
        "recipe": name,
        "policy": policy,
        "start": np.rint(ev.ENV.preparation["encoder"]).astype(int).tolist(),
        "seconds": result["time_s"],
        "full": result["censored"],
        "stop": result["stop"],
        "stop_s": result["stop_s"],
        "pulse": result["pulse_tick"],
        "low": result["latched_low"],
        "pulse_before": trace.before if trace.window else None,
        "pulse_trace": trace.window,
    }


def evaluate(pool, cases, choices):
    tasks = (
        (c, name, recipe, policy)
        for c in cases
        for name, recipe in choices.items()
        for policy in ("original", "ordinary")
    )
    return list(pool.map(run, tasks, chunksize=4))


def metrics(rows):
    return {
        "count": len(rows),
        "full": sum(r["full"] for r in rows),
        "mean": float(np.mean([r["seconds"] for r in rows])),
        "latches": sum(r["low"] for r in rows),
        "pulses": sum(r["pulse"] is not None for r in rows),
        "moved_pitch": sum(
            r["pulse_before"] is not None
            and r["pulse_before"][0] - min(v[0] for v in r["pulse_trace"]) >= 2
            for r in rows
        ),
    }


def summarize(rows):
    return {
        n: {
            p: metrics([r for r in rows if r["recipe"] == n and r["policy"] == p])
            for p in ("original", "ordinary")
        }
        for n in dict.fromkeys(r["recipe"] for r in rows)
    }


def main(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    options = recipes()
    save(out / "recipes.json", options)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        summary = {}
        for seed in (387593, 649897):
            result = evaluate(pool, hard(seed, 48, 8), options)
            write_rows(out / f"training-{seed}.jsonl.gz", result)
            summary[seed] = summarize(result)
        # Challenge the incumbent with the best intermediate preparation that
        # actually demonstrated downward pitch travel during a guarded pulse.
        eligible = [
            n
            for n in options
            if "-" in n
            and all(s[n]["original"]["latches"] == 0 for s in summary.values())
            and sum(s[n]["original"]["moved_pitch"] for s in summary.values()) > 0
        ]

        def score(n):
            gains = [
                s[n]["original"]["mean"] - s["original"]["original"]["mean"]
                for s in summary.values()
            ]
            return min(gains) + float(np.mean(gains))

        best = max(eligible, key=score) if eligible else None
        save(
            out / "training.json",
            {"cells": summary, "eligible": eligible, "challenger": best},
        )
        subset = {"original": {}, "ready": options["ready"]}
        if best is not None:
            subset[best] = options[best]
        check = {}
        for seed in (169859, 970997, 441281):
            result = evaluate(pool, hard(seed, 72, 60), subset)
            write_rows(out / f"check-{seed}.jsonl.gz", result)
            check[seed] = summarize(result)
        save(out / "check.json", check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    main(args.out, args.workers)
