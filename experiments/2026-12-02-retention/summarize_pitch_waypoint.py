"""Verify matched releases and summarize physical travel, retention, and waveform counterfactuals."""

import argparse
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from train_camera_feedback import save
from train_pitch_ready import CHECK
from train_return_axis import read


def contrast(left, right):
    assert [v["id"] for v in left] == [v["id"] for v in right]
    return {
        "count": len(left),
        "original_full": sum(r["full"] for r in left),
        "alternative_full": sum(r["full"] for r in right),
        "gained": sum(
            not a["full"] and b["full"] for a, b in zip(left, right, strict=True)
        ),
        "lost": sum(
            a["full"] and not b["full"] for a, b in zip(left, right, strict=True)
        ),
        "mean_seconds_change": float(
            np.mean(
                [b["seconds"] - a["seconds"] for a, b in zip(left, right, strict=True)]
            )
        ),
        "latches": [
            sum(r.get("low", r.get("latch", False)) for r in group)
            for group in (left, right)
        ],
    }


def wave(out):
    allrows = {}
    chosen = read(out / "training.json")["challenger"]
    for seed in (169859, 970997, 441281):
        rs = load(out / f"check-{seed}.jsonl.gz")
        floors = load(out / f"floor-{seed}.jsonl.gz")

        def select(src, name, pol):
            return [r for r in src if r["recipe"] == name and r["policy"] == pol]

        ref = select(rs, "original", "original")
        new = select(rs, chosen, "original")
        floor = select(floors, chosen, "original")
        assert [r["pulse"] for r in new] == [r["pulse"] for r in floor]
        assert all(v[1] >= 2314 for r in floors for v in r["pulse_trace"])
        assert all(
            np.array_equal(a["start"], b["start"])
            for a, b in zip(new, floor, strict=True)
        )
        allrows[seed] = {
            "posture": contrast(ref, new),
            "lower_waveform": contrast(floor, new),
            "original_waveform": contrast(select(floors, "original", "original"), ref),
            "active_at_old_pose": contrast(select(floors, "original", "fixed"), ref),
            "active_at_new_pose": contrast(select(floors, chosen, "fixed"), new),
            "new_motion": sum(
                bool(r["pulse_trace"])
                and min(v[0] for v in r["pulse_trace"]) <= r["pulse_before"][0] - 2
                for r in new
            ),
            "clipped_motion": sum(
                bool(r["pulse_trace"])
                and min(v[0] for v in r["pulse_trace"]) <= r["pulse_before"][0] - 2
                for r in floor
            ),
        }
    return allrows


def ready(out):
    outrows = {}
    for seed in CHECK:
        rs = load(out / f"ready-ablation-{seed}.jsonl.gz")
        groups = {
            k: [r for r in rs if r["policy"] == k] for k in ("base", "0-0", "0-1")
        }
        ref = groups["base"]
        assert all(
            [r["encoder"] for r in ref] == [r["encoder"] for r in part]
            for part in groups.values()
        )
        outrows[seed] = {
            k: dict(
                contrast(ref, part), rises=sum(r["rise_tick"] is not None for r in part)
            )
            for k, part in groups.items()
        }
    archived = load(out / "ready-archive-60.jsonl.gz")
    ar = {}
    for k in ("base", "0-0", "0-1"):
        part = [r for r in archived if r["policy"] == k]
        ar[k] = {
            b: {
                "full": sum(r[b]["censored"] for r in part),
                "latches": sum(r[b]["latched_low"] for r in part),
            }
            for b in ("cpu", "gpu")
        }
    return {"generic": outrows, "archived": ar}


def observations(out):
    real = read(out / "recorded-staircases.json")
    stats = {}
    for n, moving in (("loaded", True), ("empty", False)):
        part = [r for r in real if (r["sequence"] == "loaded") == moving]
        stats[n] = {}
        for gap in ("10", "4", "0"):
            windows = [r["gaps"][gap]["to_two"] for r in part if gap in r["gaps"]]
            successes = [v for v in windows if v is not None]
            stats[n][gap] = [
                len(windows),
                len(successes),
                float(np.median(successes)) if successes else None,
            ]
    sim = load(out / "rise-time.jsonl.gz")
    for r in sim:
        assert len({v["initial"] for v in r["travel"].values()}) == 1
    return {
        "actual": stats,
        "simulated": {
            k: np.percentile(
                [r["travel"][k]["rise_tick"] / 30 for r in sim], [0, 50, 100]
            ).tolist()
            for k in sim[0]["travel"]
        },
    }


def main(out):
    save(
        out / "summary.json",
        {"pitch": observations(out), "waveform": wave(out), "readiness": ready(out)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
