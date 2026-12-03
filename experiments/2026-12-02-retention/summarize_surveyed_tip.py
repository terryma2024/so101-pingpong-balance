"""Summarize paired wrist retention, transferable geometry, and frozen development checks."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from fit_wrist_response import load
from train_camera_feedback import save
from train_loss_matched_general import CHECK
from train_return_axis import read


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def outcome(rows):
    return {
        "n": len(rows),
        "mean_s": mean(r["time_s"] for r in rows),
        "full": sum(r["censored"] for r in rows),
        "low_latches": sum(r["latched_low"] for r in rows),
    }


def both(rows):
    return {"cpu": outcome(rows), "gpu": outcome([r["gpu"] for r in rows])}


def matched(out):
    folds = read(out / "matched-control-selection.json")
    rows = load(out / "matched-held-paired.jsonl.gz")
    by_id = grouped(rows, lambda r: r["id"])
    assert len(by_id) == 64
    groups = defaultdict(list)
    for key, variants in by_id.items():
        train_rep = str(3 - int(key.split("/")[1]))
        fold = folds[train_rep]
        pairs = {(r["recipe"], r["policy"]): r for r in variants}
        assert len(pairs) == len(variants)
        for label, pair in {
            "recorded": ("recorded", "active"),
            "direct": ("direct", "active"),
            "selected": (fold["recipe"], fold["controller"]),
            "selected_fixed": (fold["recipe"], "fixed"),
        }.items():
            assert pairs[pair]["admitted"]
            groups[label].append(pairs[pair])
    traces = read(out / "matched-authority.json")
    assert {r["id"] for r in traces} == by_id.keys()
    return {
        "policies": {k: both(rr) for k, rr in groups.items()},
        "roll_pitch_goal_changed_before_stop": [
            sum(r["goal_travel"][i] >= 1 for r in traces) for i in (0, 1)
        ],
        "roll_pitch_encoder_changed_before_stop": [
            sum(r["read_travel"][i] >= 1 for r in traces) for i in (0, 1)
        ],
        "mean_40mm_s": mean(r["true40_s"] for r in traces),
        "mean_stop_s": mean(r["before_stop_s"] for r in traces),
        "largest_oracle_gain_over_fixed_s": max(
            r["best_s"] - r["fixed_s"] for r in traces
        ),
        "largest_oracle_gain_over_active_s": max(
            r["best_s"] - r["active_s"] for r in traces
        ),
        "longest_bounded_stroke_s": max(r["best_s"] for r in traces),
    }


def geometry(out):
    initial = read(out / "loss-refined-check.json")
    curves = {
        k: {rep: mean(r["rmse"] for r in rs) for rep, rs in checks.items()}
        for k, checks in initial.items()
        if all(r["both_in_window"] for rs in checks.values() for r in rs)
    }
    verification = load(out / "path-constrained-verified.jsonl.gz")
    detail = {}
    for rep, vs in grouped(verification, lambda r: r["repeat"]).items():
        detail[rep] = {
            "mean_rmse_mm": mean(r["rmse"] for r in vs),
            "both_in_window": sum(r["both_in_window"] for r in vs),
            "n": len(vs),
        }
    response = {}
    if all(r["both_in_window"] for r in verification):
        trials = load(out / "path-constrained-wrist.jsonl.gz")
        response = {
            k: both(vs) for k, vs in grouped(trials, lambda r: r["recipe"]).items()
        }
    return {
        "initial_qualified_rmse_mm": curves,
        "constrained_path": detail,
        "constrained_wrist": response,
    }


def transfer(out):
    forecasts = {
        r["id"]: r for r in load(out / "paired-ruler-refined-forecasts.jsonl.gz")
    }
    groups = defaultdict(list)
    for r in load(out / "paired-ruler-refined-paired.jsonl.gz"):
        if (r["policy"], r["recipe"]) == ("fixed", "recorded"):
            f = forecasts[r["id"]]
            lo, hi = f["side_loss_s"]
            groups["/".join(r["id"].split("/")[:2])].append(
                dict(
                    r,
                    both_in_window=all(
                        lo <= t <= hi for t in (r["time_s"], r["gpu"]["time_s"])
                    ),
                    rmse=f["rmse"],
                )
            )
    return {
        k: dict(
            both(rr),
            both_in_window=sum(r["both_in_window"] for r in rr),
            rms_mm=mean(r["rmse"] for r in rr)
            if all(r["rmse"] is not None for r in rr)
            else None,
        )
        for k, rr in groups.items()
    }


def general(out):
    fresh = []
    for seed in CHECK:
        fresh.extend(load(out / f"general-fresh-{seed}.jsonl.gz"))
    rows = load(out / "general-dev-core.jsonl.gz")
    reference = {
        r["id"]: r
        for r in load(out.parent / "pitch-waypoint6/entry-brake-dev.jsonl.gz")
    }
    baseline = [r for r in rows if r["policy"] == "base"]
    assert len(baseline) == len({r["id"] for r in baseline}) == 360
    for r in baseline:
        assert dict(r, policy="entry-brake") == reference[r["id"]]
    dev = {}
    for k, variants in grouped(rows, lambda r: r["policy"]).items():
        assert {r["id"] for r in variants} == {r["id"] for r in baseline}
        cells = grouped(
            variants, lambda r: r["group"] + ("/moving" if r["moving"] else "/static")
        )
        assert len(cells) == 5 and all(len(rs) == 72 for rs in cells.values())
        dev[k] = {g: outcome(vs) for g, vs in cells.items()}
        dev[k]["passes"] = all(
            v["full"] >= (69 if g == "nominal/static" else 58) and not v["low_latches"]
            for g, v in dev[k].items()
        )
    archived = grouped(load(out / "general-archive.jsonl.gz"), lambda r: r["policy"])
    return {
        "fresh": {
            p: {
                k: outcome(rs)
                for k, rs in grouped(
                    vs,
                    lambda r: (
                        r["id"].split("/")[-1]
                        + ("/moving" if r["moving"] else "/static")
                    ),
                ).items()
            }
            for p, vs in grouped(fresh, lambda r: r["policy"]).items()
        },
        "dev_core": dev,
        "archive": {
            k: {
                backend: outcome([r[backend] for r in vs]) for backend in ("cpu", "gpu")
            }
            for k, vs in archived.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    save(
        out / "results.json",
        {
            "geometry": geometry(out),
            "matched": matched(out),
            "transfer": transfer(out),
            "general": general(out),
        },
    )
