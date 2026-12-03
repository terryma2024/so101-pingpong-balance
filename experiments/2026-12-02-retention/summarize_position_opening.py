"""Pair frozen controllers release by release and check the reference against its saved rollouts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from train_camera_feedback import save
from train_return_axis import read


def combine(files):
    return [dict(r, panel=p.name) for p in files for r in load(p)]


def paired(rows, reference="base", horizon=60):
    groups = defaultdict(dict)
    for r in rows:
        key = (r.get("panel"), r["id"])
        group = groups[r["policy"]]
        if key in group:
            raise ValueError(f"repeated release {key}")
        group[key] = r
    base = groups[reference]
    result = {}
    for label, data in groups.items():
        assert data.keys() == base.keys()
        ts = np.array([r["time_s"] for r in data.values()])
        tb = np.array([base[k]["time_s"] for k in data])
        ok, was = ts >= horizon, tb >= horizon
        result[label] = {
            "n": len(ts),
            "held": int(ok.sum()),
            "rescued": int((ok & ~was).sum()),
            "lost": int((~ok & was).sum()),
            "seconds": float(ts.mean()),
            "median": float(np.median(ts)),
            "delta_s": float(np.mean(ts - tb)),
            "uninterrupted": sum(
                r["stop"] is None and r["time_s"] >= horizon for r in data.values()
            ),
            "low_latch": sum(r["latched_low"] for r in data.values()),
        }
    return result


def backend(rows, ref, horizon=60):
    return {
        k: paired(
            [dict(r[k], id=r["id"], policy=r["policy"]) for r in rows], ref, horizon
        )
        for k in ("cpu", "gpu")
    }


def main(out):
    data = {}
    dev = load(out / "dev-core.jsonl.gz") + load(out / "dev-rest.jsonl.gz")
    parent = {
        r["id"]: r
        for r in load(out.parent / "pitch-waypoint6/entry-brake-dev.jsonl.gz")
        if r["policy"] == "entry-brake"
    }
    base = [r for r in dev if r["policy"] == "base"]
    assert len(base) == len(parent) == 720
    for r in base:
        assert dict(r, policy="entry-brake") == parent[r["id"]]
    data["dev_all"] = paired(dev)
    data["dev_cells"] = {
        f"{g}/{'moving' if m else 'static'}": paired(
            [r for r in dev if (r["group"], r["moving"]) == (g, m)]
        )
        for g, m in sorted({(r["group"], r["moving"]) for r in dev})
    }
    data["independent"] = paired(combine(sorted(out.glob("fresh-*.jsonl.gz"))))
    data["prepared_archive"] = backend(load(out / "calibrated-cold.jsonl.gz"), "base")

    def surface(rows):
        matched = {
            (r["panel"], r["id"].rsplit("/", 1)[0])
            for r in rows
            if r["id"].endswith("/camera")
        }
        return {
            f"{tag}/{'moving' if m else 'static'}": paired(
                [
                    r
                    for r in rows
                    if r["moving"] == m
                    and r["id"].endswith("/" + tag.split("-")[0])
                    and (
                        tag != "ruler-matched"
                        or (r["panel"], r["id"].rsplit("/", 1)[0]) in matched
                    )
                ]
            )
            for tag in ["ruler", "camera", "ruler-matched"]
            for m in (True, False)
        }

    fresh = combine(sorted(out.glob("profile-fresh-*.jsonl.gz")))
    assert len({r["panel"] for r in fresh}) == 3
    data["profile_independent"] = surface(fresh)
    rdev = load(out / "profile-dev.jsonl.gz")
    for r in rdev:
        if r["policy"] == "base":
            assert dict(r, policy="entry-brake") == parent[r["id"]]
    data["profile_dev"] = {
        str(m): paired([r for r in rdev if r["moving"] == m]) for m in (False, True)
    }
    loaded = load(out / "loaded-cpu-gpu.jsonl.gz")
    data["loaded"] = {
        f"{pr}/{rep}": backend(
            [r for r in loaded if r["id"].startswith(f"{pr}/{rep}/")], "passive"
        )
        for pr in ["right-low", "tip-low"]
        for rep in [1, 2]
    }
    screen = read(out / "loaded-selection.json")
    held = load(out / "loaded-held.jsonl.gz")
    lookup = {(r["id"], r["policy"]): r for r in held}
    selected = []
    for r in loaded:
        pr, rep, shape, *_ = r["id"].split("/")
        fold = screen[str(3 - int(rep))]
        if shape in fold["geometry"][pr] and r["policy"] in ("base", "held_opening"):
            comparison = lookup[
                r["id"], "base" if r["policy"] == "base" else fold["chosen"]
            ]
            for k in ("time_s", "latched_low", "stop", "pulse_tick"):
                assert comparison[k] == r["cpu"][k]
            selected.append(r)
    data["loaded_held"] = backend(selected, "base")
    for prefix, horizon in [
        ("pretilt-held", 60),
        ("side-confirmed", 60),
        ("pretilt-long", 300),
        ("mobile-tip", 60),
        ("mobile-pretilt", 60),
    ]:
        rows = load(out / f"{prefix}-paired.jsonl.gz")
        cpu = load(out / f"{prefix}-cpu.jsonl.gz")
        assert len(cpu) == len(rows) and all(r["admitted"] for r in cpu)
        arms = [
            {
                "id": r["id"],
                "policy": ("trained" if r["recipe"] == "2097-2315" else r["recipe"])
                + "/"
                + r["policy"],
                "cpu": r,
                "gpu": r["gpu"],
            }
            for r in rows
        ]
        data[prefix] = {
            pr: backend(
                [r for r in arms if r["id"].startswith(pr + "/")],
                "original/active",
                horizon,
            )
            for pr in sorted({r["id"].split("/")[0] for r in arms})
        }
    axes = load(out / "pretilt-axes.jsonl.gz")
    data["pretilt_axes"] = backend(axes, "fixed", 300)
    long = {
        (r["id"], r["policy"]): r
        for r in load(out / "pretilt-long-paired.jsonl.gz")
        if r["recipe"] == "trained"
    }
    discrepancies = {"cpu": [], "gpu": []}
    for r in axes:
        if r["policy"] in ("fixed", "both"):
            prior = long[r["id"], "fixed" if r["policy"] == "fixed" else "active"]
            discrepancies["cpu"].append(abs(r["cpu"]["time_s"] - prior["time_s"]))
            discrepancies["gpu"].append(
                abs(r["gpu"]["time_s"] - prior["gpu"]["time_s"])
            )
    data["axes_recheck_max_s"] = {k: max(v) for k, v in discrepancies.items()}
    strokes = load(out / "mobile-strokes-paired.jsonl.gz")
    data["mobile_strokes"] = backend(
        [
            {"id": r["id"], "policy": r["recipe"], "cpu": r, "gpu": r["gpu"]}
            for r in strokes
        ],
        "prior",
    )
    prior = {
        r["id"]: r
        for r in load(out / "mobile-pretilt-paired.jsonl.gz")
        if r["recipe"] == "trained" and r["policy"] == "active"
    }
    for r in strokes:
        if r["recipe"] == "prior":
            assert r["time_s"] == prior[r["id"]]["time_s"]
    tr = combine(sorted(out.glob("pretilt-transfer-*.jsonl.gz")))
    assert len(tr) == 864
    for r in tr:
        if not r["admitted"]:
            r["stop"] = r["reason"]
            r["moving"] = "-09-" in r["id"]
    data["pretilt_transfer"] = {
        str(m): paired([r for r in tr if r["moving"] == m], "prior")
        for m in (False, True)
    }
    data["transfer_rejected"] = {
        k: sum(not r["admitted"] for r in tr if r["policy"] == k)
        for k in sorted({r["policy"] for r in tr})
    }
    save(out / "results.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
