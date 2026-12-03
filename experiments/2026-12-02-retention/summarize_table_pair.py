"""Summarize the paired motor, camera, and simulation checks without averaging distinct starting times."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from fit_wrist_response import load
from train_camera_feedback import save
from train_return_axis import read


def groups(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def policy_stats(rows):
    return {
        "n": len(rows),
        "mean_s": mean(r["time_s"] for r in rows),
        "full": sum(r["censored"] for r in rows),
        "uninterrupted_full": sum(r["censored"] and r["stop"] is None for r in rows),
        "latched": sum(r["latched_low"] for r in rows),
        "stops": dict(Counter(r["stop"] or "none" for r in rows)),
    }


def paired(out, name, source):
    rows = load(out / (name + ".jsonl.gz"))
    result = {}
    for case, rr in groups(rows, source).items():
        ids = None
        result[case] = {}
        for k, vs in groups(rr, lambda r: r["recipe"] + "/" + r["policy"]).items():
            current = {r["id"] for r in vs}
            assert len(current) == len(vs) and (ids is None or ids == current), (
                name,
                case,
                k,
            )
            ids = current
            result[case][k] = {
                "cpu": policy_stats(vs),
                "gpu": policy_stats([r["gpu"] for r in vs]),
            }
    return result


def physics(rows):
    out = {}
    for k, vs in groups(rows, lambda r: r["key"]).items():
        out[k] = {}
        for i, rs in groups(vs, lambda r: str(r["index"])).items():
            out[k][i] = {
                "matched": sum(r["in_window"] for r in rs),
                "n": len(rs),
                "mean_rmse_mm": None
                if any(r["rmse"] is None for r in rs)
                else mean(r["rmse"] for r in rs),
            }
    return out


def optical(out):
    data = read(out / "side-paths.json")
    calibrated = read(out / "side-camera-calibration.json")
    result = {}
    for k, r in data.items():
        t = np.array(r["t"])
        w = np.array(r["wrist_t"])
        good = t <= w[-1]
        v = np.column_stack(
            [np.interp(t[good], w, z) for z in np.array(r["wrist_xy"]).T]
        )
        arr = np.array(r["fits"]["400/0"]["xy"])[good]
        e = arr - v
        fit = calibrated["fits"][k][str(calibrated["focal"])]["joint"]
        result[k] = {
            "n_side": len(t),
            "overlap": len(v),
            "offset_mm": e.mean(axis=0).tolist(),
            "relative_rmse_mm": np.sqrt(np.mean((e - e[0]) ** 2, axis=0)).tolist(),
            "side_span_s": float(t[-1] - t[0]),
            "first_side_s": float(t[0]),
            "held_rim_px": fit["held_rim_px"],
            "held_ball_px": fit["held_ball_px"],
        }
    return result


def general(out):
    d = out / "general"
    rr = load(d / "dev-core.jsonl.gz")
    dev = {}
    for policy, vs in groups(rr, lambda r: r["policy"]).items():
        cells = groups(
            vs, lambda r: r["group"] + ("/moving" if r["moving"] else "/static")
        )
        assert len(cells) == 5 and all(len(rs) == 72 for rs in cells.values())
        dev[policy] = {k: policy_stats(rs) for k, rs in cells.items()}
        dev[policy]["qualified"] = all(
            v["full"] >= (69 if k == "nominal/static" else 58) and not v["latched"]
            for k, v in dev[policy].items()
        )
    fresh = [r for p in sorted(d.glob("check-*.jsonl.gz")) for r in load(p)]
    return {
        "frozen": read(d / "frozen.json")["chosen"],
        "dev": dev,
        "archive": {
            k: {
                backend: policy_stats([r[backend] for r in vs])
                for backend in ("cpu", "gpu")
            }
            for k, vs in groups(
                load(d / "archive.jsonl.gz"), lambda r: r["policy"]
            ).items()
        },
        "fresh": {
            k: {
                g: policy_stats(a)
                for g, a in groups(
                    vs,
                    lambda r: (
                        r["id"].split("/")[-1]
                        + ("/moving" if r["moving"] else "/static")
                    ),
                ).items()
            }
            for k, vs in groups(fresh, lambda r: r["policy"]).items()
        },
    }


def main(out):
    result = {}
    for prefix in ("", "side-"):
        result[prefix + "train_wrist"] = paired(
            out,
            prefix + "wrist-held-paired",
            lambda r: "/".join(r["id"].split("/")[:2]),
        )
    result["optical_transfer"] = paired(
        out, "optical-wrist-paired", lambda r: "/".join(r["id"].split("/")[:3])
    )
    result["dual_tip"] = paired(
        out, "roll-held-paired", lambda r: r["id"].split("/")[1]
    )
    result["three_origins"] = paired(
        out, "camera-wrist-paired", lambda r: r["id"].split("/")[1]
    )
    result["joint_tip_physics"] = physics(
        [
            r
            for r in load(out / "joint-physics-verified.jsonl.gz")
            if r["index"].startswith("tip")
        ]
    )
    result["joint_table_physics"] = physics(load(out / "joint-table-verified.jsonl.gz"))
    result["three_origin_physics"] = physics(load(out / "camera-physics.jsonl.gz"))
    result["camera"] = optical(out)
    traces = load(out / "primed-traces.jsonl.gz")
    by = groups(traces, lambda r: r["id"].split("/")[-3])
    for k, rs in by.items():
        onsets = []
        for r in rs:
            path = np.array(r["path"])
            pre = path[path[:, 0] <= r["stop_s"] + 1e-6]
            enc = np.rint(pre[:, 5])
            ix = np.flatnonzero(enc > enc[0])
            onsets.append(pre[ix[0], 0] if len(ix) else None)
        vals = [float(v) for v in onsets if v is not None]
        result.setdefault("primed_roll", {})[k] = {
            "n": len(rs),
            "positive_travel": len(vals),
            "mean_first_count_s": mean(vals) if vals else None,
        }
    result["clock_matched"] = paired(
        out, "same-clock-wrist", lambda r: r["id"].split("/")[1]
    )
    result["general"] = general(out)
    result["long"] = read(out / "camera-long.json")
    save(out / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
