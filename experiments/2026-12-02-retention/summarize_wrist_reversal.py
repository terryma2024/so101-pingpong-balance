"""Aggregate paired retention, optical motion, camera-fit validity and the frozen development panel."""

import argparse
from pathlib import Path
from statistics import mean

from fit_wrist_response import load
from summarize_table_pair import general, groups, policy_stats
from train_camera_feedback import save
from train_return_axis import read


def by_policy(rows):
    return {"cpu": policy_stats(rows), "gpu": policy_stats([r["gpu"] for r in rows])}


def pairs(rows):
    result = {}
    for index, rs in groups(rows, lambda r: r["id"].split("/")[1]).items():
        result[index] = {}
        ids = None
        for key, vs in groups(rs, lambda r: r["recipe"] + "/" + r["policy"]).items():
            unique = {r["id"] for r in vs}
            assert len(unique) == len(vs) and (ids is None or ids == unique)
            ids = unique
            result[index][key] = by_policy(vs)
    return result


def camera_checks(out, method):
    raw = load(out / f"shared-{method}-physics.jsonl.gz")
    active = groups(
        load(out / f"shared-{method}-control.jsonl.gz"), lambda r: r["id"].split("/")[1]
    )
    summary = {}
    for k, rs in groups(raw, lambda r: r["id"].split("/")[1]).items():
        match = [r for r in rs if r["matched"]]
        v = active[k]
        assert len(rs) == 8 and len(v) == 2 * len(match)
        assert {r["id"] for r in match} == {r["id"].rsplit("/", 3)[0] for r in v}
        errors = {
            s: [r["held_path_rmse_mm"][s] for r in rs if s in r["held_path_rmse_mm"]]
            for s in ("wrist", "diameter")
        }
        summary[k] = {
            "matched": len(match),
            "total": len(rs),
            "errors_mm": {s: mean(a) if a else None for s, a in errors.items()},
            "n_with_tail": len(errors["wrist"]),
            "control": by_policy(v) if v else None,
        }
    return summary


def main(out):
    res = {"video": {}}
    for name, v in read(out / "roll-video.json").items():
        a = v["primary"]
        rs = a["rows"]
        res["video"][name] = {
            "n": len(rs),
            "points": a["n_points"],
            "gain": a["gain"],
            "rmse_deg": a["rmse_deg"],
            "encoder_range": [
                min(r["encoder"] for r in rs),
                max(r["encoder"] for r in rs),
            ],
            "sensitivity": [r["gain"] for r in v["sensitivity"]],
        }
    res["reversal"] = pairs(load(out / "held-paired.jsonl.gz"))
    res["pitch"] = pairs(load(out / "pitch-held-paired.jsonl.gz"))
    res["ideal"] = pairs(load(out / "grade-held.jsonl.gz"))
    res["gains"] = {
        k: pairs(v)
        for k, v in groups(
            load(out / "optical-gain-paired.jsonl.gz"), lambda r: r["id"].split("/")[5]
        ).items()
    }
    res["camera"] = {
        key: camera_checks(out, key) for key in ("camera", "sphere", "affine")
    }
    res["sphere_trained"] = pairs(load(out / "sphere-policy-held.jsonl.gz"))
    res["five_minute"] = load(out / "shared-long-control.jsonl.gz")
    res["general"] = general(out)
    save(out / "results.json", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
