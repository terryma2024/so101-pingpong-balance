"""Check the contact settings suggested by printed-spin persistence against the full historical releases."""

import argparse
import json
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import recorded_takeover
from check_return_transfer import launch_jobs
from fit_outline_paths import DIAGONAL, EARLY, GRADE, LIFTED, RIGHT, SIDE
from moving_anchors import PRIOR
from settled_roll_study import write_rows
from train_camera_feedback import save


def main(out):
    contact = json.loads((out / "spin-contact.json").read_bytes())
    if contact.get("status") != "screened":
        save(out / "spin-transfer.json", {"status": "unidentified", "failed": {}})
        return
    records = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    ids = json.loads((out / "held.json").read_bytes())["models"]
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    checks = []
    hist = []
    criteria = {}
    center = contact["patch_center_mm"]
    for label, slide, torque, width in (
        ("prior", 0.08, 0.005, None),
        ("torsion", 0.08, 0.00005, None),
        ("both", 0.005, 0.00005, None),
        ("patch8", 0.08, 0.00005, 8),
        ("patch20", 0.08, 0.00005, 20),
    ):
        models = {k: [slide, *fit["models"][k][1:]] for k in ids}
        recorded_takeover.init_worker()
        env = recorded_takeover.ENV
        still.ENV = env
        env.m.geom_friction[env.ids, 1] = torque
        jobs = [j for j in launch_jobs(out, models) if j[0]["stage"] == 0]
        patch = [*center, width, 0.005 / 0.08, 1.0] if width is not None else None
        jobs = [(dict(c, slip_patch=patch), p, k, s, r) for c, p, k, s, r in jobs]
        cp = [replay.cpu(j) for j in jobs]
        gp = replay.gpu(jobs)
        hist.extend(
            {
                "contact": label,
                "name": c["name"],
                "model": k,
                "launch": c["launch_source"],
                "cpu": a,
                "gpu": b,
            }
            for (c, _, k, _, _), a, b in zip(jobs, cp, gp, strict=True)
        )
        manifest = [
            (k, n, s)
            for k in ids
            for n in (RIGHT, EARLY, GRADE, LIFTED, SIDE, DIAGONAL)
            for s in ([omega] if n == LIFTED else [0, 1])
        ]
        quiet = [(k, n, 1) for k in ids for n, r in records.items() if "quiet_s" in r]
        for group in (manifest, quiet):
            tasks = [
                (dict(records[n], slip_patch=patch), models[k], s) for k, n, s in group
            ]
            cp = [still.cpu(job) for job in tasks]
            gp = still.gpu(tasks)
            checks.extend(
                {"contact": label, "model": k, "name": n, "spin": s, "cpu": a, "gpu": b}
                for (k, n, s), a, b in zip(group, cp, gp, strict=True)
            )
        for k in ids:
            fails = []
            for n in dict.fromkeys(r["name"] for r in checks):
                for b in ("cpu", "gpu"):
                    sub = [
                        r[b]
                        for r in checks
                        if r["contact"] == label and r["model"] == k and r["name"] == n
                    ]
                    if "quiet_s" in records[n]:
                        passed = all(not r["fell"] for r in sub)
                    else:
                        lo, hi = records[n]["bounds"]
                        avg = sum(r["duration"] for r in sub) / len(sub)
                        passed = (
                            all(r["fell"] for r in sub) and lo - 0.5 <= avg <= hi + 0.5
                        )
                    if not passed:
                        fails.append([n, b])
            criteria[label + "/" + k] = fails
    write_rows(out / "spin-archive.jsonl.gz", checks)
    write_rows(out / "spin-history.jsonl.gz", hist)
    save(out / "spin-transfer.json", {"status": "screened", "failed": criteria})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
