"""Transfer the fitted outer lobe to full recorded wrist histories; vary offline initial ball state."""

import argparse
import json
from pathlib import Path

import check_moving_paths as replay
import numpy as np
import recorded_takeover
from check_outline_rim import RimEnv
from moving_anchors import PRIOR
from settled_roll_study import write_rows


def launch_jobs(out, models):
    spin = json.loads((out / "moving-spin.json").read_bytes())
    tracks = json.loads((out / "moving-side.json").read_bytes())
    jobs = []
    for c, p, m, s, r in replay.jobs_for(out, models, True):
        if s != 1 or c["launch_source"] != "side":
            continue
        jobs.append((c, p, m, s, r))
        n = c["name"]
        rows = tracks[n]["rows"]
        t = np.array([row["t"] - 0.04 - c["receipt_s"] for row in rows])
        pts = np.array([row["xy"] for row in rows])
        mask = abs(t) < 0.27
        polynomial = np.polyfit(t[mask], pts[mask], 2)
        cc = dict(
            c,
            position=polynomial[2].tolist(),
            velocity=polynomial[1].tolist(),
            launch_source="centered",
        )
        ref = dict(r, pos=cc["position"])
        jobs.append((cc, p, m, s, ref))
        reading = spin[n]["wrist"][str(c["stage"])]["centered"]
        if reading.get("omega") and reading["held_rmse_px"] < reading["null_rmse_px"]:
            jobs.append(
                (dict(cc, launch_source="centered+print"), p, m, reading["omega"], ref)
            )
    return jobs


def main(out):
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    lobe = json.loads((out / "lobe-fit.json").read_bytes())
    models = {k: fit["models"][k] for k in lobe["check_ids"]}
    jobs = launch_jobs(out, models)
    rows = []
    for k in dict.fromkeys(["legacy", lobe["selected"]]):
        recorded_takeover.init_worker()
        recorded_takeover.ENV = RimEnv(0, None, lobe["profiles"][k])
        cpu = [replay.cpu(j) for j in jobs]
        gpu = replay.gpu(jobs)
        rows.extend(
            {
                "shape": k,
                "name": c["name"],
                "stage": c["stage"],
                "model": m,
                "initial": c["launch_source"],
                "spin": s,
                "cpu": a,
                "gpu": b,
            }
            for (c, _, m, s, _), a, b in zip(jobs, cpu, gpu, strict=True)
        )
    write_rows(out / "lobe-transfer.jsonl.gz", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
