"""Test the inferred outer surface on archived releases, optical entry states and two-axis controls."""

import argparse
import json
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
import recorded_takeover
from check_excursion_lobe import LIFTED, archive_rows
from check_outline_rim import RimEnv
from fit_deceleration_surface import height, smooth
from fit_rest_return import EARLY, MOVING, PRIOR, STEP, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_moving_return import draws


def init(coef):
    recorded_takeover.init_worker()
    still.ENV = RimEnv(0, None, right_surface=partial(height, coef=coef))
    recorded_takeover.ENV = still.ENV


def read(p):
    return json.loads(p.read_bytes())


def shoot(tracks, core, patch):
    jobs = []
    for n, (c, r) in tracks.items():
        mt, enc = replay.registers(n)
        for cut in (1.3, 1.6, 1.9):
            cfg = dict(c, receipt_s=cut)
            times = np.array(r["times"]) + r["start_s"]
            xy = np.array(r["xy"])
            for mode in ("prefix", "centered"):
                use = (
                    times <= cut - 0.04
                    if mode == "prefix"
                    else np.ones(len(times), bool)
                )
                if mode == "prefix":
                    j = np.flatnonzero(use)[-4:]
                    vel, pos = np.polyfit(times[j] - cut, xy[j], 1)
                else:
                    pos, vel = smooth(times, xy, cut, 0.26)
                cfg = dict(cfg, position=pos.tolist())
                ref = replay.reference(MOVING, n, cfg)
                current = np.array([np.interp(cut, mt, v) for v in enc.T])
                q = np.array(r["q"])
                q[[4, 3]] += (current - r["initial"]) * 360 / 4095
                ref.update(
                    q=q.tolist(),
                    v=vel.tolist(),
                    initial=current.tolist(),
                    observed_grade_delta=r["observed_grade_delta"],
                    start_s=cut,
                    slip_patch=patch,
                )
                # These optical shots begin after both encoders have settled.
                before = enc[(mt >= cut - 0.12) & (mt <= cut + 0.1)]
                if np.ptp(before, axis=0).max() > 0:
                    raise ValueError("moving wrist at optical restart")
                for spin in (0.0, 0.65, 1.0):
                    jobs.append((dict(cfg, mode=mode), core, n, spin, ref))
    return jobs


def main(out, workers, controls):
    rest = MOVING.parent / "rest-roll6"
    tracks = records()
    old = read(PRIOR / "observed-grade-fit.json")["models"]
    exc = read(rest / "excursion-fit.json")
    prefix = read(out / "entry-core-fit.json")
    infer = read(out / "inferred-slope.json")
    brake = read(out / "outer-brake-fit.json")
    scale, idx = brake["selected"].split("/")
    patch = brake["patches"][int(idx)]
    coef = np.array(infer["models"][brake["outer"]]) * float(scale)
    regimes = {
        "historical": old["opt-6-43"],
        "excursion": exc["models"][exc["selected"]],
        "prefix": prefix["models"][prefix["selected"]],
        "cpu-prefix": prefix["models"][str(prefix["generations"][-1][0])],
    }
    # Preserve a control under identical reduced geometry with zero slope and unchanged rolling resistance.
    settings = [("flat", "excursion", np.zeros(5), None)] + [
        (k, k, coef, patch) for k in regimes
    ]
    rows = []
    gates = {}
    arch_rows = []
    optical = []
    for label, k, terrain, spot in settings:
        core = regimes[k]
        init(terrain)
        arch = read(PRIOR / "observed-grade-records.json")
        spin = read(rest / "ink-audit.json")[LIFTED]["all_pairs_omega_local"]
        gates[label], a = archive_rows(
            {n: dict(r, slip_patch=spot) for n, r in arch.items()}, core, spin
        )
        arch_rows.extend(dict(r, setting=label) for r in a)
        jj = [(c, core, label, 0, dict(r, slip_patch=spot)) for c, r in tracks.values()]
        g = replay.gpu(jj, prepare)
        for j, b in zip(jj, g, strict=True):
            a = replay.cpu(j, prepare)
            for v in (a, b):
                v["segments"] = metrics(v, j[-1])
            rows.append({"setting": label, "name": j[0]["name"], "cpu": a, "gpu": b})
        jj = shoot(tracks, core, spot)
        g = replay.gpu(jj, prepare)
        for j, b in zip(jj, g, strict=True):
            a = replay.cpu(j, prepare)
            c = j[0]
            optical.append(
                {
                    "setting": label,
                    "name": c["name"],
                    "time": c["receipt_s"],
                    "mode": c["mode"],
                    "spin": j[3],
                    "position": c["position"],
                    "v": j[-1]["v"],
                    "cpu": a,
                    "gpu": b,
                }
            )
    save(out / "entry-archive.json", gates)
    write_rows(out / "entry-archive-paths.jsonl.gz", arch_rows)
    write_rows(out / "entry-transfer.jsonl.gz", rows)
    write_rows(out / "optical-restart.jsonl.gz", optical)
    if controls:
        base = read(MOVING / "joint-policy.json")
        entry = read(out / "entry-policy.json")
        cases = []
        for c, _, _, s, d in draws(
            MOVING, ["opt-6-43"], [EARLY, STEP], 125173, [0, 1, 2, 3, 4, 5]
        ):
            for k in ("historical", "excursion", "prefix"):
                p = regimes[k].copy()
                p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
                cases.append((dict(c, slip_patch=patch), p, k, s, d))
        rs = paired(
            cases,
            [("fixed", None), ("joint", base), ("entry", entry)],
            60,
            workers,
            initialize=partial(init, coef),
        )
        write_rows(out / "entry-surface-control.jsonl.gz", rs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--controls", action="store_true")
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers, a.controls)
