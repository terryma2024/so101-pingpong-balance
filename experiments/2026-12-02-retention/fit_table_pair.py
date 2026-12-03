"""Fit one interior relief to the two ruler-surveyed table poses and verify the drop times."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_right_low_motion import fit_launch_velocity, predict
from check_surveyed_transfer import recordings
from fit_tip_path_direction import directions
from refine_tip_departures import FIT, RESERVE, shape, vector
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_surface import GRID, HALF, surface_height


def scene(rec, index, name, geometry, mu, spin, v, horizon):
    opt = dict(
        group="warp",
        joints_deg=rec["joints"],
        start_counts=rec["start"],
        hold_counts=rec["hold"],
        settled_hold=True,
        profile=rec.get("profile"),
        grade_deg=rec["grade"],
        start_mm=rec["xy"][0],
        shape=[0, 0, 0],
        spin_ratio=spin,
        horizon=horizon,
        velocity_mm_s=list(v),
        pitch_delay_ticks=2,
        **geometry,
    )
    return {
        "id": f"table/{index}/{name}/{mu}/{spin}",
        "options": opt,
        "seed": rec["release_seed"] if "release_seed" in rec else 681457 + index,
        "contact": [mu, 0.00020, 0.00035],
        "group": "warp",
        "family": 0,
        "moving": True,
    }


def forecast(job):
    rec, index, name, geometry, mu, spin = job
    c = scene(rec, index, name, geometry, mu, spin, (0, 0), 3)
    opt = dict(c["options"], contact=Contact(*c["contact"]))
    t, xy = np.array(rec["time"]), np.array(rec["xy"])
    v = fit_launch_velocity(ev.ENV, opt, t, xy, 3)
    c["options"]["velocity_mm_s"] = v.tolist()
    error = None
    try:
        path = predict(ev.ENV, opt, v, t)
    except RuntimeError as exc:
        if str(exc) != "ball fell within forecast window":
            raise
        path = None
    else:
        residual = (path[2:] - path[2]) - (xy[2:] - xy[2])
        e = np.sum(residual**2, axis=1)
        error = float(np.sqrt(np.diff(t[2:]) @ ((e[1:] + e[:-1]) / 2) / (t[-1] - t[2])))
    r = evaluate((c, {}, "fixed", "passive"))
    return {
        "key": name,
        "index": index,
        "mu": mu,
        "spin": spin,
        "v": v.tolist(),
        "path": None if path is None else path.tolist(),
        "rmse": error,
        "fall": r["time_s"],
        "window": rec["side_loss_s"],
    }


def rank(rows, margin):
    if any(r["rmse"] is None for r in rows):
        return (1e6, 1e6)
    excursions = [
        max(0, r["window"][0] + margin - r["fall"], r["fall"] - r["window"][1] + margin)
        for r in rows
    ]
    errors = [
        np.mean([r["rmse"] for r in rows if r["index"] == i])
        for i in dict.fromkeys(r["index"] for r in rows)
    ]
    return (max(excursions), max(errors) + 0.25 * sum(errors))


def optical_record(rec, obs, camera):
    start = obs["t"][0]
    return dict(
        rec,
        time=(np.array(obs["t"]) - start).tolist(),
        xy=obs["fits"][camera]["xy"],
        side_loss_s=(np.array(rec["side_loss_s"]) - start).tolist(),
    )


def main(out, workers, side=False, joint=False):
    out.mkdir(exist_ok=True, parents=True)
    recs = recordings()
    prefix = "joint-table" if joint else ("side-table" if side else "table")
    if side or joint:
        original = recs
        optical = read(out / "side-paths.json")
        recs = [
            optical_record(c, optical[f"table-{i}"], "400/0")
            for i, c in enumerate(recs)
        ]
    if joint:
        recs = [
            dict(r, release_seed=681457 + i)
            for i, records in enumerate(zip(original, recs, strict=True))
            for r in records
        ]
    save(
        out
        / (
            "joint-recordings.json"
            if joint
            else ("side-recordings.json" if side else "recordings.json")
        ),
        recs,
    )
    rng = np.random.default_rng(240169)
    ds = directions()
    x, y = np.meshgrid(*[np.linspace(-HALF, HALF, GRID)] * 2)
    bank = {"plane": {}}
    if side or joint:
        bank.update(
            {"prior-" + k: v for k, v in read(out / "table-frozen.json").items()}
        )
    if joint:
        bank.update(
            {"prior-" + k: v for k, v in read(out / "side-table-frozen.json").items()}
        )
    rows = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:

        def run(keys, pairs):
            return list(
                pool.map(
                    forecast,
                    [
                        (rec, i, k, bank[k], mu, spin)
                        for k in keys
                        for i, rec in enumerate(recs)
                        for mu, spin in pairs
                    ],
                    chunksize=2,
                )
            )

        rows.extend(run(list(bank), FIT))
        for gen in range(3):
            roots = sorted(
                bank, key=lambda k: rank([r for r in rows if r["key"] == k], 0.03)
            )[:12]
            keys = []
            while len(keys) < 96:
                a, b = [vector(bank[k]) for k in rng.choice(roots, 2)]
                f = rng.uniform(0, 1)
                p = (
                    f * a
                    + (1 - f) * b
                    + rng.normal(size=len(ds))
                    @ ds
                    * rng.uniform(0.25, 4)
                    / (1 + 0.4 * gen)
                )
                h = surface_height(x, y, 0, 0, 0, p[0], p[1:3], p[3:])
                if np.max(abs(h)) > 0.002:
                    continue
                k = (
                    "j" if joint else ("s" if side else "t")
                ) + f"{gen}-{len(keys):03d}"
                bank[k] = shape(p)
                keys.append(k)
            rows.extend(run(keys, FIT))
        write_rows(out / f"{prefix}-search.jsonl.gz", rows)
        ranks = {k: rank([r for r in rows if r["key"] == k], 0.03) for k in bank}
        shortlist = sorted(bank, key=ranks.get)[:8]
        save(out / f"{prefix}-frozen.json", {k: bank[k] for k in shortlist})
        verify = [r for r in rows if r["key"] in shortlist] + run(shortlist, RESERVE)
        work = [
            (
                scene(
                    recs[r["index"]],
                    r["index"],
                    r["key"],
                    bank[r["key"]],
                    r["mu"],
                    r["spin"],
                    r["v"],
                    3,
                ),
                {},
                "fixed",
                "passive",
            )
            for r in verify
        ]
        cpu = list(pool.map(evaluate, work, chunksize=2))
    paired = [None] * len(work)
    for is_plane in (True, False):
        indices = [i for i, r in enumerate(verify) if (r["key"] == "plane") == is_plane]
        if indices:
            batch = gpu_checks(
                [work[i] for i in indices],
                [cpu[i] for i in indices],
                None,
                batch_size=32,
            )
            for i, r in zip(indices, batch, strict=True):
                paired[i] = r
    checked = []
    for r, s in zip(verify, paired, strict=True):
        assert abs(s["time_s"] - r["fall"]) < 1e-9
        lo, hi = r["window"]
        checked.append(
            dict(
                r,
                gpu_s=s["gpu"]["time_s"],
                in_window=all(lo <= v <= hi for v in (r["fall"], s["gpu"]["time_s"])),
            )
        )
    write_rows(out / f"{prefix}-verified.jsonl.gz", checked)
    print(
        {k: sum(r["in_window"] for r in checked if r["key"] == k) for k in shortlist},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--side", action="store_true")
    mode.add_argument("--joint", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.side, a.joint)
