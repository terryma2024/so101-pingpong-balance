"""Train wrist preparation from observable posture, against high historical and broad hard releases."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from historical_releases import launches
from preposition_pitch_fit import traces
from qualify_wrists import step
from settled_roll_study import write_rows
from train_camera_feedback import PARENT, STUDY, save

from sim import eval_retention as ev
from sim.retention_level import choose_level

PRIOR = STUDY / "evaluation/wrist-policy/rolling-paths6"
EDGE = PRIOR / "cross-backend-policy.json"
SEEDS = (631073, 801247, 459571)


def init():
    ev.init_worker([("edge", EDGE), ("gain3", PARENT)], True)


def pitch_evidence(motor):
    result = []
    for n, seq, t, g, y in traces():
        pos = plateau = float(y[0])
        pred = [pos]
        for j in range(1, len(t)):
            pos, plateau = step(pos, plateau, g[j], t[j] - t[j - 1], motor[:, 1])
            pred.append(float(pos))
        for level, indices in itertools.groupby(range(len(g)), key=lambda j: int(g[j])):
            ix = list(indices)
            if 2314 <= level <= 2354 and len(ix) >= 3:
                result.append(
                    {
                        "name": n,
                        "sequence": seq,
                        "target": level,
                        "span_s": float(t[ix[-1]] - t[ix[0]]),
                        "start": int(y[ix[0]]),
                        "end": int(y[ix[-1]]),
                        "pred_end": pred[ix[-1]],
                    }
                )
    return result


def measured_models():
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        rows = json.load(f)["candidates"]
    return {
        r["id"]: r["physics"]
        for r in rows
        if r.get("fixed_pass") and all(r["fixed_pass"].values())
    }


def archive():
    cases = {
        c["recording"]: c["options"]
        for c in launches()
        if c["within_controller_window"]
    }
    other = json.loads((PRIOR / "independent-release.json").read_bytes())
    a = other["control_start"]
    cases["static-right-onset"] = {
        "start_counts": a["initial"],
        "hold_counts": a["goal"],
        "joints_deg": a["q"],
        "start_mm": other["physics_record"]["pos"],
        "velocity_mm_s": a["velocity"],
    }
    return cases


def make_case(n, o, p, m, seed, spin, delay, horizon, velocity=None):
    q = np.array(o["joints_deg"])
    dq = q - ev.ENV.ref_pose
    opts = dict(
        o,
        group="nominal",
        shape=p[6:9],
        grade_deg=(ev.ENV.base_grade + [dq[4], -sum(dq[1:4])] + p[4:6]).tolist(),
        center_offset_m=p[9],
        pitch_delay_ticks=delay,
        spin_ratio=spin,
        horizon=horizon,
    )
    if velocity is not None:
        opts["velocity_mm_s"] = velocity
    return {
        "id": f"{n}-{m}-{seed}",
        "seed": seed,
        "group": "nominal",
        "moving": any(opts["velocity_mm_s"]),
        "family": m,
        "contact": p[:4],
        "options": opts,
        "source": n,
    }


def recipes(seed):
    rng = np.random.default_rng(seed)
    population = [
        [1, 0, 0, 0, -25, 0.1],
        [1, -3, -2, 0, -30, 0.05],
        [0, 0, -6, 2, -27, 0.1],
    ]
    for _ in range(48):
        population.append(
            [
                float(rng.choice([0, 0.5, 1, 1.5])),
                int(rng.integers(-8, 9)),
                int(rng.integers(-8, 4)),
                int(rng.choice([-7, 0, 6])),
                int(rng.choice([-34, -25, -12, 0])),
                float(rng.choice([0.03, 0.12, 0.4])),
            ]
        )
    return population


def action(c, level):
    opt = c["options"]
    q = opt["joints_deg"]
    dq = q - ev.ENV.ref_pose
    return choose_level(
        ev.ENV.base_grade + [dq[4], -sum(dq[1:4])],
        opt["start_counts"],
        opt.get("hold_counts", [2093, 2319]),
        ev.ENV.motor,
        level,
    )


def run(task):
    c, options, label = task
    opts = dict(c["options"], **options)
    try:
        row = ev.run_one((dict(c, options=opts), label))
    except ValueError as exc:
        if str(exc) not in (
            "pre-release wrist protection: encoder",
            "pre-release wrist protection: tracking",
        ):
            raise
        return {
            "id": c["id"],
            "policy": label,
            "time_s": 0.0,
            "admitted": False,
            "censored": False,
            "latched_low": False,
            "reason": str(exc),
        }
    prepared = ev.ENV.preparation or {
        "initial": ev.ENV.start.tolist(),
        "encoder": ev.ENV.start.tolist(),
        "ticks": 0,
    }
    return dict(row, admitted=True, preparation=prepared)


def reference(c):
    # The existing empty lift is translated only at high starts to stay in range.
    return {
        "empty_wrist_directions": [0, -1],
        "align_high_empty_pitch": c["options"]["start_counts"][1] >= 2351,
    }


def main(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    init()
    save(out / "empty-pitch.json", pitch_evidence(ev.ENV.motor))
    models = measured_models()
    fits = json.loads((PRIOR / "refined/fit.json").read_bytes())["selected"]
    archive_cases = archive()
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            cases = []
            for c in ev.cases("dev6", 30, 7, True, release_seed=seed):
                if c["group"] == "combined" and c["moving"]:
                    cases.append(dict(c, source="hard"))
            right = np.array(archive_cases["center-brake-push"]["velocity_mm_s"])
            for j in range(18):
                n = (
                    "center-brake-release",
                    "center-brake-push",
                    "nov30-brake-release",
                )[j % 3]
                theta = rng.uniform(-np.pi, np.pi)
                v = (
                    np.linalg.norm(right) * np.array([np.cos(theta), np.sin(theta)])
                    if j % 4 != 0
                    else np.zeros(2)
                )
                m = fits[j % len(fits)]
                cases.append(
                    make_case(
                        n,
                        archive_cases[n],
                        models[m],
                        m,
                        seed + j,
                        float(rng.uniform()),
                        int(rng.integers(3)),
                        7.0,
                        v.tolist(),
                    )
                )
            policy = recipes(seed)
            choices = [[reference(c), *(action(c, x) for x in policy)] for c in cases]
            jobs = []
            keys = {}
            for c, items in zip(cases, choices, strict=True):
                for item in items:
                    k = (c["id"], json.dumps(item, sort_keys=True))
                    if k not in keys:
                        keys[k] = len(jobs)
                        jobs.append((c, item, "edge"))
            rows = list(pool.map(run, jobs, chunksize=3))
            scores = []
            for j in range(len(policy) + 1):
                sub = [
                    rows[keys[(c["id"], json.dumps(it[j], sort_keys=True))]]
                    for c, it in zip(cases, choices, strict=True)
                ]
                hard = np.mean([r["time_s"] for r in sub[:30]])
                high = np.mean([r["time_s"] for r in sub[30:]])
                scores.append(
                    [
                        sum(not r["admitted"] for r in sub),
                        sum(r["latched_low"] for r in sub),
                        -float((hard + high) / 2),
                        -float(min(hard, high)),
                    ]
                )
            best = min(range(len(scores)), key=scores.__getitem__)
            cfg = json.loads(EDGE.read_bytes())
            if best:
                cfg["empty_level_policy"] = policy[best - 1]
            save(out / f"level-{seed}.json", cfg)
            save(
                out / f"training-{seed}.json",
                {
                    "seed": seed,
                    "cases": cases,
                    "candidates": [None, *policy],
                    "scores": scores,
                    "selected": best,
                    "unique_rollouts": len(rows),
                },
            )
            write_rows(
                out / f"times-{seed}.jsonl.gz",
                [dict(row, recipe=job[1]) for row, job in zip(rows, jobs, strict=True)],
            )
            print(seed, len(rows), best, scores[0], scores[best], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    main(args.out, args.workers)
