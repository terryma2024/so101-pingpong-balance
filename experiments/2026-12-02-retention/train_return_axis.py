"""Fit a short ordinary-axis hold on the causal wrist view using both archived and generic release conditions."""

import argparse
import itertools
import json
from functools import partial
from pathlib import Path

import numpy as np
from check_return_corridors import active_init
from fit_rest_return import EARLY, MOVING, STEP
from recorded_takeover import init_worker, prepare_takeover
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_entry_stroke import make_cases
from train_moving_return import draws
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_pulse import PulseEnv


def read(p):
    return json.loads(p.read_bytes())


def make_rule(base, axis, duration, dimension="right", low=-1000, high=1000):
    return dict(
        base,
        ordinary_axis_hold={
            "axis": axis,
            "ticks": duration,
            "coordinate": dimension,
            "min_mm": low,
            "max_mm": high,
        },
    )


def setup_cases(prior, domain, seed, stages, models):
    if domain == "legacy":
        return make_cases(models, seed, stages), init_worker
    cfg = read(prior / "corridor-fit.json")
    core, band = cfg["items"][cfg["selected"]]
    f = read(prior / "fold-fit.json")
    cases = []
    for c, _, _, s, d in draws(MOVING, ["opt-6-43"], [EARLY, STEP], seed, stages):
        p = f["physics"].copy()
        p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
        cases.append((dict(c, slip_patch=f["patch"]), p, core, s, d))
    return cases, partial(active_init, prior, core, band)


def hard(seed, n, horizon):
    return [
        c
        for c in ev.cases("dev6", n, horizon, True, release_seed=seed)
        if c["moving"] and c["group"] == "combined"
    ]


def feature(obs):
    if obs[9] > 0 and 0 <= obs[8] <= 0.20:
        return EdgePulseFeedback.projected_position(obs).tolist()
    return [None, None]


def bundle(rows, xy, policies, backend):
    size = len(policies)
    if backend == "generic":
        times = [r["time_s"] for r in rows]
        bad = [r["latched_low"] for r in rows]
        labels = [r["policy"] for r in rows]
    else:
        times = [r[backend]["time_s"] for r in rows]
        bad = [r[backend]["latched_low"] for r in rows]
        labels = [r["cpu"]["policy"] for r in rows]
    assert labels == [k for k, _ in policies] * len(xy)
    return (
        np.array(xy, dtype=float),
        np.reshape(times, (-1, size)),
        np.reshape(bad, (-1, size)),
    )


def train(out, prior, workers):
    out.mkdir(exist_ok=True, parents=True)
    base = read(MOVING / "joint-policy.json")
    variants = [("joint", base)] + [
        (f"{a}-{t}", make_rule(base, a, t))
        for a, t in itertools.product(("roll", "pitch"), (4, 10, 22))
    ]
    groups = []
    for domain, seed, models in [
        ("legacy", 105733, ["opt-6-43", "opt-6-69"]),
        ("corridor", 830291, []),
    ]:
        cases, initialize = setup_cases(
            prior, domain, seed, [0, 1, 2, 3, 4, 5, 0, 3], models
        )
        initialize()
        xy = [
            feature(
                prepare_takeover(
                    (c, p, m, s, d, "fixed", None), condition_deadband=True, horizon=12
                )[2]
            )
            for c, p, m, s, d in cases
        ]
        rows = []
        for start in range(0, len(cases), 8):
            rows.extend(
                paired(
                    cases[start : start + 8],
                    variants,
                    12,
                    workers,
                    initialize=initialize,
                )
            )
        write_rows(out / f"axis-train-{domain}.jsonl.gz", rows)
        for e in ("cpu", "gpu"):
            groups.append(bundle(rows, xy, variants, e))
    env = PulseEnv()
    for seed in (714529, 920123):
        cases = hard(seed, 64, 12)
        xy = [
            feature(
                env.reset(
                    seed=c["seed"],
                    options=dict(
                        c["options"],
                        contact=Contact(*c["contact"]),
                        empty_wrist_directions=base["empty_wrist_directions"],
                    ),
                )[0]
            )
            for c in cases
        ]
        rows = generic(cases, variants, workers)
        write_rows(out / f"axis-train-{seed}.jsonl.gz", rows)
        groups.append(bundle(rows, xy, variants, "generic"))
    best = (0, None, [])
    for i, (label, cfg) in enumerate(variants[1:], 1):
        for dim, low, high in itertools.product(
            (0, 1), (-1000, -12, -5, 0, 7, 14, 22), (0, 7, 14, 22, 32, 1000)
        ):
            if low >= high:
                continue
            gains = []
            unsafe = False
            for obs, t, bad in groups:
                on = (obs[:, dim] >= low) & (obs[:, dim] <= high)
                v = np.where(on, t[:, i], t[:, 0])
                unsafe |= np.any(on & bad[:, i] & ~bad[:, 0])
                gains.append(float(np.mean(v - t[:, 0])))
            # Require benefit in both archived solvers collectively and both generic seed cohorts.
            families = np.array(
                [np.mean(gains[:2]), np.mean(gains[2:4]), gains[4], gains[5]]
            )
            value = float(
                np.mean(families) + 0.8 * families.min() + 0.3 * min(gains[:4])
            )
            if not unsafe and value > best[0]:
                rule = cfg["ordinary_axis_hold"]
                candidate = make_rule(
                    base, rule["axis"], rule["ticks"], ("right", "tip")[dim], low, high
                )
                best = (value, candidate, gains)
    selected = best[1] or base
    save(
        out / "axis-fit.json",
        {
            "fit_score": best[0],
            "cell_gains_s": best[2],
            "rule": selected.get("ordinary_axis_hold"),
        },
    )
    save(out / "axis-policy.json", selected)


def check(out, prior, workers):
    base = read(MOVING / "joint-policy.json")
    policy = read(out / "axis-policy.json")
    policies = [("joint", base), ("axis", policy)]
    for domain, seed, models, horizon in [
        ("legacy", 677149, ["opt-4-84", "opt-5-9"], 300),
        ("corridor", 432961, [], 300),
    ]:
        cases, initialize = setup_cases(
            prior, domain, seed, [0, 1, 2, 3, 4, 5, 1, 4], models
        )
        save(out / f"axis-held-{domain}.json", {"seed": seed, "cases": spec(cases)})
        write_rows(
            out / f"axis-held-{domain}.jsonl.gz",
            paired(cases, policies, horizon, workers, initialize=initialize),
        )
    for label, seed in [("dev", None), ("fresh", 574711)]:
        write_rows(
            out / f"axis-{label}.jsonl.gz",
            generic(hard(seed, 72, 60), policies, workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else train)(a.out, a.prior, a.workers)
