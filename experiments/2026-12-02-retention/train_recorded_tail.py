"""Fit when to follow the recorded successful return-register tail across old and inferred surfaces."""

import argparse
import itertools
from functools import partial
from pathlib import Path

import numpy as np
from check_entry_transfer import init, read
from fit_rest_return import DATA, MOVING, STEP
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_entry_stroke import config, inputs, losses, make_cases, score, times
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev


def choices():
    with np.load(DATA / (STEP + ".npz")) as z:
        t = z["host_s"] - z["action_start_host_s"]
        roll = int(np.median(z["goal"][(t > 1.1) & (t < 1.5)]) - z["launch_raw"])
        pitch = min(2354, int(np.median(z["pitch_goal"][(t > 1.1) & (t < 1.5)])))
    strokes = {"joint": None}
    for dr, dp in itertools.product((-6, 0, 6), (-12, 0)):
        strokes[f"{dr}/{dp}"] = [
            0.1,
            0.1,
            0.05,
            12,
            roll + dr,
            pitch + dp,
            24,
            roll,
            pitch,
        ]
    return strokes


def surfaces(out):
    reg = read(out / "outer-brake-fit.json")
    scale, i = reg["selected"].split("/")
    coef = float(scale) * np.array(
        read(out / "inferred-slope.json")["models"][reg["outer"]]
    )
    return coef, reg["patches"][int(i)]


def cases(models, seed, stages, patch):
    return [
        (dict(c, slip_patch=patch), p, k, s, d)
        for c, p, k, s, d in make_cases(models, seed, stages)
    ]


def train(out, workers):
    coef, patch = surfaces(out)
    base = read(MOVING / "joint-policy.json")
    options = choices()
    pol = [(k, config(base, 16, v, v)) for k, v in options.items()]
    bundles = []
    saved = []
    for label, models, terrain, spot in [
        ("legacy", ["opt-6-43", "opt-6-69"], None, None),
        ("outer", ["opt-6-43", "1801"], coef, patch),
    ]:
        cc = cases(models, 351083, [0, 2, 4, 5, 1, 3], spot)
        obs = inputs(cc)
        lead = np.array([c["goal"][0] - c["motor"][0] for c, _, _, _, _ in cc])
        rs = []
        for i in range(0, len(cc), 12):
            kw = {"initialize": partial(init, terrain)} if terrain is not None else {}
            rs.extend(paired(cc[i : i + 12], pol, 18, workers, **kw))
        saved.extend(dict(r, geometry=label) for r in rs)
        bundles.append((cc, obs, lead, times(rs, cc, list(options), True)))
    write_rows(out / "tail-train.jsonl.gz", saved)
    best = (0.0, 16, 3, 0, 0, [])
    for th, gap, i, j in itertools.product(
        (8, 13, 18, 23, 28), (3, 6, 9), range(len(options)), range(len(options))
    ):
        delta = []
        for cc, x, lead, t in bundles:
            lane = np.where(lead < gap, 0, np.where(x < th, i, j))
            delta.extend(
                (losses(t[np.arange(len(cc)), lane], cc) - losses(t[:, 0], cc)).ravel()
            )
        v = score(np.array(delta))
        if v > best[0]:
            best = (v, th, gap, i, j, delta)
    v, th, gap, i, j, d = best
    l, r = [list(options)[s] for s in (i, j)]
    candidate = config(base, th, options[l], options[r])
    if "return_first_strokes" in candidate:
        candidate["return_first_strokes"]["min_lead_counts"] = gap
    save(out / "tail-policy.json", candidate)
    save(
        out / "tail-fit.json",
        {
            "seed": 351083,
            "options": options,
            "chosen": [th, gap, l, r],
            "score": v,
            "improvements": d,
        },
    )
    print("selected", th, gap, l, r, v, flush=True)


def check(out, workers):
    coef, patch = surfaces(out)
    base = read(MOVING / "joint-policy.json")
    tail = read(out / "tail-policy.json")
    hist = cases(["opt-4-84", "opt-5-9"], 899117, [0, 1, 2, 3, 4, 5], None)
    old = paired(hist, [("joint", base), ("tail", tail)], 300, workers)
    save(out / "tail-long-inputs.json", {"seed": 899117, "cases": spec(hist)})
    write_rows(out / "tail-long.jsonl.gz", old)
    fresh = cases(["opt-4-84", "1833"], 132889, [0, 1, 2, 3, 4, 5], patch)
    save(out / "tail-surface-inputs.json", {"seed": 132889, "cases": spec(fresh)})
    new = paired(
        fresh,
        [("joint", base), ("tail", tail)],
        60,
        workers,
        initialize=partial(init, coef),
    )
    write_rows(out / "tail-surface.jsonl.gz", new)
    for label, settings in (("dev6", {}), ("fresh", {"release_seed": 802573})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **settings)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"tail-{label}.jsonl.gz",
            generic(hard, [("joint", base), ("tail", tail)], workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", default=14, type=int)
    a = p.parse_args()
    (check if a.check else train)(a.out, a.workers)
