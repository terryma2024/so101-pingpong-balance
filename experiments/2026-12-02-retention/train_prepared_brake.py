"""Train feedback around the measured prepared reading on the November 28 release."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_empty_level import evaluate
from fit_high_release import task
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import EDGE, archive, init, make_case, measured_models

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.train_retention_pulse import outcome


class AxisControl(EdgePulseFeedback):
    """Ablate loaded command axes while retaining the same empty preparation."""

    def __init__(self, config):
        super().__init__(config)
        self.mask = np.asarray(config.get("axis_mask", [1, 1]))
        if not self.mask[1]:
            self.enabled = False

    def step(self, obs):
        return self.mask * super().step(obs)


def simulate(job):
    c, cfg = job
    e = ev.ENV
    opt = dict(
        c["options"],
        empty_level_policy=cfg["empty_level_policy"],
        step_high_empty_pitch=cfg.get("step_high_empty_pitch", False),
        contact=Contact(*c["contact"]),
    )
    obs, _ = e.reset(seed=c["seed"], options=opt)
    actor = AxisControl(cfg)
    while True:
        a = (0, 0) if e.hold_reason else actor.step(obs)
        obs, _, fall, timeout, _ = e.step(a, start_pulse=e.tick == actor.started)
        if fall or timeout:
            return outcome(e)


def main(out, workers):
    init()
    models = measured_models()
    base = json.loads(EDGE.read_bytes())
    # The release/standby offsets reproduce the best of the 90 ordinary register options
    # on the training onset. Compute actual commands from measured readings at runtime.
    base["empty_level_policy"] = [0, -12, -5, -9, -29, 1]
    rng = np.random.default_rng(304073)
    pop = [base]
    for roll, pitch in itertools.product((0.5, 1, 1.5), (0, 1, 2)):
        pop.append(dict(base, prepared_bias_scale=[roll, pitch]))
    for _ in range(120):
        gains = base["parameters"].copy()
        gains[0] = rng.uniform(1, 8)
        gains[1:4] = [rng.uniform(-0.1, 0.8), rng.uniform(0, 0.8), rng.uniform(0, 1.5)]
        gains[4:6] = rng.uniform(-0.1, 0.4, 2).tolist()
        pop.append(
            dict(
                base,
                parameters=gains,
                prepared_bias_scale=rng.uniform([0.1, -0.5], [2.2, 2.5]).tolist(),
            )
        )
    cases = [
        task(m, models[m], spin, delay, 8, {}, window=4)[0]
        for m, spin, delay in itertools.product((151, 1200), (0, 1), (0, 2))
    ]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        rows = list(
            pool.map(simulate, ((c, cfg) for cfg in pop for c in cases), chunksize=3)
        )
        scores = []
        for i in range(len(pop)):
            sub = rows[i * len(cases) : (i + 1) * len(cases)]
            times = [r["time_s"] for r in sub]
            scores.append(
                [
                    sum(r["latched_low"] for r in sub),
                    -sum(r["censored"] for r in sub),
                    -float(np.mean(times)),
                    -min(times),
                ]
            )
        best = min(range(len(pop)), key=scores.__getitem__)
        save(out / "prepared-brake.json", pop[best])
        save(
            out / "prepared-brake-fit.json",
            {
                "seed": 304073,
                "models": [151, 1200],
                "cases": cases,
                "population": pop,
                "scores": scores,
                "selected": best,
            },
        )
        write_rows(
            out / "prepared-brake-training.jsonl.gz",
            [
                dict(r, policy=i // len(cases), case=cases[i % len(cases)]["id"])
                for i, r in enumerate(rows)
            ],
        )
        print(best, scores[0], scores[best], flush=True)


def transfer(out, workers, policy):
    init()
    models = measured_models()
    jobs = []
    for name, opt in archive().items():
        for m, spin, delay in itertools.product(models, (0, 1), range(3)):
            seed = 550300 + 6 * m + 3 * spin + delay
            c = make_case(name, opt, models[m], m, seed, spin, delay, 60)
            jobs.append((c, {}, "adapted", "adapted"))
    for m, spin, delay, window in itertools.product(
        (1317, 1318), (0, 1), range(3), (2, 3, 4)
    ):
        c = task(m, models[m], spin, delay, 60, {}, window=window)[0]
        for tag, opt in (
            ("empty-fit", {"empty_pitch_fit": [3, 32, 0, 29, 0.4]}),
            ("half-retained", {"empty_pitch_retained": 0.5}),
        ):
            jobs.append((dict(c, source=f"window-{window}"), opt, "adapted", tag))
    jobs.extend(
        (c, {}, "adapted", "generic")
        for c in ev.cases("dev6", 72, 60, True)
        if c["moving"] and c["group"] == "combined"
    )
    with ProcessPoolExecutor(
        workers,
        initializer=ev.init_worker,
        initargs=([("adapted", out / f"{policy}.json")], True),
    ) as pool:
        write_rows(
            out / f"{policy}-transfer.jsonl.gz",
            list(pool.map(evaluate, jobs, chunksize=2)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--transfer", choices=("prepared-brake", "joint-brake"))
    a = p.parse_args()
    if a.transfer:
        transfer(a.out, a.workers, a.transfer)
    else:
        main(a.out, a.workers)
