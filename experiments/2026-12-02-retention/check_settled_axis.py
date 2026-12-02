"""Test whether a register-qualified ordinary pitch hold preserves the joint policy on a moving wrist."""

import argparse
import gzip
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

from check_return_momentum import active_init, handoff_cases
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import gpu_rollouts, paired
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read

from sim import eval_retention as ev
from sim.train_retention_pulse import finish_batch, outcome


def main(out, prior, workers):
    base = read(MOVING / "joint-policy.json")
    axis = read(out / "axis-policy.json")
    cfg = dict(
        axis,
        ordinary_axis_hold=dict(axis["ordinary_axis_hold"], settled_roll_only=True),
    )
    save(out / "settled-axis-policy.json", cfg)
    policies = [("joint", base), ("settled", cfg)]
    # Stages between the prior three handoff times; independent motor and camera jitter.
    _, cases, _ = handoff_cases(out, prior, 328793, [1, 3, 4])
    save(out / "settled-axis-inputs.json", {"seed": 328793, "cases": spec(cases)})
    write_rows(
        out / "settled-axis-handoff.jsonl.gz",
        paired(
            cases, policies, 60, workers, initialize=partial(active_init, out, prior)
        ),
    )
    for tag, seed in (("dev", None), ("new", 391807), ("new2", 152293)):
        write_rows(
            out / f"settled-axis-{tag}.jsonl.gz",
            generic(hard(seed, 72, 60), policies, workers),
        )


def transfer(out, prior, workers):
    base = read(MOVING / "joint-policy.json")
    axis = read(out / "axis-policy.json")
    settled = read(out / "settled-axis-policy.json")
    _, cases, _ = handoff_cases(out, prior, 470399, [0, 2, 5])
    with gzip.open(out / "handoff-60.jsonl.gz", "rt") as fin:
        original = list(map(json.loads, fin))
    changed = []
    for i, case in enumerate(cases):
        _, j, a = original[3 * i : 3 * i + 3]
        if any(
            j[e][flag] != a[e][flag]
            for e, flag in (("cpu", "held"), ("gpu", "censored"))
        ):
            changed.append(case)
    if changed:
        result = paired(
            changed,
            [("joint", base), ("axis", axis), ("settled", settled)],
            60,
            workers,
            initialize=partial(active_init, out, prior),
        )
        write_rows(out / "settled-axis-recheck.jsonl.gz", result)
    other = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["group"] == "combined" and c["moving"])
    ]
    write_rows(
        out / "settled-axis-other.jsonl.gz",
        generic(other, [("settled", settled)], workers),
    )


def same_batch(out, prior, workers):
    _, cases, _ = handoff_cases(out, prior, 470399, [0, 2, 5])
    base = read(MOVING / "joint-policy.json")
    settled = read(out / "settled-axis-policy.json")
    # Match the world order and batch size in handoff-60, keeping fixed and joint as controls.
    result = paired(
        cases,
        [("fixed", None), ("joint", base), ("settled", settled)],
        60,
        workers,
        initialize=partial(active_init, out, prior),
    )
    write_rows(out / "settled-axis-same-batch.jsonl.gz", result)


def check_slots(out, prior, workers):
    _, cases, _ = handoff_cases(out, prior, 470399, [0, 2, 5])
    base = read(MOVING / "joint-policy.json")
    cfg = read(out / "settled-axis-policy.json")
    results = []
    for label, policies in (
        ("replicas", [("fixed", None), ("joint", base), ("joint-copy", base)]),
        ("swapped", [("fixed", None), ("settled", cfg), ("joint", base)]),
    ):
        worlds, _ = gpu_rollouts(cases, policies, 60, partial(active_init, out, prior))
        for i, w in enumerate(worlds):
            case, slot = divmod(i, len(policies))
            results.append(
                {
                    "batch": label,
                    "case": case,
                    "slot": slot,
                    "policy": policies[slot][0],
                    **outcome(w),
                }
            )
    write_rows(out / "settled-axis-gpu-slots.jsonl.gz", results)


def shadow_actions(out, prior, workers):
    _, cases, _ = handoff_cases(out, prior, 470399, [0, 2, 5])
    base = read(MOVING / "joint-policy.json")
    cfg = read(out / "settled-axis-policy.json")
    policies = [("fixed", None), ("joint", base), ("settled", cfg)]
    records = []

    class ComparedActor:
        def __init__(self, actor, case, slot):
            self.actor = actor
            self.other = deepcopy(actor)
            self.other.axis_hold = cfg["ordinary_axis_hold"] if slot == 1 else None
            self.trace = {
                "case": case,
                "slot": slot,
                "writes_differ": 0,
                "observations": 0,
                "first": None,
            }
            records.append(self.trace)

        @property
        def started(self):
            return self.actor.started

        def step(self, obs):
            if self.trace["first"] is None:
                self.trace["first"] = obs[:10].tolist()
            action = self.actor.step(obs)
            alternate = self.other.step(obs)
            self.trace["observations"] += 1
            self.trace["writes_differ"] += int(
                any(action != alternate) or self.started != self.other.started
            )
            return action

    def collect(batch, actors):
        wrapped = [
            ComparedActor(a, i // 3, i % 3) if i % 3 else a
            for i, a in enumerate(actors)
        ]
        finish_batch(batch, wrapped)
        for t in records:
            t.update(outcome(batch.worlds[t["case"] * 3 + t["slot"]]))

    gpu_rollouts(
        cases, policies, 60, partial(active_init, out, prior), run_batch=collect
    )
    save(out / "settled-axis-shadow.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--same-batch", action="store_true")
    p.add_argument("--slots", action="store_true")
    p.add_argument("--shadow", action="store_true")
    a = p.parse_args()
    if a.shadow:
        shadow_actions(a.out, a.prior, a.workers)
    elif a.slots:
        check_slots(a.out, a.prior, a.workers)
    elif a.same_batch:
        same_batch(a.out, a.prior, a.workers)
    elif a.transfer:
        transfer(a.out, a.prior, a.workers)
    else:
        main(a.out, a.prior, a.workers)
