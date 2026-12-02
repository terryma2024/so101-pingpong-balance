"""Learn a short-horizon wrist policy from paired actions at successive observed release states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_wrist_response import load, tree
from settled_roll_study import write_rows
from train_camera_feedback import STUDY, save
from train_projected_roll import generic
from train_return_axis import hard, read

from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_pulse import PulseEnv
from sim.retention_replan import COMMANDS, VisualReplan

PRIOR = STUDY / "evaluation/wrist-policy/pitch-waypoint6/entry-brake-policy.json"
TRAIN = (482917, 693241, 157897)
VALID = (887849, 267139)
CHECK = (347239, 819031, 638707)
BEATS = tuple(range(4, 32, 4))
TICKS = [4, 4, 32]


def init():
    global env
    env = PulseEnv()


def configure(base, branch):
    return dict(base, visual_replan={"ticks": TICKS, "tree": branch})


class Trial(VisualReplan):
    def __init__(self, start, choice, prefix, length, teacher):
        super().__init__({"ticks": TICKS, "tree": teacher})
        self.at = start
        self.choice = choice
        self.prefix = prefix
        self.length = length
        self.teacher = teacher
        self.reading = None

    def apply(self, tick, obs, ordinary):
        if tick in self.prefix:
            self.tree = {"action": self.prefix[tick]}
        elif self.at <= tick < self.at + self.length:
            self.tree = {"action": self.choice}
        else:
            self.tree = self.teacher
        result = super().apply(tick, obs, ordinary)
        if tick == self.at:
            self.reading = self.last_view
        return result


def branch(case, cfg, at, choice, prefix, length, teacher):
    opt = dict(
        case["options"],
        contact=Contact(*case["contact"]),
        empty_wrist_directions=cfg["empty_wrist_directions"],
    )
    obs, _ = env.reset(seed=case["seed"], options=opt)
    actor = EdgePulseFeedback(cfg)
    trial = actor.visual_replan = Trial(at, choice, prefix, length, teacher)
    target_xy = None
    target_enc = None
    while True:
        tick = env.tick
        action = actor.step(obs) if env.hold_reason is None else (0, 0)
        if tick == at and trial.reading is None:
            return None
        obs, _, term, trunc, _ = env.step(action, start_pulse=actor.started == tick)
        if env.tick == at + length:
            target_xy = env.truth[-1].tolist()
            target_enc = np.rint(env.enc).astype(int).tolist()
        if term or trunc:
            if trial.reading is None:
                return None
            return {
                "view": trial.reading,
                "seconds": min(env.fall_s, env.horizon_s) if term else env.horizon_s,
                "latch": bool(env.latched_low),
                "end_xy": target_xy,
                "end_enc": target_enc,
            }


def collect_state(job):
    case, cfg, at, prefix, length, teacher = job
    first = branch(case, cfg, at, 0, prefix, length, teacher)
    row = {
        "id": case["id"],
        "case_seed": case["seed"],
        "tick": at,
        "prefix": prefix,
        "lookahead": length,
    }
    if first is None:
        return dict(row, view=None)
    runs = [
        first,
        *[
            branch(case, cfg, at, i, prefix, length, teacher)
            for i in range(1, len(COMMANDS))
        ],
    ]
    if any(r is None or r["view"] != first["view"] for r in runs):
        raise ValueError(
            "candidate actions have different causal starting observations"
        )
    return dict(
        row,
        view=first["view"],
        **{k: [r[k] for r in runs] for k in ("seconds", "latch", "end_xy", "end_enc")},
    )


def collect(out, workers, iteration):
    base = read(PRIOR)
    teachers = read(out / "selection-1.json")["chosen"] if iteration == 2 else {}
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for seed in TRAIN:
            teacher = teachers[str(seed)]["tree"] if iteration == 2 else {"action": 0}
            rng = np.random.default_rng(seed + iteration)
            jobs = []
            cases = hard(seed + 1009 * iteration, 84, 6)
            for case in cases:
                for at in BEATS:
                    # Mix reachable states from the incumbent with ordinary exploration.
                    prefix = {}
                    if rng.random() < 0.42:
                        for t in BEATS:
                            if t >= at:
                                break
                            if rng.random() < 0.55:
                                prefix[t] = int(rng.integers(len(COMMANDS)))
                    length = 4 if iteration == 2 else int(rng.choice([4, 8]))
                    jobs.append((case, base, at, prefix, length, teacher))
            rows = list(pool.map(collect_state, jobs, chunksize=1))
            write_rows(out / f"train-{iteration}-{seed}.jsonl.gz", rows)


def fit(out, workers, iteration):
    base = read(PRIOR)
    pol = {"base": base}
    per_seed = {}
    for seed in TRAIN:
        rows = [
            r
            for r in load(out / f"train-{iteration}-{seed}.jsonl.gz")
            if r["view"] is not None
        ]
        x = np.array([r["view"] for r in rows])
        y = np.array([r["seconds"] for r in rows])
        bad = np.array([r["latch"] for r in rows])
        w = np.ones(len(rows))
        per_seed[seed] = ["base"]
        if iteration == 2:
            prev = read(out / "selection-1.json")["chosen"][str(seed)]
            if prev["key"] != "base":
                label = f"prior-{seed}"
                pol[label] = configure(base, prev["tree"])
                per_seed[seed].append(label)
        for depth, leaf, risk in (
            (2, 18, 1),
            (3, 18, 0.7),
            (4, 12, 0.5),
            (4, 24, 1.3),
            (5, 12, 1.2),
        ):
            learned = tree(x, y, bad, w, depth, leaf, risk)
            cfg = configure(base, learned)
            if cfg in [pol[k] for k in per_seed[seed]]:
                continue
            name = f"{seed}-{depth}-{leaf}"
            pol[name] = cfg
            per_seed[seed].append(name)
    save(out / f"policies-{iteration}.json", pol)
    validation = []
    for seed in VALID:
        rr = generic(hard(seed + iteration * 607, 72, 10), list(pol.items()), workers)
        write_rows(out / f"select-{iteration}-{seed}.jsonl.gz", rr)
        validation.append(rr)
    scores = {}
    for k in pol:
        deltas = []
        lows = 0
        for rr in validation:
            ref = [r for r in rr if r["policy"] == "base"]
            row = [r for r in rr if r["policy"] == k]
            deltas.append(
                float(
                    np.mean(
                        [
                            a["time_s"] - b["time_s"]
                            for a, b in zip(row, ref, strict=True)
                        ]
                    )
                )
            )
            lows += sum(r["latched_low"] for r in row)
        scores[k] = {
            "delta": deltas,
            "latches": lows,
            "score": float(np.mean(deltas) + 0.5 * min(deltas)),
        }
    chosen = {}
    for seed, keys in per_seed.items():
        allowed = [k for k in keys if scores[k]["latches"] == 0]
        if not allowed:
            raise ValueError("no latch-free candidate in independent selection")
        k = max(allowed, key=lambda k: scores[k]["score"])
        chosen[seed] = {
            "key": k,
            "tree": pol[k].get("visual_replan", {"tree": {"action": 0}})["tree"],
        }
    save(
        out / f"selection-{iteration}.json",
        {"scores": scores, "chosen": chosen, "per_seed": per_seed},
    )


def main(out, workers, iteration):
    out.mkdir(parents=True, exist_ok=True)
    collect(out, workers, iteration)
    fit(out, workers, iteration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=26)
    p.add_argument("--iteration", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    main(a.out, a.workers, a.iteration)
