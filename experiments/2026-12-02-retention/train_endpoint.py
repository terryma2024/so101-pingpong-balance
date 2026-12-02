"""Fit a causal roll choice to paired survival returns after four common 30 Hz ticks."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from roll_authority_policy import GAINS, ROOT, roll_path

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_pulse import LaunchPulseController, PulseEnv

DECISION = 4
OPTIONS = [
    None,
    *(
        (d, threshold, duration)
        for d in (1, -1)
        for threshold in (9, 10, 11)
        for duration in (10, 28)
    ),
]


class Choice(LaunchPulseController):
    options = OPTIONS

    def __init__(self, option=None, tree=None):
        super().__init__(GAINS)
        self.option = option
        self.tree = tree
        self.path = None
        self.goals = []
        self.positions = []
        self.features = None

    def select(self, obs):
        self.features = np.r_[
            obs[:12],
            (obs[:2] - self.positions[0]) * 40,
            (obs[:2] - self.positions[2]) * 40,
        ].tolist()
        if self.tree is not None:
            node = self.tree
            while "action" not in node:
                node = (
                    node["left"]
                    if self.features[node["feature"]] <= node["threshold"]
                    else node["right"]
                )
            self.option = self.options[node["action"]]

    def step(self, obs):
        tick = self.tick
        action = super().step(obs)
        if tick > DECISION and self.path is None:
            return action
        start = round(2089 + 3 * obs[10])
        goal = start + round(32 * obs[6])
        if tick <= DECISION:
            self.goals.append(goal)
            self.positions.append(obs[:2].copy())
        if tick == DECISION:
            self.select(obs)
            if self.option:
                direction, threshold, _ = self.option
                plateau = start
                for g in self.goals:
                    if g - plateau >= threshold:
                        plateau = g - 5
                    elif g - plateau <= -threshold:
                        plateau = g + 7
                self.path = roll_path(goal, plateau, threshold, threshold, direction)
        if self.path is not None and tick - DECISION < self.option[2]:
            target = (
                self.path[min(tick - DECISION, len(self.path) - 1)]
                if self.path
                else goal
            )
            action[0] = np.clip(target - goal, -2, 2) / 2
        return action


class TimedChoice(Choice):
    """Start on an odd register step, then choose how/when to brake from the camera."""

    options = (
        None,
        *((hold, earliest) for hold in (8, 16, 30) for earliest in (4, 5, 8, 12)),
    )

    def step(self, obs):
        tick = self.tick
        if tick <= DECISION:
            self.positions.append(obs[:2].copy())
        if tick == DECISION:
            self.select(obs)
        start = np.rint(np.array([2089, 2344]) + 3 * obs[10:12])
        goal = start + np.rint(32 * obs[6:8])
        minimum = DECISION if self.option is None or tick < DECISION else self.option[1]
        original = self.p[2]
        self.p[2] = max(original, minimum / 30)
        action = LaunchPulseController.step(self, obs)
        self.p[2] = original
        if tick < DECISION:
            action[0] = 0.5 if tick == 0 else 1.0
        elif self.option:
            duration, _ = self.option
            if tick < duration:
                action[0] = np.clip(2106 - goal[0], -2, 2) / 2
            if self.started is None and tick == minimum and goal[1] == 2315:
                pos, vel = obs[:2] * 40, obs[2:4] * 80
                future = pos + (0.36 + obs[8]) * vel
                if (
                    max(np.linalg.norm(pos), np.linalg.norm(future)) < 27
                    and abs(2336 - start[1]) <= 10
                ):
                    self.started = tick
            if self.started is not None and tick < duration + 6:
                action[1] = np.clip(2314 - goal[1], -2, 2) / 2
        return action


def collect(seed, per_cell, out, horizon, actor_type, ruler_family=False):
    options = actor_type.options
    from sim.retention_mjwarp import WarpRelease
    from sim.train_retention_pulse import finish_batch, outcome

    env = PulseEnv()
    releases = list(cases("dev5", per_cell, horizon, True, release_seed=seed))
    if ruler_family:
        # An independent set of right-low releases overrepresents the pose at issue.
        # Keep all ordinary releases, and pair the extra topographies by release seed.
        extra = cases("dev5", per_cell * 2, horizon, True, release_seed=seed + 100000)
        for case in extra:
            opt = case["options"]
            if case["group"] != "combined" or opt.get("profile") != "right-low":
                continue
            env.reset(
                seed=case["seed"], options=dict(opt, contact=Contact(*case["contact"]))
            )
            grade = env.grade.tolist()
            for factor, chord in ((1.0, 0.0), (0.5, 0.0), (0.5, 1.0)):
                modified = dict(
                    opt,
                    grade_deg=grade,
                    profile_scale=opt["profile_scale"] * factor,
                    chord_fraction=chord,
                )
                releases.append(dict(case, options=modified, relief_factor=factor))
    with out.open("x") as stream:
        for offset in range(0, len(releases), 8):
            groups = {}
            for c in releases[offset : offset + 8]:
                env.reset(
                    seed=c["seed"],
                    options=dict(c["options"], contact=Contact(*c["contact"])),
                )
                source = copy(env)
                source.m, source.d = copy(env.m), copy(env.d)
                groups.setdefault(frozenset(source.support_ids), []).append((c, source))
            for group in groups.values():
                batch = WarpRelease(
                    group[0][1], len(options), [src for _, src in group[1:]]
                )
                policies = [actor_type(o) for _ in group for o in options]
                finish_batch(batch, policies)
                for i, (case, _) in enumerate(group):
                    j = i * len(options)
                    worlds = batch.worlds[j : j + len(options)]
                    features = policies[j].features
                    returns = [outcome(w)["time_s"] for w in worlds]
                    locks = [bool(w.latched_low) for w in worlds]
                    backend = "mjwarp"
                    if any(
                        p.features != features for p in policies[j : j + len(options)]
                    ):
                        # Recompute the entire matched release on CPU if GPU lanes
                        # disagree before any controller takes a different branch.
                        actors = [actor_type(option) for option in options]
                        records = [run(env, case, a) for a in actors]
                        features = actors[0].features
                        if any(a.features != features for a in actors):
                            raise RuntimeError("CPU prefix is not deterministic")
                        returns = [r["time_s"] for r in records]
                        locks = [r["latched_low"] for r in records]
                        backend = "cpu-matched"
                    print(
                        json.dumps(
                            {
                                "seed": case["seed"],
                                "group": case["group"],
                                "moving": case["moving"],
                                "features": features,
                                "seconds": returns,
                                "locked": locks,
                                "backend": backend,
                                "relief_factor": case.get("relief_factor"),
                                "chord": case["options"].get("chord_fraction", 0.0),
                            },
                            allow_nan=False,
                        ),
                        file=stream,
                        flush=True,
                    )
    env.close()


def init(tree, actor_type):
    global env, fitted, controller_type
    env, fitted, controller_type = PulseEnv(), tree, actor_type


def replay(case):
    actor = controller_type(tree=fitted)
    return run(env, case, actor)


def run(env, case, actor, *, prepare=None):
    obs, _ = env.reset(
        seed=case["seed"],
        options=dict(case["options"], contact=Contact(*case["contact"])),
    )
    if prepare is not None:
        prepare(env)
        obs = env.obs()
    while True:
        action = (0, 0) if env.hold_reason else actor.step(obs)
        obs, _, fall, timeout, _ = env.step(
            action, start_pulse=actor.started == env.tick
        )
        if fall or timeout:
            return {
                "id": case["id"],
                "time_s": env.fall_s if fall else env.horizon_s,
                "latched_low": bool(env.latched_low),
                "action": actor.options.index(actor.option),
            }


def validate(actor_type, tree, manifest, output):
    with (
        output.open("x") as f,
        ProcessPoolExecutor(16, initializer=init, initargs=(tree, actor_type)) as pool,
    ):
        for row in pool.map(replay, manifest, chunksize=2):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "launch-pulse-policy/dev.manifest.json.gz",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-cell", type=int, default=54)
    p.add_argument("--timed", action="store_true")
    p.add_argument("--ruler-family", action="store_true")
    args = p.parse_args()
    cases_dev = json.loads(gzip.decompress(args.manifest.read_bytes()))["cases"]
    if args.checkpoint:
        model = json.loads(args.checkpoint.read_text())
        actors = {cls.__name__: cls for cls in (Choice, TimedChoice)}
        actor_type = actors[model.get("actor", "Choice")]
        if (
            json.loads(json.dumps(actor_type.options)) != model["options"]
            or model["decision"] != DECISION
        ):
            p.error("checkpoint does not match the requested controller")
        validate(actor_type, model["tree"], cases_dev, args.out)
        raise SystemExit(0)
    actor_type = TimedChoice if args.timed else Choice
    args.out.mkdir(exist_ok=False, parents=True)
    dataset = args.out / "train.jsonl"
    collect(args.seed, args.per_cell, dataset, 5.0, actor_type, args.ruler_family)
    from train_branch_choice import fit

    data = [json.loads(s) for s in dataset.read_text().splitlines()]
    tree = fit(data)
    (args.out / "policy.json").write_text(
        json.dumps(
            {
                "options": actor_type.options,
                "actor": actor_type.__name__,
                "ruler_family": args.ruler_family,
                "tree": tree,
                "seed": args.seed,
                "decision": DECISION,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if {r["seed"] for r in data} & {c["seed"] for c in cases_dev}:
        raise RuntimeError("training and development seeds overlap")
    validate(actor_type, tree, cases_dev, args.out / "dev.jsonl")
