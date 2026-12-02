"""Train a categorical two-wrist actor with matched-release policy gradients on MJWarp."""

import argparse
import gzip
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from roll_authority_policy import GAINS, ROOT

from sim.eval_retention import cases
from sim.ppo import mlp
from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import PulseEnv
from sim.retention_sequence import FEATURES, SequencePolicy
from sim.train_retention_pulse import outcome

LANES = 12


def config(actor, seed, iteration, metadata):
    layers = [
        [m.weight.detach().cpu().tolist(), m.bias.detach().cpu().tolist()]
        for m in actor
        if hasattr(m, "weight")
    ]
    return {
        "kind": "sequence-pulse-v1",
        "base_gains": GAINS,
        "seed": seed,
        "iteration": iteration,
        "layers": layers,
        **metadata,
    }


def collect(env, releases, actor, model, rng):
    groups = {}
    for c in releases:
        env.reset(
            seed=c["seed"], options=dict(c["options"], contact=Contact(*c["contact"]))
        )
        src = copy(env)
        src.m, src.d = copy(env.m), copy(env.d)
        groups.setdefault(frozenset(src.support_ids), []).append((c, src))
    transitions, episodes = [], []
    for group in groups.values():
        for off in range(0, len(group), 8):
            chunk = group[off : off + 8]
            batch = WarpRelease(chunk[0][1], LANES, [src for _, src in chunk[1:]])
            policies = [SequencePolicy(model) for _ in batch.worlds]
            samples = [[] for _ in policies]
            while not batch.done.all():
                live = [
                    i
                    for i, w in enumerate(batch.worlds)
                    if not batch.done[i] and not w.hold_reason
                ]
                choices = {}
                decide = [
                    i for i in live if batch.worlds[i].tick in policies[i].decisions
                ]
                if decide:
                    x = np.stack(
                        [policies[i].features(batch.worlds[i].obs()) for i in decide]
                    )
                    with torch.no_grad():
                        logits = actor(torch.from_numpy(x)).reshape(-1, 2, 4)
                        logp = logits.log_softmax(-1).numpy()
                    for k, i in enumerate(decide):
                        if i % LANES == 0:
                            choices[i] = (0, 0)
                            continue
                        a = [rng.choice(4, p=v) for v in np.exp(logp[k])]
                        choices[i] = a
                        samples[i].append(
                            (x[k], a, logp[k, 0, a[0]] + logp[k, 1, a[1]])
                        )
                acts = np.zeros((len(policies), 2))
                pulses = np.zeros(len(policies), bool)
                for i in live:
                    w, policy = batch.worlds[i], policies[i]
                    acts[i] = policy.step(w.obs(), choice=choices.get(i))
                    pulses[i] = policy.started == w.tick
                batch.step(acts, pulses)
            for k, (case, _) in enumerate(chunk):
                j = k * LANES
                rows = [outcome(w) for w in batch.worlds[j : j + LANES]]
                horizon = case["options"]["horizon"]
                normalized = np.array([r["time_s"] / horizon for r in rows])
                constraints = np.array([int(r["latched_low"]) for r in rows])
                # Latch is a separate constraint failure; the physical reward remains seconds.
                utility = normalized - 2.0 * constraints
                for i in range(1, LANES):
                    peers = (utility.sum() - utility[i]) / (LANES - 1)
                    transitions.extend((*s, utility[i] - peers) for s in samples[j + i])
                episodes.append(
                    {
                        "seed": case["seed"],
                        "group": case["group"],
                        "moving": case["moving"],
                        "profile": case["options"].get("profile"),
                        "horizon": horizon,
                        "relief": case.get("relief"),
                        "seconds": [r["time_s"] for r in rows],
                        "locked": constraints.tolist(),
                        **(
                            {
                                "pitch_retained": case["options"][
                                    "empty_pitch_retained"
                                ],
                                "pose_index": case.get("pose_index"),
                            }
                            if "empty_pitch_retained" in case["options"]
                            else {}
                        ),
                    }
                )
    return transitions, episodes


def update(actor, optimizer, transitions):
    x, a, old, advantage = (
        torch.as_tensor(np.asarray(t)) for t in zip(*transitions, strict=True)
    )
    a = a.long()
    advantage = advantage.float()
    for _ in range(6):
        dist = actor(x).reshape(-1, 2, 4).log_softmax(-1)
        lp = dist.gather(2, a.unsqueeze(2)).squeeze(2).sum(1)
        ratio = (lp - old).exp()
        loss = -torch.minimum(
            ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        optimizer.step()


def draws(seed, index, horizon, env):
    # Equal representation of the ten release cells, plus eight right-low releases.
    base = seed + index * 2
    # Rotate profile, direction, and speed strata across updates instead of repeatedly
    # drawing the first two entries of a small balanced manifest.
    pool = list(cases("dev5", 54, horizon, True, release_seed=base + 1))
    rng = np.random.default_rng([seed, index, 19])
    releases = []
    for key in sorted({(c["group"], c["moving"]) for c in pool}):
        rows = [c for c in pool if (c["group"], c["moving"]) == key]
        releases.extend(rows[int(i)] for i in rng.choice(len(rows), 2, replace=False))
    chosen = {c["seed"] for c in releases}
    for moving in (False, True):
        hard = [
            c
            for c in pool
            if c["group"] == "combined"
            and c["moving"] == moving
            and c["options"].get("profile") == "right-low"
            and c["seed"] not in chosen
        ]
        for j, idx in enumerate(rng.choice(len(hard), 4, replace=False)):
            c = hard[int(idx)]
            if j < 2:
                opt = c["options"]
                env.reset(
                    seed=c["seed"], options=dict(opt, contact=Contact(*c["contact"]))
                )
                c = dict(
                    c,
                    relief=0.5,
                    options=dict(
                        opt,
                        grade_deg=env.grade.tolist(),
                        profile_scale=opt["profile_scale"] / 2,
                        chord_fraction=float(j),
                    ),
                )
            releases.append(c)
    return releases


def prepare_batch(batch, seed, idx, poses):
    rng = np.random.default_rng([seed, idx, 275])
    fractions = rng.permutation([1.0] * 14 + [0.75] * 7 + [0.5] * 4 + [0.0] * 3)
    eligible = [
        i
        for i, c in enumerate(batch)
        if c["group"] in ("repeatability", "combined")
        and "grade_deg" not in c["options"]
    ]
    placements = {
        i: int(rng.integers(len(poses))) for i in rng.choice(eligible, 4, replace=False)
    }
    prepared = []
    for i, (c, f) in enumerate(zip(batch, fractions, strict=True)):
        opt = dict(
            c["options"], empty_wrist_directions=[0, -1], empty_pitch_retained=float(f)
        )
        if i in placements:
            p = poses[placements[i]]
            opt.update(joints_deg=p["joints"], start_counts=p["counts"])
        prepared.append(dict(c, options=opt, pose_index=placements.get(i)))
    return prepared


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--refine",
        type=Path,
        help="continue a frozen sequence actor on the finer early decision schedule",
    )
    parser.add_argument(
        "--prepared",
        action="store_true",
        help="train feedback after an empty-tray tip lift",
    )
    args = parser.parse_args()
    if args.prepared and not args.refine:
        parser.error("prepared feedback requires a frozen parent")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    actor = mlp(FEATURES, 8, hidden=32, layers=1, out_gain=0.02)
    with torch.no_grad():
        actor[-1].bias[[0, 4]] = 0.9
    metadata = {}
    if args.refine:
        raw = args.refine.read_bytes()
        previous = json.loads(raw)
        if previous["kind"] != "sequence-pulse-v1" or previous["base_gains"] != GAINS:
            raise ValueError("incompatible refinement checkpoint")
        metadata = {
            "parent_sha256": hashlib.sha256(raw).hexdigest(),
            "decision_ticks": [0, 3, 5, 6, 8, 10, 12, 16, 25, 38],
        }
        with torch.no_grad():
            layers = [m for m in actor if hasattr(m, "weight")]
            for layer, (weights, bias) in zip(layers, previous["layers"], strict=True):
                layer.weight.copy_(torch.tensor(weights))
                layer.bias.copy_(torch.tensor(bias))
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.003 if args.refine else 0.004)
    if args.prepared:
        metadata.update(empty_wrist_directions=[0, -1], require_release_frame=True)
        poses = json.loads(
            gzip.decompress((ROOT / "evaluation/poses.manifest.json.gz").read_bytes())
        )["poses"]
    replay = {}
    replay_rng = np.random.default_rng([args.seed, 671])
    env = PulseEnv()
    try:
        with (args.out / "train.jsonl").open("x") as stream:
            for idx in range(args.updates):
                horizon = 4 if idx < 8 else 6 if idx < 16 else 9
                if args.refine:
                    horizon = 6 if idx < 8 else 9
                if args.prepared:
                    horizon = 6 if idx < 4 else 9
                model = config(actor, args.seed, idx, metadata)
                batch = draws(args.seed, idx, horizon, env)
                if args.prepared:
                    batch = prepare_batch(batch, args.seed, idx, poses)
                if args.refine and replay:
                    # Revisit only independent training releases with an observed
                    # compliant rescue. Preserve 28 fresh releases at every update.
                    ids = sorted(replay)
                    for pos in replay_rng.choice(
                        len(ids), min(6, len(ids)), replace=False
                    ):
                        prior = replay[ids[pos]]
                        batch.append(
                            dict(
                                prior,
                                repeated=True,
                                options=dict(prior["options"], horizon=horizon),
                            )
                        )
                transitions, episodes = collect(env, batch, actor, model, rng)
                if args.refine:
                    fresh = {c["seed"]: c for c in batch if not c.get("repeated")}
                    for row in episodes:
                        row["replay"] = row["seed"] not in fresh
                        if (
                            not row["replay"]
                            and row["seconds"][0] + 0.5 < horizon
                            and any(
                                t == horizon and not lock
                                for t, lock in zip(
                                    row["seconds"][1:], row["locked"][1:], strict=True
                                )
                            )
                        ):
                            replay[row["seed"]] = fresh[row["seed"]]
                for row in episodes:
                    print(
                        json.dumps(dict(row, update=idx + 1), allow_nan=False),
                        file=stream,
                    )
                stream.flush()
                update(actor, optimizer, transitions)
                if (idx + 1) % 8 == 0 or idx + 1 == args.updates:
                    (args.out / f"policy-{idx + 1}.json").write_text(
                        json.dumps(
                            config(actor, args.seed, idx + 1, metadata), allow_nan=False
                        )
                        + "\n"
                    )
    finally:
        env.close()
