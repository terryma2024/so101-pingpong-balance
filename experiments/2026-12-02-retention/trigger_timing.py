"""Replay one hard measured-profile scene with matched speed and eight release directions."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from roll_authority_policy import ROOT

from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv
from sim.retention_sequence import DECISIONS, SequencePolicy


def init(policy=None):
    global env, config, digest
    env = PulseEnv()
    raw = (
        policy or ROOT / "evaluation/wrist-policy/sequence/seq2-24.json"
    ).read_bytes()
    config = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()


def replay(job):
    c, angle, trigger, fine, switch = job
    opts = dict(c["options"], contact=Contact(*c["contact"]))
    if angle is not None:
        speed = np.linalg.norm(opts["velocity_mm_s"])
        opts["velocity_mm_s"] = speed * np.array(
            [np.cos(angle * np.pi / 4), np.sin(angle * np.pi / 4)]
        )
    ticks = sorted(set(DECISIONS) | ({5, 8, 12} if fine else set()))
    if switch is not None and config["decision_ticks"] != ticks:
        raise ValueError("switch trials require the frozen fine schedule")
    controller = SequencePolicy(dict(config, decision_ticks=ticks))
    obs, _ = env.reset(seed=c["seed"], options=opts)
    seen, features = [], []
    while True:
        tick = env.tick
        if tick <= 12:
            seen.append([tick, *(obs[:2] * 40).tolist(), float(tick / 30 - obs[8])])
        choice = (1, 1 if tick < trigger else 2 if controller.started is None else 3)
        if switch is not None:
            mode, at = switch
            scripted = (tick >= at) if mode == "actor-first" else (tick < at)
            if not scripted:
                choice = None
            if tick in ticks and tick <= 16:
                features.append([tick, controller.features(obs).tolist()])
        act = (
            (0, 0)
            if env.hold_reason
            else controller.step(obs, choice=choice if tick in ticks else None)
        )
        obs, _, fall, tr, _ = env.step(act, start_pulse=controller.started == tick)
        if fall or tr:
            return {
                "case": c["id"],
                "direction": angle,
                "requested": trigger,
                "decision_ticks": ticks,
                "initial_velocity_mm_s": np.asarray(opts["velocity_mm_s"]).tolist(),
                "observations": seen,
                "pulse_tick": env.pulse_start,
                "stop": env.hold_reason,
                "time_s": env.fall_s if fall else env.horizon_s,
                "latched_low": bool(env.latched_low),
                **(
                    {
                        "switch": switch,
                        "actor_inputs": features,
                        "policy_sha256": digest,
                    }
                    if switch is not None
                    else {}
                ),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--switch-policy", type=Path)
    args = p.parse_args()
    cases = json.loads(
        gzip.decompress(
            (ROOT / "mjwarp-robust-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    c = next(c for c in cases if c["id"] == "dev5-09-0022")
    if args.switch_policy:
        jobs = [
            (c, angle, 5, True, (mode, at))
            for angle in range(8)
            for mode in ("actor-first", "script-first")
            for at in (0, 3, 5, 6, 8, 10, 12, 16, 25, 38, 48)
        ]
    else:
        jobs = [(c, None, 5, fine, None) for fine in (False, True)]
        jobs.extend(
            (c, angle, tick, True, None)
            for angle in range(8)
            for tick in (0, 3, 5, 6, 8, 10, 12)
        )
    with (
        args.out.open("x") as out,
        ProcessPoolExecutor(
            12, initializer=init, initargs=(args.switch_policy,)
        ) as pool,
    ):
        for r in pool.map(replay, jobs):
            print(json.dumps(r, allow_nan=False), file=out, flush=True)
