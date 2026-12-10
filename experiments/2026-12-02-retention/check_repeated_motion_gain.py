"""Check two-axis feedback over three settled pushes across eight directions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from check_recorded_push_feedback import quiet_prefix_poses, settled

from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import LOADED_PULSE, PulseEnv
from sim.retention_rolling_window import MotionGainController, RollingController

archive = Path(__file__).resolve().parent / "evaluation"
base_cfg = json.loads(
    (
        archive / "center-recovery/rolling-window/fine-preparation-candidate.json"
    ).read_text()
)
with gzip.open(archive / "wrist-policy/rolling-paths6/refined/sweep.json.gz") as f:
    physics = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
poses = quiet_prefix_poses()


def evaluate(m, spin, *, candidate_factories=None):
    rows = []
    strengths = (20, 35, 62)
    angles = range(8)
    horizon = 60
    params = physics[m]
    sources = []
    for opt in poses.values():
        env = PulseEnv(measured_domain=True, mirrored_profiles=True)
        dq = opt["joints_deg"] - env.ref_pose
        opts = dict(
            opt,
            profile=None,
            grade_deg=env.base_grade + [dq[4], -sum(dq[1:4])] + params[4:6],
            shape=params[6:9],
            center_offset_m=params[9],
            contact=Contact(*params[:4]),
            settled_hold=True,
            roll_angle_gain={1194: 1.17, 730: 1.0}[m],
            horizon=horizon,
            nudge=(1e4, 0, 0),
            nudge_spin_ratio=spin,
            roll_delay_ticks=1,
            pitch_delay_ticks=1,
            empty_release_roll=base_cfg["empty_release_roll"],
            empty_release_pitch=base_cfg["empty_release_pitch"],
        )
        env.reset(seed=773, options=opts)
        sources.append(env)
    lanes = 2 * len(angles) * len(strengths)
    batch = WarpRelease(sources[0], lanes, sources[1:])
    if candidate_factories is None:
        candidate_factories = (
            lambda: RollingController(base_cfg),
            lambda: MotionGainController(dict(base_cfg, gain=[1, 0.5])),
        )
    actors = [
        factory()
        for env in sources
        for factory in candidate_factories
        for speed in strengths
        for a in angles
    ]
    trace = np.zeros((batch.size, 30 * horizon + 64, 2))
    last = np.zeros(batch.size, int)
    travel = np.zeros((batch.size, 2))
    events = [[] for _ in actors]
    while not batch.done.all():
        actions = []
        flags = []
        for i, (w, actor) in enumerate(zip(batch.worlds, actors)):
            if batch.done[i]:
                actions.append((0, 0))
                flags.append(False)
                continue
            t = w.tick
            last[i] = t
            trace[i, t] = w.truth[-1]
            history = events[i]
            if (
                t >= 30
                and t <= (horizon - 3) * 30
                and len(history) < 3
                and not w.hold_reason
                and (not history or t - history[-1]["tick"] >= 10 * 30)
            ):
                window = trace[i, t - 30 : t + 1]
                if (
                    w.pulse_start is None or t - w.pulse_start >= len(LOADED_PULSE)
                ) and settled(window):
                    a0 = angles[i % len(angles)]
                    a = (a0 + len(history) * 3 + 0.5) % 8
                    speed = strengths[(i // len(angles)) % len(strengths)]
                    w.nudge_state = None
                    w.nudge = (
                        t / 30,
                        speed * np.cos(a * np.pi / 4),
                        speed * np.sin(a * np.pi / 4),
                    )
                    history.append({"tick": int(t), "speed": speed, "angle": a})
            enabled = not w.hold_reason
            actions.append(actor.step(w.obs()) if enabled else (0, 0))
            flags.append(enabled and actor.started == t)
        before = np.array([w.enc.copy() for w in batch.worlds])
        batch.step(actions, flags)
        travel += (
            np.abs(np.array([w.enc for w in batch.worlds]) - before)
            * np.array([bool(e) for e in events])[:, None]
        )
    for i, w in enumerate(batch.worlds):
        time = float(min(horizon, w.fall_s) if w.fall_s is not None else horizon)
        end = min(last[i] + 1, int(time * 30) + 1, horizon * 30)
        radius = np.linalg.norm(trace[i, :end], axis=1)
        ev = events[i]
        for j, e in enumerate(ev):
            post = radius[e["tick"] : ev[j + 1]["tick"] if j + 1 < len(ev) else end]
            exits = np.flatnonzero(post > 10)
            qualifies = bool(len(post) and post[0] <= 10 and len(exits))
            back = qualifies and any(
                np.all(post[k : k + 30] <= 10)
                for k in range(exits[0] + 1, len(post) - 29)
            )
            segment = trace[i, e["tick"] : e["tick"] + len(post)]
            stable = bool(
                qualifies
                and len(post) - exits[-1] - 1 >= 31
                and np.linalg.norm(np.diff(segment[-31:], axis=0), axis=1).sum() < 2
                and np.linalg.norm(segment[-1] - segment[-7]) * 5 < 2
            )
            e.update(
                inside_throughout=bool(
                    len(post) >= 31
                    and np.max(post) <= 10
                    and np.linalg.norm(np.diff(segment[-31:], axis=0), axis=1).sum() < 2
                ),
                resting_center=stable,
                start=float(post[0]),
                peak=float(max(post)),
                end=float(post[-1]),
                exit=qualifies,
                returned=bool(back),
            )
        rows.append(
            {
                "encoder_travel": travel[i].tolist(),
                "pulse": actors[i].started,
                "speed": strengths[(i // len(angles)) % len(strengths)],
                "spin": spin,
                "model": m,
                "pose": list(poses)[i // lanes],
                "direction": angles[i % len(angles)],
                "policy": (i % lanes) // (len(angles) * len(strengths)),
                "time": time,
                "retained": time >= horizon,
                "hold": w.hold_reason,
                "center_s": float(np.sum(radius <= 10) / 30),
                "events": ev,
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=(1194, 730), type=int, default=730)
    p.add_argument("--spin", type=float, default=0.5)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = evaluate(args.model, args.spin)
    args.output.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
