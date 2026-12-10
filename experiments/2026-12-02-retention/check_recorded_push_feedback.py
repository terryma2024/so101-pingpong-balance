"""Evaluate delayed wrist feedback on the measured planar release velocities in MJWarp."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from check_gpu_rolling_models import MOTION, PRIOR, STUDY
from current_motion_fit import recordings
from historical_releases import launches

from sim.retention_contact import Contact
from sim.retention_mjwarp import WarpRelease
from sim.retention_pulse import LOADED_PULSE, PulseEnv
from sim.retention_rolling_window import ROLLING_CONTROLLERS


def settled(path):
    return (
        len(path) == 31
        and np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < 2
        and np.linalg.norm(path[-1] - path[-7]) * 5 < 2
    )


def summarize(path, tick):
    if tick is None:
        return None
    post = np.asarray(path[tick:])
    radius = np.linalg.norm(post, axis=1)
    outside = np.flatnonzero(radius > 10)
    exited = bool(radius[0] <= 10 and len(outside))
    # 31 observations at 30 Hz span one complete second.
    rest_at_center = bool(
        exited and len(radius) - 1 - outside[-1] >= 31 and settled(post[-31:])
    )
    return {
        "push_tick": int(tick),
        "start_mm": float(radius[0]),
        "peak_mm": float(radius.max()),
        "end_mm": float(radius[-1]),
        "exited": exited,
        "resting_at_center": rest_at_center,
    }


def evaluate(
    model_id,
    physics,
    poses,
    vectors,
    config,
    horizon,
    seed,
    *,
    controller=None,
    trace=False,
    freeze_axis=None,
    roll_angle_gain=1.0,
):
    sources, tags = [], []
    for pose, placement in poses.items():
        for spin in (0.0, 0.5, 1.0):
            env = PulseEnv(measured_domain=True, mirrored_profiles=True)
            dq = placement["joints_deg"] - env.ref_pose
            env.reset(
                seed=seed,
                options=dict(
                    placement,
                    profile=None,
                    settled_hold=True,
                    horizon=horizon,
                    grade_deg=env.base_grade + [dq[4], -sum(dq[1:4])] + physics[4:6],
                    shape=physics[6:9],
                    center_offset_m=physics[9],
                    contact=Contact(*physics[:4]),
                    **{
                        key: config[key]
                        for key in ("empty_release_roll", "empty_release_pitch")
                        if key in config
                    },
                    roll_angle_gain=roll_angle_gain,
                    roll_delay_ticks=1,
                    pitch_delay_ticks=1,
                    nudge=(1e4, 0, 0),
                    nudge_spin_ratio=spin,
                ),
            )
            sources.append(env)
            tags.extend(
                (pose, spin, motion, enabled)
                for motion in vectors
                for enabled in (True, False)
            )
    batch = WarpRelease(sources[0], len(vectors) * 2, sources[1:])
    controller = controller or ROLLING_CONTROLLERS[config["kind"]]
    policies = [controller(config) for _ in tags]
    paths = [[] for _ in tags]
    traces = [[] for _ in tags] if trace else None
    pushed = [None] * batch.size
    travel = np.zeros((batch.size, 2))
    while not batch.done.all():
        actions, triggers = [], []
        live = ~batch.done.copy()
        for i, (world, policy) in enumerate(zip(batch.worlds, policies, strict=True)):
            _, _, motion, enabled = tags[i]
            if live[i] and world.tick <= 30 * horizon:
                paths[i].append(world.truth[-1].copy())
                completed_waveform = (
                    world.pulse_start is None
                    or world.tick - world.pulse_start >= len(LOADED_PULSE)
                )
                if (
                    pushed[i] is None
                    and completed_waveform
                    and not world.hold_reason
                    and world.tick <= 30 * (horizon - 3)
                    and settled(paths[i][-31:])
                ):
                    world.nudge = (world.tick / 30, *vectors[motion])
                    pushed[i] = world.tick
                if (
                    traces is not None
                    and pushed[i] is not None
                    and world.tick - pushed[i] <= 90
                ):
                    traces[i].append(
                        [
                            *world.goal.tolist(),
                            *np.rint(world.enc).astype(int).tolist(),
                            *np.round(world.truth[-1], 4).tolist(),
                        ]
                    )
            act = live[i] and not world.hold_reason and (enabled or pushed[i] is None)
            action = policy.step(world.obs()) if act else (0, 0)
            if act and pushed[i] is not None and freeze_axis is not None:
                action = np.array(action, copy=True)
                action[freeze_axis] = 0
            actions.append(action)
            triggers.append(
                bool(
                    act
                    and policy.started == world.tick
                    and not (pushed[i] is not None and freeze_axis == 1)
                )
            )
        enc = np.stack([w.enc for w in batch.worlds])
        batch.step(actions, triggers)
        travel += (
            abs(np.stack([w.enc for w in batch.worlds]) - enc)
            * np.array(
                [
                    live[i] and t is not None and len(paths[i]) <= horizon * 30
                    for i, t in enumerate(pushed)
                ]
            )[:, None]
        )
    for i, (pose, spin, motion, enabled) in enumerate(tags):
        world = batch.worlds[i]
        duration = min(world.fall_s, horizon) if world.fall_s is not None else horizon
        path = paths[i][: int(duration * 30) + 1]
        yield {
            "model": model_id,
            "seed": seed,
            "pose": pose,
            "spin": spin,
            "recording": motion,
            "active": enabled,
            "retained": bool(duration >= horizon),
            "duration": float(duration),
            "hold": world.hold_reason,
            "encoder_travel": travel[i].tolist(),
            "pulse_tick": world.pulse_start,
            "result": summarize(path, pushed[i]),
            **(
                {"trace": traces[i][: max(0, len(path) - pushed[i])]}
                if traces is not None and pushed[i] is not None
                else {}
            ),
        }


def quiet_prefix_poses():
    """Held-out releases with a stationary pre-command wrist and recorded launch pose."""
    poses = {}
    clips = recordings()
    for name in ("nov30-finish-real", "nov30-paired-hold-real"):
        clip = clips[name]
        times = np.asarray(clip["t"])
        before = np.asarray(clip["enc"])[(times >= -0.5) & (times < 0)]
        positions = np.asarray(clip["camera_mm"])[np.asarray(clip["camera_s"]) < 0]
        if (
            clip["pose_source"] != "launch_q_deg"
            or not len(before)
            or np.any(np.ptp(before, axis=0))
            or np.linalg.norm(clip["start_mm"]) > 10
            or np.max(np.linalg.norm(positions - clip["start_mm"], axis=1)) > 1
        ):
            raise ValueError(f"unexpected pre-command wrist or ball motion in {name}")
        poses[name] = {
            "group": "nominal",
            "joints_deg": clip["q"],
            "start_counts": before[0].tolist(),
            "hold_counts": clip["hold"],
            "start_mm": clip["start_mm"],
            "velocity_mm_s": [0, 0],
            "spin_ratio": 0,
        }
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--candidate",
        type=Path,
        default=STUDY
        / "evaluation/center-recovery/rolling-window/prepared-candidate.json",
    )
    parser.add_argument(
        "--include-quiet-prefix",
        action="store_true",
        help="Also replay the two held-out low-wrist starts",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Save the first three post-push seconds: goal roll/pitch, encoder roll/pitch, true ball x/y (mm), at 30 Hz",
    )
    parser.add_argument(
        "--freeze-axis",
        choices=("roll", "pitch"),
        help="Diagnostic: freeze this target starting at the true push tick",
    )
    args = parser.parse_args()
    records = json.loads((PRIOR / "refined/recordings.json").read_text())
    vectors = {name: records[name]["v"] for name in MOTION}
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        models = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    config = json.loads(args.candidate.read_text())
    poses = {
        r["recording"]: r["options"]
        for r in launches()
        if r["within_controller_window"] and not r["moving"]
    }
    if args.include_quiet_prefix:
        poses.update(quiet_prefix_poses())
    rows = []
    for seed in (773, 1553):
        for model in (1317, 1318):
            rows.extend(
                evaluate(
                    model,
                    models[model],
                    poses,
                    vectors,
                    config,
                    15,
                    seed,
                    trace=args.trace,
                    freeze_axis={"roll": 0, "pitch": 1}.get(args.freeze_axis),
                )
            )
    output = json.dumps(
        {
            "candidate": args.candidate.name,
            **({"frozen_axis": args.freeze_axis} if args.freeze_axis else {}),
            "velocity_mm_s": vectors,
            "horizon_s": 15,
            "rows": rows,
        }
    )
    args.output.write_bytes(gzip.compress(output.encode(), mtime=0))


if __name__ == "__main__":
    main()
