"""Paired physical-retention evaluation with deterministic releases and sensor traces.

PYTHONPATH=. python -m sim.eval_retention --split dev --per-cell 8 --workers 4 --out OUTPUT.jsonl
"""

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import DATA, GROUPS, RetentionEnv
from sim.retention_feedback import INITIAL, Feedback
from sim.retention_pulse import (
    START,
    LaunchPulseController,
    PulseController,
    PulseEnv,
    RobustPulseController,
)
from sim.retention_residual import residual_increment

SPLITS = {
    "dev": 203100,
    "test": 910700,
    "stress": 713900,
    "dev2": 542831,
    "test2": 496123,
    "stress2": 360271,
    "dev3": 381629,
    "test3": 804217,
    "mobile3": 827319,
    "dev4": 526781,
    "test4": 903157,
    "stress4": 760391,
    "mobile4": 864251,
    "dev5": 186719,
    "test5": 712697,
    "stress5": 418721,
    "mobile5": 693749,
    "dev6": 3629017,
    "dev6-mobile": 6259381,
    "test6": 8316503,
    "stress6": 2178469,
    "mobile6": 6451037,
}
PULSE_SPLITS = {
    "dev4",
    "test4",
    "stress4",
    "mobile4",
    "dev5",
    "test5",
    "stress5",
    "mobile5",
}
SIXTH_SPLITS = {"dev6", "dev6-mobile", "test6", "stress6", "mobile6"}
PULSE_SPLITS.update(SIXTH_SPLITS)
LAUNCH_SPLITS = {"dev5", "test5", "stress5", "mobile5"} | SIXTH_SPLITS
DIRECTIONS = np.arange(8) * np.pi / 4


def cases(split, per_cell, horizon, measured_domain=False, *, release_seed=None):
    """Deterministic balanced marginal quotas, shuffled independently within each release cell."""
    seed_root = SPLITS[split] if release_seed is None else release_seed
    for j, group in enumerate(GROUPS):
        for moving in (False, True):
            cell = j * 2 + int(moving)
            rng = np.random.default_rng(np.random.SeedSequence([seed_root, cell]))

            eccentric, directions, speed_bins, families = (
                rng.permutation(np.arange(per_cell) % n) for n in (2, 8, 2, 9)
            )
            if split != "dev":
                # Cycle all sixteen direction/speed pairs before repeating any pair.
                pairs = rng.permutation(np.arange(per_cell))
                directions = pairs % 8
                speed_bins = (pairs // 8 + directions) % 2
            for k in range(per_cell):
                seed = int(
                    np.random.SeedSequence([seed_root, cell, k]).generate_state(1)[0]
                )
                r = np.random.default_rng(seed)
                radius = r.uniform(5.01, 24) if eccentric[k] else r.uniform(0, 5)
                theta = r.uniform(0, 2 * np.pi)
                xy = radius * np.array([np.cos(theta), np.sin(theta)])
                # Norms from the two three-frame hand-clear velocity estimates.
                lo, mid, hi = 34.54, 48.32, 62.11
                velocity = (
                    (r.uniform(mid, hi) if speed_bins[k] else r.uniform(lo, mid))
                    if moving
                    else 0.0
                )
                phi = DIRECTIONS[directions[k]]
                v = velocity * np.array([np.cos(phi), np.sin(phi)])
                family = int(families[k])
                low = group in ("slippery", "combined")
                mu = ([0.04, 0.05, 0.06] if low else [0.08, 0.12, 0.16])[family % 3]
                drag = (
                    [0.00030, 0.000325, 0.00035] if low else [0.00030, 0.00035, 0.00040]
                )[family // 3]
                opt = {
                    "group": group,
                    "horizon": horizon,
                    "start_mm": xy.tolist(),
                    "velocity_mm_s": v.tolist(),
                    "spin_ratio": r.uniform(0, 1),
                }
                if group in ("warp", "combined"):
                    a = r.uniform(0.00025, 0.00075) * r.choice([-1, 1])
                    opt["shape"] = [
                        a,
                        r.uniform(-np.pi, np.pi),
                        r.choice([-0.25, 0.35, 1.0]),
                    ]
                if group in ("repeatability", "combined"):
                    # Whole measured 5-axis poses from separate captures. Preserve correlations.
                    names = [
                        "nov30-handle-paired-empty",
                        "nov30-paired-hold-real",
                        "nov30-counter-dwell-hil",
                    ]
                    # Cross placement and topography, including the three-profile development split.
                    n_profiles = 3 if split == "dev5" else 4
                    placement = (
                        (k // n_profiles + cell) % 3
                        if split in LAUNCH_SPLITS
                        else k % 3
                    )
                    with np.load(DATA / (names[placement] + ".npz")) as z:
                        key = "hold_launch_q_deg" if placement == 2 else "launch_q_deg"
                        opt["joints_deg"] = z[key].tolist()
                        opt["start_counts"] = [
                            round(2047.5 + z[key][4] * 4095 / 360),
                            2344,
                        ]
                if measured_domain:
                    if group in ("warp", "combined"):
                        # Through round five the left-low transect was held out. Round
                        # six uses all measured transects on independent release seeds.
                        profiles = (
                            ["left-low", "tip-low", "right-low", None]
                            if split in SIXTH_SPLITS
                            or split
                            in (
                                "test",
                                "stress",
                                "test2",
                                "stress2",
                                "test3",
                                "mobile3",
                                "test4",
                                "stress4",
                                "mobile4",
                                "test5",
                                "stress5",
                                "mobile5",
                            )
                            else ["tip-low", "right-low", None]
                        )
                        opt["profile"] = profiles[k % len(profiles)]
                        opt["profile_scale"] = r.uniform(0.55, 1.0)
                    elif k % 3 == 0:
                        # A flatter recent setup and steeper historical static-release setups.
                        opt["grade_deg"] = [
                            r.uniform(-0.22, 0.22),
                            r.uniform(-1.3, -0.85),
                        ]
                    opt["motor_rate_factor"] = (
                        [r.uniform(0.86, 1.04), r.uniform(0.86, 1.04)]
                        if group in ("repeatability", "combined")
                        else [1.0, 1.0]
                    )
                if split in ("stress", "stress2", "stress4", "stress5", "stress6"):
                    opt["slip_patch"] = [
                        float(xy[0] + r.uniform(-12, 12)),
                        float(xy[1] + r.uniform(-12, 12)),
                        r.uniform(8, 16),
                        0.30,
                        0.55,
                    ]
                    if k % 2 == 0:
                        opt["nudge"] = [
                            20.0,
                            float(35 * np.cos(phi)),
                            float(35 * np.sin(phi)),
                        ]
                    else:
                        opt["motor_rate_factor"] = [0.65, 0.65]
                        if group in ("warp", "combined"):
                            opt["profile_scale"] = 1.25
                threshold = 0.0008
                if split in (
                    "mobile3",
                    "mobile4",
                    "mobile5",
                    "mobile6",
                    "dev6-mobile",
                ) or (split == "dev3" and k % 2 == 0):
                    drag, threshold, offset = (
                        (0.00020, 0.00035, 0.0),
                        (0.00030, 0.00045, 0.35),
                    )[(k // 2) % 2]
                    mu = [0.04, 0.08][(k // 4) % 2]
                    opt["lateral_grade_offset"] = offset
                if split in ("dev4", "test4", "stress4", "mobile4"):
                    opt["pitch_delay_ticks"] = (k // 3 + k % 3 + cell) % 3
                if split in LAUNCH_SPLITS:
                    n_profiles = 3 if split == "dev5" else 4
                    opt["pitch_delay_ticks"] = (
                        k // (3 * n_profiles) + cell + k % n_profiles
                    ) % 3
                yield {
                    "id": f"{split}-{cell:02d}-{k:04d}",
                    "seed": seed,
                    "group": group,
                    "moving": moving,
                    "family": family,
                    "contact": [mu, drag, threshold],
                    "options": opt,
                }


def init_worker(controllers, single_pulse=False, baseline_preparation=None):
    global ENV, POLICIES, BRAKE, RESIDUALS, PULSES
    global PREPARATIONS, RELEASE_ROLLS, LEVEL_POLICIES
    sys.path.insert(0, str(DATA))
    from retention_screen import brake_target

    BRAKE = brake_target
    ENV = PulseEnv() if single_pulse else RetentionEnv()
    PULSES = {"pulse-rule": (PulseController, START)} if single_pulse else {}
    POLICIES = {}
    PREPARATIONS = {}
    RELEASE_ROLLS = {}
    LEVEL_POLICIES = {}
    if baseline_preparation is not None:
        if not single_pulse:
            raise ValueError("empty wrist preparation requires the pulse environment")
        PREPARATIONS.update(
            dict.fromkeys(("fixed", "rule", "pulse-rule"), baseline_preparation)
        )
    RESIDUALS = set()
    checkpoints = []
    for label, path in controllers:
        if Path(path).suffix == ".json":
            config = json.loads(Path(path).read_text())
            if config["kind"] == "prepared-edge-pulse-v1" and single_pulse:
                from sim.retention_edge_pulse import EdgePulseFeedback

                PULSES[label] = (EdgePulseFeedback, config)
                PREPARATIONS[label] = config["empty_wrist_directions"]
                if "empty_level_policy" in config:
                    LEVEL_POLICIES[label] = {
                        "empty_level_policy": config["empty_level_policy"],
                        "step_high_empty_pitch": config.get(
                            "step_high_empty_pitch", False
                        ),
                    }
                for key in (
                    "empty_release_roll",
                    "empty_pitch_waypoint",
                    "empty_release_pitch",
                    "empty_pitch_ready_gap",
                    "empty_pitch_lift_offset",
                    "empty_roll_waypoint",
                ):
                    if key in config:
                        LEVEL_POLICIES.setdefault(label, {})[key] = config[key]
                continue
            if config["kind"] == "prepared-forecast-feedback-v1" and single_pulse:
                from sim.retention_forecast import ForecastFeedback

                PULSES[label] = (ForecastFeedback, config)
                PREPARATIONS[label] = config["empty_wrist_directions"]
                continue
            if config["kind"] == "prepared-correction-v1" and single_pulse:
                from sim.retention_correction import CorrectionFeedback

                PULSES[label] = (CorrectionFeedback, config)
                PREPARATIONS[label] = config["empty_wrist_directions"]
                continue
            if config["kind"] == "prepared-wrist-sequence-v1" and single_pulse:
                from sim.retention_sequence import PreparedSequencePolicy

                PULSES[label] = (PreparedSequencePolicy, config)
                PREPARATIONS[label] = config["empty_wrist_directions"]
                continue
            if config["kind"] == "opening-pulse-v1" and single_pulse:
                from sim.retention_sequence import OpeningPolicy

                PULSES[label] = (OpeningPolicy, config)
                continue
            if config["kind"] == "sequence-pulse-v1" and single_pulse:
                from sim.retention_sequence import SequencePolicy

                PULSES[label] = (SequencePolicy, config)
                if "empty_wrist_directions" in config:
                    PREPARATIONS[label] = config["empty_wrist_directions"]
                continue
            if config["kind"] == "one-loaded-pulse-v1" and single_pulse:
                PULSES[label] = (PulseController, config["gains"])
                continue
            if (
                config["kind"]
                in ("rolling-window-residual-v1", "rolling-window-outward-pulse-v1")
                and single_pulse
            ):
                from sim.retention_rolling_window import (
                    OutwardPulseController,
                    RollingController,
                )

                controller = (
                    OutwardPulseController
                    if config["kind"] == "rolling-window-outward-pulse-v1"
                    else RollingController
                )
                PULSES[label] = (controller, config)
                LEVEL_POLICIES[label] = {
                    key: config[key]
                    for key in ("empty_release_roll", "empty_release_pitch")
                    if key in config
                }
                continue
            if config["kind"] == "robust-launch-pulse-v1" and single_pulse:
                PULSES[label] = (RobustPulseController, config["gains"])
                continue
            if config["kind"] == "launch-roll-pulse-v1" and single_pulse:
                PULSES[label] = (LaunchPulseController, config["gains"])
                continue
            if config["kind"] != "retention-feedback-v1":
                raise ValueError(f"unrecognized policy: {path}")
            if "empty_wrist_directions" in config:
                if not single_pulse:
                    raise ValueError("prepared feedback requires the pulse environment")
                PREPARATIONS[label] = config["empty_wrist_directions"]
            if "empty_release_roll" in config:
                if not single_pulse:
                    raise ValueError(
                        "settled roll requires the prepared wrist environment"
                    )
                RELEASE_ROLLS[label] = config["empty_release_roll"]
            POLICIES[label] = np.array(config["parameters"])
        else:
            checkpoints.append((label, path))
    if checkpoints:
        import torch

        torch.set_num_threads(1)
        from sim.ppo import ActorCritic
        from sim.retention_env import OBS_DIM

        for label, path in checkpoints:
            model = ActorCritic(OBS_DIM, 2)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
            if checkpoint.get("args", {}).get("motion_residual"):
                RESIDUALS.add(label)
            # Numpy inference avoids distribution construction on every simulated frame.
            POLICIES[label] = [
                (layer.weight.detach().numpy(), layer.bias.detach().numpy())
                for layer in model.actor
                if hasattr(layer, "weight")
            ]


def run_one(task, trace=None):
    case, label = task
    env = ENV
    opt = dict(case["options"], contact=Contact(*case["contact"]))
    if label in PREPARATIONS:
        opt.setdefault("empty_wrist_directions", PREPARATIONS[label])
    if label in RELEASE_ROLLS:
        opt.setdefault("empty_release_roll", RELEASE_ROLLS[label])
    if label in LEVEL_POLICIES:
        for key, value in LEVEL_POLICIES[label].items():
            opt.setdefault(key, value)
    obs, _ = env.reset(seed=case["seed"], options=opt)
    policy = POLICIES.get(label)
    feedback = Feedback(policy) if isinstance(policy, np.ndarray) else None
    residual_brake = Feedback(INITIAL) if label in RESIDUALS else None
    pulse_policy = None
    if label in PULSES:
        controller_type, gains = PULSES[label]
        pulse_policy = controller_type(gains)
    started = False
    writes = 0
    while True:
        action = np.zeros(2)
        if env.hold_reason is None:
            if (
                label == "rule"
                and len(env.samples) >= 3
                and env.samples[-1][0] - env.samples[0][0] >= 0.12
            ):
                target, started = BRAKE(
                    list(env.samples),
                    env.start,
                    np.rint(env.enc),
                    env.goal,
                    started,
                    0.37,
                )
                action = np.clip(target - env.goal, -2, 2) / 2
            elif pulse_policy is not None:
                action = pulse_policy.step(obs)
            elif feedback is not None:
                action = feedback.step(obs)
            elif policy is not None:
                y = obs
                layers = policy
                for w, b in layers[:-1]:
                    y = np.tanh(w @ y + b)
                w, b = layers[-1]
                action = np.clip(w @ y + b, -1, 1)
                if residual_brake is not None:
                    action = residual_increment(obs, action, residual_brake)
        before = env.goal
        if pulse_policy is None:
            obs, _, term, trunc, _ = env.step(action)
        else:
            obs, _, term, trunc, _ = env.step(
                action, start_pulse=pulse_policy.started == env.tick
            )
        writes += int(np.any(before != env.goal))
        if trace is not None:
            trace.append(
                [
                    env.tick / 30,
                    *env.truth[-1],
                    *(env.samples[-1][1] if env.samples else [np.nan, np.nan]),
                    *env.enc,
                    *env.goal,
                ]
            )
        if term or trunc:
            duration = min(env.fall_s, opt["horizon"]) if term else opt["horizon"]
            return {
                "id": case["id"],
                "group": case["group"],
                "moving": case["moving"],
                "family": case["family"],
                "policy": label,
                "time_s": duration,
                "censored": not term,
                "guard_s": env.guard_s,
                "stop": env.hold_reason,
                "writes": writes,
                "end_mm": env.truth[-1].tolist(),
                **(
                    {"entry_brake": pulse_policy.entry_brake}
                    if getattr(pulse_policy, "leftward_entry_brake", False)
                    else {}
                ),
                **(
                    {"pulse_entry": pulse_policy.pulse_entry}
                    if getattr(pulse_policy, "prefer_ready_pulse", False)
                    else {}
                ),
                **(
                    {"response_views": pulse_policy.wrist_response.readings}
                    if getattr(pulse_policy, "wrist_response", None) is not None
                    else {}
                ),
                **(
                    {"onset_tick": pulse_policy.release_displacement.triggered}
                    if getattr(pulse_policy, "release_displacement", None) is not None
                    else {}
                ),
                "last_supported_xy_mm": (
                    env.last_contact_xy.tolist()
                    if env.last_contact_xy is not None
                    else None
                ),
                "true_guard_s": env.first_true_guard,
                "stop_s": env.stop_time,
                "patch_crossed": bool(env.patch_crossed),
                "nudge_state": env.nudge_state,
                **(
                    pulse_policy.guard_approach.report()
                    if getattr(pulse_policy, "guard_approach", None) is not None
                    else {}
                ),
                **(
                    {
                        "pulse_tick": env.pulse_start,
                        "low_ticks": env.low_ticks,
                        "latched_low": bool(env.latched_low),
                    }
                    if isinstance(env, PulseEnv)
                    else {}
                ),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--per-cell", type=int, default=8)
    p.add_argument("--horizon", type=float, default=60.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", action="append", default=[], metavar="NAME=CHECKPOINT")
    p.add_argument("--measured-domain", action="store_true")
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument(
        "--baseline-preparation",
        type=int,
        nargs=2,
        metavar=("ROLL", "PITCH"),
        choices=(-1, 0, 1),
        help="empty-tray preparation for the built-in baselines",
    )
    a = p.parse_args()
    single_pulse = a.split in PULSE_SPLITS
    if a.baseline_preparation is not None and (a.skip_baselines or not single_pulse):
        p.error("baseline preparation requires built-in baselines in a pulse split")
    controllers = [v.split("=", 1) for v in a.policy]
    labels = (
        []
        if a.skip_baselines
        else (["fixed", "rule", "pulse-rule"] if single_pulse else ["fixed", "rule"])
    ) + [s for s, _ in controllers]
    if not labels or len(labels) != len(set(labels)):
        p.error("specify distinct policies")
    if a.per_cell < 1 or a.horizon <= 0 or a.workers < 1:
        p.error("positive count, horizon and worker count required")
    manifest = list(cases(a.split, a.per_cell, a.horizon, a.measured_domain))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "cases": manifest,
        "controllers": {
            s: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for s, path in controllers
        },
        "labels": labels,
    }
    if a.baseline_preparation is not None:
        meta["baseline_preparation"] = a.baseline_preparation
    meta_file = a.out.with_suffix(".manifest.json")
    prior = set()
    if meta_file.exists():
        if json.loads(meta_file.read_text()) != meta:
            p.error("existing evaluation uses different scenarios or checkpoints")
        if a.out.exists():
            for line in a.out.read_text().splitlines():
                row = json.loads(line)
                prior.add((row["id"], row["policy"]))
    else:
        if a.out.exists():
            p.error("missing manifest for existing results")
        meta_file.write_text(json.dumps(meta) + "\n")
    tasks = [
        (case, label)
        for case in manifest
        for label in labels
        if (case["id"], label) not in prior
    ]
    with (
        concurrent.futures.ProcessPoolExecutor(
            a.workers,
            initializer=init_worker,
            initargs=(controllers, single_pulse, a.baseline_preparation),
        ) as pool,
        a.out.open("a") as f,
    ):
        for row in pool.map(run_one, tasks, chunksize=1):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
    print(f"{len(prior) + len(tasks)} outcomes: {a.out}", flush=True)


if __name__ == "__main__":
    main()
