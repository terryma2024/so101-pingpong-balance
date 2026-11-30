"""Fit release-specific contact from encoders, then evaluate one continuous policy on independent dynamics."""

import argparse
import itertools
import json

import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM

from continuous_wrist_catch import ContinuousCatch, settings, trial_settings
from direct_return_screen import ROOT, tray_grade
from intermediate_release import load_roll, paths
from receding_return import advance, camera_trace
from rest_angle_pulse import MiddleVisualBrake
from right_return_score import score as wrist_score
from rolling_bias_transfer import score

RELEASES = (
    "nov30-direct-extended-real",
    "nov30-countergrade-real",
    "nov30-middle-real",
    "nov30-middle-visual-real",
)


def read(name):
    return json.loads((ROOT / name).read_text())


def fit(name):
    t, grade, frames, xy = load_roll(name)
    # The observed complete trajectory chooses an effective contact separately per release.
    # No release-specific contact parameters are provided to the deployed controller.
    params = np.array(
        list(
            itertools.product(
                np.arange(0.15, 1.16, 0.10),
                (0.0, 0.3, 0.6268, 0.9564),
                np.arange(-0.8, 1.21, 0.2),
                np.arange(-0.8, 1.21, 0.2),
            )
        )
    )
    rest_grade = float(np.linalg.norm(grade[0]))
    params = params[params[:, 0] >= rest_grade]
    best_error = np.inf
    best = None
    for batch in np.array_split(params, 12):
        predicted = paths(t, grade, batch)
        errors, _ = score(t, predicted, frames, xy)
        i = np.argmin(errors)
        if errors[i] < best_error:
            best_error = float(errors[i])
            best = batch[i].copy()
    return dict(
        contact=best.tolist(), rest_grade_deg=rest_grade, replay_rmse_mm=best_error
    )


def run_case(name, contact, camera, motors, cfg, offset=None):
    with np.load(ROOT / (name + ".npz")) as z:
        active = ~np.isin(z["phase"], ["observe", "baseline"])
        start = np.array([z["present"][active][0], z["pitch_present"][active][0]])
        hold = np.array([z["goal"][active][0], z["pitch_goal"][active][0]])
        pose = z["launch_q_deg"] if "launch_q_deg" in z else z["matched_empty_q_deg"]
        grade = tray_grade(pose)
        fresh = np.r_[True, np.diff(z["frame_host_s"]) > 0]
        origin = np.median(z["xy_mm"][fresh & (z["phase"] == "baseline")], axis=0)
    center = np.array(read("nov30-middle-real.json")["center_mm"])
    initial = origin - center if offset is None else np.array(offset)
    state = (
        start.astype(float),
        start.astype(float),
        hold.copy(),
        initial.copy(),
        np.zeros(2),
    )
    policy = (
        ContinuousCatch(initial, start, hold, motors, **cfg)
        if cfg is not None
        else MiddleVisualBrake(initial, start[1], hold[1])
    )
    stamps, noise = camera
    points = [initial.copy()]
    speeds = []
    arrived, seen, roll_log = [], [], []
    previous = -np.inf
    handoff = None
    reason = "time"
    for i in range(312):
        now = i / 30
        frame = stamps[i]
        if frame > previous:
            fractional = np.clip(frame * 30, 0, i)
            j = int(fractional)
            observed = (
                points[j]
                + (fractional - j) * (points[min(j + 1, i)] - points[j])
                + noise[i]
            )
            previous = frame
        enc = np.rint(state[0]).astype(int)
        if cfg is None:
            target = policy.targets(now, observed, frame, enc)
            moving = policy.roll_trigger is not None
        else:
            target = policy.command(now, frame, observed, enc, state[2])
            moving = policy.active
        if moving and handoff is None:
            handoff = now
        arrived.append(frame + 0.04)
        seen.append(observed + center)
        roll_log.append(enc[0])
        if np.linalg.norm(observed) >= BALL_STOP_RADIUS_MM:
            reason = "camera_position"
            break
        state = advance(state, target, start, grade, contact, motors)
        points.append(state[3].copy())
        speeds.append(np.linalg.norm(state[4]))
        if np.linalg.norm(state[3]) >= BALL_STOP_RADIUS_MM:
            reason = "position"
            break
        if not 2078 <= state[0][0] <= 2104 or abs(state[0][1] - start[1]) > 12:
            reason = "encoder"
            break
    tail = np.array(points)[252:]
    full = reason == "time"
    wrist = wrist_score(
        dict(
            frame_host_s=np.r_[-1.0, arrived],
            host_s=np.r_[-1.0, np.arange(len(seen)) / 30],
            xy_mm=np.vstack([initial + center, seen]),
            phase=np.array(["baseline"] + ["control"] * len(seen)),
            present=np.r_[start[0], roll_log],
            reason=reason,
        ),
        0,
        center,
    )
    r = float(np.linalg.norm(tail, axis=1).max()) if full else None
    v = float(max(speeds[251:])) if full else None
    return dict(
        start_mm=initial.tolist(),
        reason=reason,
        end_s=len(speeds) / 30,
        handoff_s=handoff,
        tail_radius_mm=r,
        tail_speed_mm_s=v,
        last_xy_mm=points[-1].tolist(),
        wrist_tail_radius_mm=wrist.get("tail_peak_radius_mm"),
        wrist_tail_speed_mm_s=wrist.get("tail_peak_speed_mm_s"),
        success=bool(
            full and handoff is not None and r <= 6 and v < 3 and wrist["success"]
        ),
    )


def run():
    fitted = {name: fit(name) for name in RELEASES}
    motors = [
        read("nov30-rebound-screen.json")["empty_fit_parameters"],
        read("servo-brake-transfer.json")["pitch"]["parameter"],
    ]
    camera = camera_trace("nov30-direct-right-real")
    other_camera = camera_trace("nov30-right-return-real")
    results = []
    for h, d in itertools.product((9, 15, 21), (0.06, 0.18, 0.40)):
        cfg = dict(horizon=h, damping=d, recover=False)
        cases = [
            run_case(name, fitted[name]["contact"], camera, motors, cfg)
            for name in RELEASES[:-1]
        ]
        success = sum(c["success"] for c in cases)
        full = sum(c["reason"] == "time" for c in cases)
        error = np.mean([float(np.linalg.norm(r["last_xy_mm"])) for r in cases])
        results.append(
            dict(
                config=cfg,
                train_success=success,
                train_complete=full,
                train_mean_final_radius_mm=float(error),
                cases=cases,
            )
        )
    chosen = min(
        results,
        key=lambda r: (
            -r["train_success"],
            -r["train_complete"],
            r["train_mean_final_radius_mm"],
        ),
    )
    cfg = dict(chosen["config"], recover=True)
    transfer = [
        run_case(
            RELEASES[-1],
            fitted[RELEASES[-1]]["contact"],
            other_camera,
            motors,
            cfg,
            offset,
        )
        for offset in (None, [7, -2], [9, 0], [11, 2])
    ]
    return dict(
        fitted=fitted,
        train_releases=RELEASES[:-1],
        heldout_release=RELEASES[-1],
        training=results,
        selected=cfg,
        training_with_recovery=[
            run_case(n, fitted[n]["contact"], camera, motors, cfg)
            for n in RELEASES[:-1]
        ],
        heldout=transfer,
        original_pulse_control=[
            run_case(
                RELEASES[-1],
                fitted[RELEASES[-1]]["contact"],
                other_camera,
                motors,
                None,
                case["start_mm"],
            )
            for case in transfer
        ],
        assumptions="Release-specific contact fits use measured wrist positions, calibrated launch grade and all active observed ball positions. Each 10.4 s closed-loop case starts from rest and simulates both servos, dry friction and camera delay/noise. Controller gets delayed ball positions, current goals and rounded encoders only. Select settings on three earlier dynamics, test on the separately fitted rebound dynamics with a different camera-noise trace. The hardware trajectory beyond the guard and the fitted contact at rest are unobserved.",
    )


def capture_transfer():
    config, motors = settings()
    camera = camera_trace("nov30-right-return-real")
    results = []
    for release in RELEASES:
        contact = config["fitted"][release]["contact"]
        for offset in ([7, -2], [9, 0], [11, 2]):
            result = run_case(
                release,
                contact,
                camera,
                motors,
                dict(config["selected"], capture=True),
                offset,
            )
            results.append(dict(release=release, **result))
    return results


def handle_transfer():
    source = "nov30-finish-real"
    config, motors = settings()
    measured_fit = fit(source)
    camera = camera_trace("nov30-right-return-real")
    contacts = {**config["fitted"], source: measured_fit}
    rows = []
    for release, model in contacts.items():
        offsets = (
            ([7.87, 1.97], [8, 0], [8, 1])
            if release == source
            else ([7.87, 1.97], [8, 0])
        )
        for offset in offsets:
            comparison = {
                key: run_case(
                    source,
                    model["contact"],
                    camera,
                    motors,
                    dict(trial_settings(config), handle_brake=enabled),
                    offset,
                )
                for key, enabled in (("original", False), ("handle", True))
            }
            rows.append(dict(release=release, initial_mm=offset, **comparison))
    return dict(
        source=source,
        fitted=measured_fit,
        comparison=rows,
        assumptions="The new contact fit uses all active frames of this release. Each comparison uses the same simulated initial posture, two wrist motors, contact and delayed observations. Transfer to new real releases is unverified.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--capture-transfer", action="store_true")
    modes.add_argument("--handle-transfer", action="store_true")
    args = parser.parse_args()
    result = (
        handle_transfer()
        if args.handle_transfer
        else (capture_transfer() if args.capture_transfer else run())
    )
    print(json.dumps(result, indent=2, allow_nan=False))
