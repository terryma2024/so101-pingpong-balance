"""Drive the simulated rolling ball with real empty-fan wrist encoders and delayed observations."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM
from continuous_wrist_catch import (
    ContinuousCatch,
    HandleRestartCatch,
    settings,
    trial_settings,
)
from right_return_score import score
from rolling_bias_transfer import ROOT, ball_interval, tray_grade
from run_left_paired import Sample, read_pair, write_step
from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from hardware.wrist_response import start_camera


def held_wrist_start(bus):
    q, bias, limits = held_reference(bus)
    start = read_pair(bus, "Present_Position")
    hold = read_pair(bus, "Goal_Position")
    with np.load(ROOT / "nov30-middle-visual-real.npz") as z:
        ref = z["launch_q_deg"]
    if (
        max(abs(q - ref)) > 0.65
        or abs(sum((q - ref)[1:4])) > 0.19
        or start[0] not in (2089, 2090)
        or abs(start[1] - 2344) > 1
        or not np.array_equal(hold, [2093, 2319])
    ):
        raise RuntimeError(f"空测起始姿态不符 {q}, {start}, {hold}")
    return q, bias, limits, start, hold


def run(
    bus,
    side,
    out,
    initial,
    capture=False,
    contact_release=None,
    handle_brake=False,
    paired_restart=False,
    counter_dwell=None,
):
    q, bias, limits, start, hold = held_wrist_start(bus)
    for axis, lo, hi in (
        ("wrist_roll", 2076, 2106),
        (
            "wrist_flex",
            min(2307, start[1] - 37) if paired_restart else start[1] - 37,
            2354 if paired_restart else start[1] + 2,
        ),
    ):
        cal = bus.calibration[axis]
        if not cal.range_min <= lo < hi <= cal.range_max:
            raise RuntimeError("舵机校准范围不足")
    cfg, motors = settings()
    options = trial_settings(cfg) if capture else cfg["selected"]
    if counter_dwell is not None:
        options["counter_dwell"] = counter_dwell
    controller = HandleRestartCatch if paired_restart else ContinuousCatch
    policy = controller(
        initial, start, hold, motors, handle_brake=handle_brake, **options
    )
    contact_release = contact_release or cfg["heldout_release"]
    if contact_release == "nov30-paired-hold-real":
        contact = json.loads((ROOT / "nov30-paired-hold-real.json").read_text())["fit_on_this_release"]["contact"]
    elif contact_release == "nov30-finish-real":
        contact = json.loads((ROOT / "nov30-handle-transfer.json").read_text())[
            "fitted"
        ]["contact"]
    else:
        contact = cfg["fitted"][contact_release]["contact"]
    grade = tray_grade(q)
    with np.load(ROOT / "nov30-right-return-real.npz") as z:
        active = ~np.isin(z["phase"], ["observe", "baseline"])
        trace = z["phase"] != "baseline" if capture else active
        receipt = z["host_s"][trace] - z["action_start_host_s"]
        frame = z["frame_host_s"][trace] - z["action_start_host_s"] - 0.04
        noise = z["xy_mm"][trace] - np.median(z["xy_mm"][active], axis=0)
    center = np.array(
        json.loads((ROOT / "nov30-middle-real.json").read_text())["center_mm"]
    )
    rows = []
    positions = [initial.copy()]
    clocks = [0.0]
    speed = np.zeros(2)
    previous = start.copy()
    expected = hold.copy()
    reason = "time"
    began = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            elapsed = now - began
            if not side or now - side[-1][0] > 0.35:
                raise RuntimeError("侧视中断")
            enc = read_pair(bus, "Present_Position")
            goal = read_pair(bus, "Goal_Position")
            if not np.array_equal(goal, expected):
                raise RuntimeError("双腕持位指令变化")
            if not 2078 <= enc[0] <= 2104 or abs(enc[1] - start[1]) > 12:
                raise RuntimeError("双腕编码器超限")
            dt = elapsed - clocks[-1]
            if dt > 0.10:
                raise RuntimeError("控制周期超时")
            pos, speed = ball_interval(
                positions[-1], speed, previous, enc, start, grade, contact, dt=dt / 4
            )
            clocks.append(elapsed)
            positions.append(pos)
            i = max(0, np.searchsorted(receipt, elapsed, side="right") - 1)
            j = int(np.clip(np.searchsorted(clocks, frame[i]) - 1, 0, len(clocks) - 2))
            alpha = np.clip(
                (frame[i] - clocks[j]) / max(1e-9, clocks[j + 1] - clocks[j]), 0, 1
            )
            obs = positions[j] + alpha * (positions[j + 1] - positions[j]) + noise[i]
            check_arm(bus, limits)
            if max(np.linalg.norm(obs), np.linalg.norm(pos)) >= BALL_STOP_RADIUS_MM:
                reason = "virtual_position"
            target = goal
            if reason == "time" and elapsed < 10.4:
                desired = policy.command(elapsed, frame[i], obs, enc, goal)
                target = goal + np.clip(desired - goal, -2, 2)
                write_step(
                    bus,
                    Sample(now, policy.phase, goal, enc, now, obs),
                    target,
                    start[1],
                    lambda: check_arm(bus, limits),
                    direct_roll_min=2076,
                    direct_roll_max=2106,
                    countergrade=True,
                    right_handle=paired_restart and policy.paired is not None,
                    counter_roll=counter_dwell is not None and policy.paired is not None,
                )
            rows.append(
                (
                    elapsed,
                    frame[i] + 0.04,
                    "observe" if capture and elapsed >= 10.4 else policy.phase,
                    *obs,
                    *pos,
                    *speed,
                    *enc,
                    *goal,
                    *target,
                )
            )
            previous, expected = enc, target
            if reason != "time" or elapsed >= (15.4 if capture else 10.4):
                break
            time.sleep(max(0, now + 1 / 30 - time.monotonic()))
    except BaseException as exc:
        reason = str(exc) or type(exc).__name__
        raise
    finally:
        if rows:
            fields = list(zip(*rows, strict=True))
            t, ft, phase = map(np.asarray, fields[:3])
            seen, truth, velocity, enc, goal, written = [
                np.array(fields[i : i + 2]).T for i in range(3, 15, 2)
            ]
            result = score(
                dict(
                    host_s=np.r_[-1.0, t],
                    frame_host_s=np.r_[-1.0, ft],
                    phase=np.concatenate([["baseline"], phase]),
                    xy_mm=np.vstack([initial + center, seen + center]),
                    present=np.r_[start[0], enc[:, 0]],
                    reason=reason,
                ),
                0,
                center,
            )
            tail = (t >= 8.4) & (phase != "observe")
            passive = phase == "observe"
            hold_confirmed = bool(
                passive.any() and np.all(goal[passive] == hold + [2, 0])
            )
            passive_r = (
                float(np.linalg.norm(truth[passive], axis=1).max())
                if passive.any()
                else None
            )
            passive_v = (
                float(np.linalg.norm(velocity[passive], axis=1).max())
                if passive.any()
                else None
            )
            if tail.any():
                tr = float(np.linalg.norm(truth[tail], axis=1).max())
                tv = float(np.linalg.norm(velocity[tail], axis=1).max())
            else:
                tr = tv = None
            result.update(
                reason=reason,
                paired_start_s=policy.paired_start if paired_restart else None,
                end_hold_confirmed=hold_confirmed,
                handle_trigger_s=policy.handle_pitch.trigger_s
                if policy.handle_pitch
                else None,
                passive_radius_mm=passive_r,
                passive_speed_mm_s=passive_v,
                virtual_tail_radius_mm=tr,
                virtual_tail_speed_mm_s=tv,
                success=bool(
                    result["success"]
                    and tr is not None
                    and tr <= 6
                    and tv < 3
                    and (
                        not capture
                        or (
                            hold_confirmed
                            and t[-1] >= 15.4
                            and passive_r <= 6
                            and passive_v < 3
                        )
                    )
                ),
                enc_min=enc.min(axis=0).tolist(),
                enc_max=enc.max(axis=0).tolist(),
                end_counts=enc[-1].tolist(),
            )
            np.savez_compressed(
                out / "response.npz",
                t=t,
                frame_s=ft,
                phase=phase,
                seen_mm=seen,
                true_mm=truth,
                velocity_mm_s=velocity,
                encoder=enc,
                goal=goal,
                written=written,
                launch_q_deg=q,
                launch_hold_goal_deg=q + bias,
                start=start,
                hold=hold,
                center=center,
                initial_mm=initial,
                capture=capture,
                paired_restart=paired_restart,
                handle_brake=handle_brake,
                contact=contact,
                contact_release=contact_release,
                stop_radius_mm=BALL_STOP_RADIUS_MM,
                counter_dwell_s=-1. if counter_dwell is None else counter_dwell,
                reason=reason,
            )
            (out / "result.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--handle-brake", action="store_true")
    ap.add_argument("--paired-restart", action="store_true")
    ap.add_argument("--counter-dwell", type=float, choices=(.4, .55, .7, .9, 1.2))
    ap.add_argument("--right-mm", type=float, default=9.0)
    ap.add_argument("--tip-mm", type=float, default=0.0)
    ap.add_argument(
        "--contact-release", choices=(*settings()[0]["fitted"], "nov30-finish-real", "nov30-paired-hold-real")
    )
    args = ap.parse_args()
    if args.counter_dwell is not None and not args.paired_restart:
        ap.error("--counter-dwell requires --paired-restart")
    if args.paired_restart and not args.handle_brake:
        ap.error("--paired-restart requires --handle-brake")
    if args.handle_brake and not args.capture:
        ap.error("--handle-brake requires --capture")
    if not -3.5 <= args.tip_mm <= 3.5:
        ap.error("--tip-mm must be within the scored release region [-3.5, 3.5]")
    if not 7 <= args.right_mm <= 11:
        ap.error("--right-mm must be within the scored release region [7, 11]")
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT.parents[1] / "hardware/my_follower_park.json").read_text())
    bus = SOFollower(
        SOFollowerRobotConfig(
            id=cfg["robot_id"],
            port=cfg["port_by_id"],
            use_degrees=True,
            disable_torque_on_disconnect=False,
        )
    ).bus
    with ExitStack() as stack:
        bus.connect()
        stack.callback(bus.disconnect, False)
        side = start_camera(stack, CAMERAS["side"])
        time.sleep(0.8)
        run(
            bus,
            side,
            args.output,
            np.array([args.right_mm, args.tip_mm]),
            args.capture,
            args.contact_release,
            args.handle_brake,
            args.paired_restart,
            args.counter_dwell,
        )


if __name__ == "__main__":
    main()
