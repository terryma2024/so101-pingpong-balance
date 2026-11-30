"""Run the measured left-placement pitch pulse on the already held, preloaded fan."""

import argparse
import json
import threading
import time
import tkinter as tk
from functools import partial
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM
from center_predictive_control import CenterPredictiveCatch, CenterRoundTrip, TipDriftRoundTrip
from center_step_control import CenterBrakeProbe, CenterStep
import matched_center_trial as matched
from continuous_wrist_catch import (
    ContinuousCatch, HandleRestartCatch, settings as continuous_settings,
    trial_settings, verify_placed_release,
)
from rest_angle_pulse import CountergradeReturn, DirectRightPulse, MiddleRightPulse, MiddleVisualBrake, RestAnglePulse, RightReturn, match_empty_start
from left_paired_control import LeftPairedControl, limited_goals
from wrist_silhouette import SessionBallObserver

from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS, Stream, Trial, save_capture
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig

ROOT = Path(__file__).resolve().parent
AXES = ("wrist_roll", "wrist_flex")


class Sample(NamedTuple):
    host_s: float
    phase: str
    goal: np.ndarray
    encoder: np.ndarray
    frame_s: float
    xy: np.ndarray


def placed(xy):
    return -17 <= xy[0] <= -9 and 1 <= xy[1] <= 11 and np.linalg.norm(xy) < 18


def catch_placement(xy):
    return -12 <= xy[0] <= -7 and abs(xy[1]) <= 4


def fresh_wrist(streams):
    now = time.monotonic()
    for stream in streams.values():
        if stream.error or stream.latest is None or now - stream.latest[0] > 0.25:
            raise RuntimeError(f"{stream.name} 相机数据过期或采集失败")
    return streams["wrist"].latest


def wait_for_placement(streams, observer, health, target, in_target, title, *, radius_mm=None, half_widths=None, display_zero=None):
    window = tk.Tk()
    window.title(title)
    tk.Label(window, text="在绿色标记内静止松手，手移开后按 Enter。放不稳按 Esc。", font=("Sans", 16)).pack()
    label = tk.Label(window)
    label.pack()
    status = tk.StringVar()
    tk.Label(window, textvariable=status, font=("Sans", 16)).pack()
    center = tuple(np.rint(observer.pixel(target)).astype(int))
    outline = None
    if half_widths is not None:
        corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * half_widths
        outline = np.rint([observer.pixel(target + corner) for corner in corners]).astype(np.int32)
    elif radius_mm is not None:
        angles = np.linspace(0., 2*np.pi, 48, endpoint=False)
        offsets = radius_mm * np.column_stack((np.cos(angles), np.sin(angles)))
        outline = np.rint([observer.pixel(target + offset) for offset in offsets]).astype(np.int32)
    accepted = False
    fault = None
    next_health = 0.0

    def check(event=None):
        nonlocal accepted, fault, next_health
        try:
            if time.monotonic() >= next_health:
                health()
                next_health = time.monotonic() + 2
            _, frame, detection = fresh_wrist(streams)
            xy, circle = observer.observe(frame, detection)
            if event is not None:
                if in_target(xy):
                    accepted = True
                    window.quit()
                return
            display = frame.copy()
            if outline is None:
                cv2.circle(display, center, 8, (0, 255, 0), 2)
            else:
                cv2.polylines(display, [outline], True, (0, 255, 0), 1, cv2.LINE_AA)
            if circle is None:
                status.set("等待球")
            else:
                cv2.circle(display, tuple(np.rint(circle[:2]).astype(int)), 3, (255, 255, 255), -1)
                shown = xy if display_zero is None else xy - display_zero
                hint = "位置合适"
                if not in_target(xy):
                    offset = np.asarray(target) - xy
                    axis = int(np.argmax(abs(offset) / half_widths)) if half_widths is not None else int(np.argmax(abs(offset)))
                    direction = (("左", "右"), ("柄", "尖"))[axis][int(offset[axis] > 0)]
                    hint = f"请向{direction}移约 {abs(offset[axis]):.1f} mm"
                status.set(f"向右 {shown[0]:+.1f} mm，向尖 {shown[1]:+.1f} mm。{hint}")
            label.photo = tk.PhotoImage(data=cv2.imencode(".ppm", display)[1].tobytes(), format="PPM")
            label.configure(image=label.photo)
            window.after(75, check)
        except Exception as exc:  # noqa: BLE001 - propagate Tk callback exceptions to the control thread
            fault = exc
            window.quit()

    window.bind("<Return>", check)
    window.bind("<KP_Enter>", check)
    window.bind("<Escape>", lambda _: window.quit())
    window.protocol("WM_DELETE_WINDOW", window.quit)
    window.after(80, check)
    try:
        window.mainloop()
    finally:
        window.destroy()
    if fault is not None:
        raise fault
    if not accepted:
        raise RuntimeError("放球窗口已关闭")


def baseline_and_review(sample, side, out, health, in_target=placed):
    time.sleep(0.6)
    end = time.monotonic() + 3
    positions = []
    while time.monotonic() < end:
        health()
        positions.append(sample("baseline").xy)
        time.sleep(0.04)
    initial = np.median(positions, axis=0)
    if not in_target(initial) or np.max(np.linalg.norm(positions - initial, axis=1)) > 2:
        raise RuntimeError("放球位置或静止基线超出范围")
    end = time.monotonic() + 120
    next_picture = 0.0
    while time.monotonic() < end:
        health()
        if np.linalg.norm(sample("baseline").xy - initial) > 2:
            raise RuntimeError("等待侧视核对时球已移动")
        if (out / "path-reviewed").exists():
            return initial
        if time.monotonic() >= next_picture:
            frames = side.snapshot(time.monotonic() - 1.2)
            if len(frames) < 6:
                raise RuntimeError("侧视基线缺帧")
            images = [cv2.imdecode(frames[i][1], cv2.IMREAD_COLOR) for i in (0, len(frames) // 2, -1)]
            tmp = out / "clearance-next.jpg"
            if not cv2.imwrite(str(tmp), np.vstack(images)):
                raise OSError("无法保存侧视画面")
            tmp.replace(out / "clearance.jpg")
            next_picture = time.monotonic() + 2
        time.sleep(0.05)
    raise RuntimeError("侧视核对超时")


def read_pair(bus, register):
    return np.array([bus.read(register, axis, normalize=False, num_retry=2) for axis in AXES])


def write_step(bus, sample, goals, launch_pitch, health, center_step=False, tip_pulse=False, direct_roll_max=None, countergrade=False, *, direct_roll_min=None, right_handle=False, counter_roll=False, retention=False):
    if retention:
        in_range = 2076 <= goals[0] <= 2106 and 2314 <= goals[1] <= 2354
    elif right_handle:
        roll_min, roll_max = (2076, 2103) if counter_roll else (2082, 2106)
        in_range = roll_min <= goals[0] <= roll_max and 2314 <= goals[1] <= 2354
    elif countergrade:
        roll_min = 2076 if direct_roll_min is None else direct_roll_min
        roll_max = 2107 if direct_roll_max is None else direct_roll_max
        in_range = roll_min <= goals[0] <= roll_max and launch_pitch-37 <= goals[1] <= launch_pitch+2
    elif direct_roll_max is not None:
        roll_min = 2082 if direct_roll_min is None else direct_roll_min
        in_range = roll_min <= goals[0] <= direct_roll_max and goals[1] == sample.goal[1]
    elif tip_pulse:
        in_range = 2062 <= goals[0] <= 2096 and 2314 <= goals[1] <= 2354
    elif center_step:
        in_range = 2062 <= goals[0] <= 2096 and goals[1] == sample.goal[1]
    else:
        in_range = 2077 <= goals[0] <= 2102 and launch_pitch - 40 <= goals[1] <= launch_pitch
    if not in_range:
        raise RuntimeError("双腕目标超出本轮空载验证范围")
    if np.any(abs(goals - sample.goal) > 2) or np.any(abs(goals - sample.encoder) > [32, 42]):
        raise RuntimeError("双腕单步或跟踪误差超限")
    health()
    for i in (1, 0):
        if goals[i] != sample.goal[i]:
            axis, raw = AXES[i], int(goals[i])
            bus.write("Goal_Position", axis, raw, normalize=False, num_retry=2)
            if bus.read("Goal_Position", axis, normalize=False, num_retry=2) != raw:
                raise RuntimeError(f"{axis} 写入后读回不符")


def run(bus, streams, observer, ref, out, *, center_step=False, early_brake_probe=False, predictive=False, roundtrip=False, tip_pulse=False, matched_repeat=False, rest_pulse=False, already_placed=False, right_return=False, direct_right=False, supplemental=False):
    right_return = right_return or direct_right
    rest_pulse = rest_pulse or already_placed or right_return
    tip_pulse = tip_pulse or matched_repeat
    roundtrip = roundtrip or tip_pulse
    center_step = center_step or early_brake_probe or predictive or roundtrip or rest_pulse
    with np.load(ref) as archive:
        pulse_profile = str(archive.get("rest_pulse_profile", "original"))
        counter_dwell = pulse_profile == "counter-dwell-capture"
        paired_restart = counter_dwell or pulse_profile == "handle-restart-capture"
        if supplemental and not (paired_restart and already_placed and direct_right):
            raise ValueError("偏柄补充试验需要已放稳的球和双腕空测记录")
        handle_brake = paired_restart or pulse_profile == "continuous-handle-capture"
        continuous = handle_brake or pulse_profile == "continuous-capture"
        visual = continuous or pulse_profile == "middle-visual-brake"
        middle = pulse_profile == "direct-middle"
        countergrade = pulse_profile == "direct-countergrade"
        extended = pulse_profile == "direct-extended" or countergrade
        if direct_right != (pulse_profile in ("direct", "direct-middle", "direct-extended", "direct-countergrade", "middle-visual-brake", "continuous-capture", "continuous-handle-capture", "handle-restart-capture", "counter-dwell-capture")):
            raise ValueError("直接抬缘需要对应的空载实测配置")
        if rest_pulse and pulse_profile not in ("original", "short", "direct", "direct-middle", "direct-extended", "direct-countergrade", "middle-visual-brake", "continuous-capture", "continuous-handle-capture", "handle-restart-capture", "counter-dwell-capture"):
            raise ValueError("未知的空扇面滚转配置")
        short_pulse = pulse_profile == "short"
        samples = None
        if rest_pulse and (short_pulse or direct_right) and "rest_pose_samples" in archive:
            samples = tuple(archive[key] for key in ("rest_pose_samples", "rest_goal_samples", "rest_roll_samples"))
        level = archive["home_deg"]
        hold = archive["hold_goal_deg"]
        origin = np.array([archive["launch_roll_raw"], archive["pitch_launch_raw"]], dtype=int)
        preload = np.array([archive["hold_roll_raw"], archive["pitch_hold_raw"]], dtype=int)
    if matched_repeat and preload[1] != 2322:
        raise ValueError("定点复测需要俯仰预加载目标 2322")
    if right_return and (samples is None or not (short_pulse or direct_right)):
        raise ValueError("右侧回中需要相邻起始腕位的短滚转空测记录")
    q, bias, limits = held_reference(bus)
    health = partial(check_arm, bus, limits)
    if samples is not None:
        raw = bus.read("Present_Position", AXES[0], normalize=False, num_retry=2)
        level, hold, origin[0] = match_empty_start(*samples, q, q + bias, raw)
    if max(abs(q - level)) > 0.18 or max(abs(q + bias - hold)) > 0.10:
        raise ValueError("持位角度已变化")
    if rest_pulse:
        preload_ok = preload[0] == 2093 and (origin[0] == 2089 or (samples is not None and origin[0] == 2090))
        max_roll_goal = 2095 if short_pulse else 2093
        low, high = (2073, min(preload[1], origin[1]) - 1), (max_roll_goal, max(preload[1], origin[1]) + 1)
        if direct_right:
            low, high = (2082, low[1]), (2107 if extended else 2102, high[1])
        if middle:
            low, high = (MiddleRightPulse.brake_goal, low[1]), (MiddleRightPulse.raise_goal, high[1])
        if countergrade:
            low, high = (2076, origin[1]-37), (2107, origin[1]+2)
        if visual:
            low, high = (2076 if continuous else 2075, origin[1]-37), (2106, origin[1]+2)
        if paired_restart:
            low, high = (low[0], min(2314, low[1])), (high[0], 2354)
        launch_window = (origin[0], origin[0])
    elif center_step:
        preload_ok = abs(preload[0] - 2073) <= 1
        low, high = (2062, min(preload[1], origin[1]) - 1), (2096, max(preload[1], origin[1]) + 1)
        if tip_pulse:
            preload_ok = preload[0] == 2073 and preload[1] in (2322, 2334) and 2352 <= origin[1] <= 2355
            low, high = (2062, 2314), (2096, 2354)
        launch_window = (2079, 2081)
    else:
        preload_ok = np.array_equal(preload, [2097, origin[1] - 20])
        low, high = (2077, origin[1] - 40), (2102, origin[1])
        launch_window = (2088, 2092)
    if not preload_ok or not np.array_equal(read_pair(bus, "Goal_Position"), preload):
        raise ValueError("双腕预加载目标不符")
    enc = read_pair(bus, "Present_Position")
    if np.any(abs(enc - origin) > 1):
        raise ValueError("双腕起始编码器不符")
    for axis, lower, upper in zip(AXES, low, high, strict=True):
        cal = bus.calibration[axis]
        if not cal.range_min <= lower < upper <= cal.range_max:
            raise ValueError(f"{axis} 校准范围不足")

    with np.load(ROOT / "nov30-short-boost-real.npz") as reference:
        center = np.median(reference["xy_mm"][reference["phase"] == "baseline"], axis=0)
    rows = []

    def sample(phase):
        host = time.monotonic()
        stamp, frame, det = fresh_wrist(streams)
        xy, _ = observer.observe(frame, det)
        encoder = read_pair(bus, "Present_Position")
        goal = read_pair(bus, "Goal_Position")
        row = Sample(host, phase, goal, encoder, stamp, xy)
        rows.append(row)
        if phase == "observe":
            return row
        if not np.isfinite(xy).all() or np.linalg.norm(xy - center) >= BALL_STOP_RADIUS_MM:
            raise RuntimeError(f"球心丢失或达到 {BALL_STOP_RADIUS_MM:g} mm 停止线")
        if tip_pulse and abs(encoder[1] - 2354) > 15:
            raise RuntimeError("俯仰超出空扇面试验行程")
        if np.any(abs(encoder - [enc[0], origin[1]]) > 20) or np.any(abs(encoder - goal) > [32, 42]):
            raise RuntimeError("双腕编码器超限")
        return row

    trial = Trial(stationary=True)
    stop = threading.Event()
    threads = [threading.Thread(target=s.acquire, args=(stop,), daemon=True) for s in streams.values()]
    reason = "time"
    try:
        for thread in threads:
            thread.start()
        time.sleep(2)
        if right_return:
            target_right = 8.0 if continuous and not paired_restart else 9.0
            target_tip = 0.0

            # Use the same bounds for Enter, the baseline, and the visible placement outline.
            if paired_restart:
                # Both recorded wrist trajectories replay throughout this placement box.
                target_right, target_tip = 8.5, -2.625
                half_widths = np.array([1.5, .875])
            elif continuous:
                half_widths = np.array([1., 2.])
            else:
                allowance = .5 if already_placed else 0.
                half_widths = np.array([2. + allowance, 3.5])
            target = center + [target_right, target_tip]

            def on_right(xy):
                if already_placed and paired_restart:
                    x, y = xy - center
                    return 7 <= x <= 11 and (-4.5 if supplemental else -3.5) <= y < 0
                return bool(np.all(abs(xy - target) <= half_widths))

            if not already_placed:
                wait_for_placement(streams, observer, health, target, on_right,
                                   "SO101 右侧放球 · 直接抬缘" if direct_right else "SO101 右侧回中",
                                   half_widths=half_widths, display_zero=center)
            initial = baseline_and_review(sample, streams["side"], out, health, on_right)
            if paired_restart:
                record_file = "nov30-counter-dwell-hil.npz" if counter_dwell else "nov30-paired-restart-hil.npz"
                with np.load(ROOT / record_file) as records:
                    verify_placed_release(records, initial - center, supplemental=supplemental)
        elif rest_pulse:
            with np.load(ROOT / "nov30-brake-release.npz") as data:
                after = (data["wrist_s"] >= 0) & (data["wrist_s"] <= 5)
                target = np.median(data["wrist_xy_mm"][after], axis=0)
            def near_rest_mark(xy):
                return np.linalg.norm(xy - target) <= 5
            if already_placed:
                # The operator placed the ball on the physical mark. Reuse either previously
                # accepted center region and measure displacement from this release's baseline.
                def center_region(xy):
                    return near_rest_mark(xy) or np.linalg.norm(xy) <= 6
                initial = baseline_and_review(sample, streams["side"], out, health, center_region)
            else:
                wait_for_placement(streams, observer, health, target, near_rest_mark,
                                   "SO101 中心短行程滚转", radius_mm=5)
                initial = baseline_and_review(sample, streams["side"], out, health, near_rest_mark)
        elif matched_repeat:
            wait_for_placement(streams, observer, health, matched.TARGET_MM, matched.in_target,
                               "SO101 中心起滚位置复测", radius_mm=matched.TOLERANCE_MM)
            initial = baseline_and_review(sample, streams["side"], out, health, matched.in_target)
            if not matched.in_target(rows[-1].xy):
                raise RuntimeError("侧视核对后球已离开目标区域")
        elif predictive:
            wait_for_placement(streams, observer, health, [-9.5, 0.], catch_placement,
                               "SO101 左侧放球 · 预测回中")
            initial = baseline_and_review(sample, streams["side"], out, health, catch_placement)
        elif center_step:
            initial = baseline_and_review(
                sample, streams["side"], out, health, lambda xy: np.linalg.norm(xy) <= 6
            )
        else:
            wait_for_placement(streams, observer, health, [-14., 7.], placed, "SO101 球心轮廓 · 双腕制动")
            initial = baseline_and_review(sample, streams["side"], out, health)
        pose, hold_bias, _ = held_reference(bus)
        launch = read_pair(bus, "Present_Position")
        if samples is not None:
            level, hold, origin[0] = match_empty_start(*samples, pose, pose+hold_bias, launch[0])
            launch_window = (origin[0], origin[0])
        if (
            abs(sum(pose[1:4] - level[1:4])) > 0.3
            or abs(pose[4] - level[4]) > 0.26
            or abs(launch[1] - origin[1]) > 2
            or not launch_window[0] <= launch[0] <= launch_window[1]
            or abs(launch[0] - enc[0]) > 2
        ):
            raise RuntimeError("带球起始姿态变化")
        if rest_pulse:
            if not np.array_equal(rows[-1].goal, preload) or abs(launch[1] - origin[1]) > 1:
                raise RuntimeError("放球后的持位状态与空扇面试验不符")
            if visual:
                pitch_cal = bus.calibration[AXES[1]]
                if not pitch_cal.range_min <= launch[1]-37 < launch[1]+2 <= pitch_cal.range_max:
                    raise ValueError("实测俯仰起点超出校准范围")
                if continuous:
                    cfg, motors = continuous_settings()
                    controller = HandleRestartCatch if paired_restart else ContinuousCatch
                    options = trial_settings(cfg)
                    if paired_restart:
                        options["verified_placement"] = True
                    if counter_dwell:
                        options["counter_dwell"] = 0.55
                    policy = controller(
                        initial - center, launch, preload, motors,
                        handle_brake=handle_brake, **options,
                    )
                else:
                    policy = MiddleVisualBrake(initial, launch[1], preload[1])
            elif countergrade:
                policy = CountergradeReturn(initial, origin[1], preload[1])
            elif middle:
                policy = MiddleRightPulse(preload[1], initial)
            elif direct_right:
                policy = DirectRightPulse(preload[1], initial, extended=extended)
            elif right_return:
                policy = RightReturn(initial, center, preload[1])
            else:
                policy = RestAnglePulse(preload[1], initial, short=short_pulse)
        elif predictive or early_brake_probe or roundtrip:
            if launch[0] != 2080 or preload[0] != 2073:
                raise RuntimeError("起始编码器或预加载目标与空载制动试验不同")
            if tip_pulse:
                if not 2352 <= launch[1] <= 2355:
                    raise RuntimeError("带球俯仰起点与空载测量不符")
                policy = TipDriftRoundTrip(initial, rows[-1].frame_s, launch[0], preload[1])
            elif early_brake_probe:
                policy = CenterBrakeProbe(*preload)
            else:
                policy_type = CenterRoundTrip if roundtrip else CenterPredictiveCatch
                policy = policy_type(initial, rows[-1].frame_s, launch[0], preload[1])
        elif center_step:
            policy = CenterStep(initial, rows[-1].frame_s, launch[0], preload[1])
        else:
            policy = LeftPairedControl(initial, rows[-1].frame_s, launch[0], origin[1])
        trial.marked = time.monotonic()
        (out / "activation-host-s").write_text(str(trial.marked))
        deadline = trial.marked
        previous_goals = preload
        while time.monotonic() - trial.marked < 10.4:
            row = sample(policy.phase)
            if not np.array_equal(row.goal, previous_goals):
                raise RuntimeError("双腕目标与上次读回不符")
            elapsed = time.monotonic() - trial.marked
            if elapsed >= 10.4:
                break
            if continuous:
                target = policy.command(
                    elapsed, row.frame_s - trial.marked - 0.04, row.xy - center, row.encoder, row.goal
                )
                goals = row.goal + np.clip(target - row.goal, -2, 2)
            else:
                goals = limited_goals(policy, elapsed, row.xy, row.frame_s, row.encoder, row.goal)
            if direct_right:
                lower = 2078 if (countergrade or visual) else (2080 if middle else 2081)
                if not lower <= row.encoder[0] <= (2104 if extended or middle or visual else 2102):
                    raise RuntimeError("直接抬缘编码器超出试验行程")
                if (countergrade or visual) and abs(row.encoder[1]-origin[1]) > 12:
                    raise RuntimeError("反向制动俯仰超出试验行程")
                if middle and abs(row.encoder[1]-launch[1]) > 1:
                    raise RuntimeError("固定俯仰超出中间行程空测范围")
                write_step(bus, row, goals, launch[1] if visual else origin[1], health, direct_roll_max=high[0],
                           countergrade=countergrade or visual, direct_roll_min=low[0],
                           right_handle=paired_restart and policy.paired is not None,
                           counter_roll=counter_dwell and policy.paired is not None)
            else:
                write_step(bus, row, goals, origin[1], health, center_step, tip_pulse)
            previous_goals = goals
            deadline = max(deadline + 1 / 30, time.monotonic() + 0.015)
            time.sleep(max(0, deadline - time.monotonic()))
    except BaseException as exc:
        reason = str(exc) or type(exc).__name__
        raise
    finally:
        try:
            if trial.marked is not None:
                end = time.monotonic() + 5
                while time.monotonic() < end:
                    try:
                        sample("observe")
                    except (RuntimeError, OSError) as exc:
                        print("只读观测中断", exc, flush=True)
                        time.sleep(max(0, end - time.monotonic()))
                        break
                    time.sleep(0.04)
        finally:
            stop.set()
            for thread in threads:
                if thread.is_alive():
                    thread.join(2)
            if rows:
                launch_state = {}
                if trial.marked is not None:
                    launch_state = {
                        "action_start_host_s": trial.marked,
                        "launch_q_deg": pose,
                        "launch_hold_goal_deg": pose + hold_bias,
                        "launch_roll_pitch_counts": launch,
                        "control_profile": pulse_profile,
                    }
                    if paired_restart:
                        launch_state["paired_start_s"] = np.nan if policy.paired_start is None else policy.paired_start
                goal, encoder = (np.stack([getattr(r, k) for r in rows]) for k in ("goal", "encoder"))
                np.savez_compressed(
                    out / "motor.npz",
                    host_s=[r.host_s for r in rows],
                    phase=[r.phase for r in rows],
                    goal=goal[:, 0],
                    present=encoder[:, 0],
                    pitch_goal=goal[:, 1],
                    pitch_present=encoder[:, 1],
                    frame_host_s=[r.frame_s for r in rows],
                    xy_mm=np.stack([r.xy for r in rows]),
                    reason=reason,
                    supplemental_placement=supplemental,
                    stop_radius_mm=BALL_STOP_RADIUS_MM, stop_center_mm=center,
                    observer="session_silhouette",
                    observer_weights=observer.weights,
                    observer_zero=observer.zero,
                    **launch_state,
                )
            print(reason, "samples", len(rows), flush=True)
            save_capture(
                out,
                streams,
                trial,
                ref,
                marker_source="activation" if trial.marked is not None else "unmarked",
            )
            if matched_repeat and trial.marked is not None and rows:
                with np.load(out / "motor.npz") as record:
                    evidence = matched.assess(record, trial.marked)
                evidence.update(launch_q_deg=pose.tolist(), hold_goal_deg=(pose + hold_bias).tolist(),
                                launch_roll_pitch_counts=launch.tolist(), hold_roll_pitch_counts=preload.tolist())
                (out / "launch-evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="本轮空载预加载后保存的 preloaded.npz")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--direct-right", action="store_true", help="从右侧静止松手后直接抬缘一次并制动")
    profiles.add_argument("--placed-direct-right", action="store_true", help="原地复用已松手的右侧球，重新核对静止基线、侧视和直接抬缘起始腕位")
    profiles.add_argument("--placed-right-return", action="store_true", help="复用已在右侧独立松手的球，复核新的只读基线后回中")
    profiles.add_argument("--right-return", action="store_true", help="独立右侧释放，按静止位置误差判断是否再次执行短滚转")
    profiles.add_argument("--placed-rest-angle-pulse", action="store_true", help="复用实物中心已松手的球，重新检查静止基线和侧视后执行同一次短滚转")
    profiles.add_argument("--rest-angle-pulse", action="store_true", help="从 2089 实测、2093 持位的静球姿态测一次滚转往返")
    profiles.add_argument("--matched-center-repeat", action="store_true", help="复现已记录的中心起滚位置，使用 2322 预加载和原双腕控制，保存只读起滚判定")
    profiles.add_argument("--tip-pulse-roundtrip", action="store_true", help="中心右移再返回，向尖漂移 1 mm 后执行一次实测抬尖脉冲")
    profiles.add_argument("--predictive-roundtrip", action="store_true", help="复用已松手的中心球，向右跟踪 6 mm 再回中")
    profiles.add_argument("--predictive-catch", action="store_true", help="从中心左侧静止释放，按视觉和编码器反馈预测滚转制动")
    profiles.add_argument(
        "--early-brake-probe", action="store_true", help="中心静止松手后复测空载验证的 0.20 秒制动时机"
    )
    profiles.add_argument(
        "--center-step", action="store_true", help="复用已确认手移开的中心静止放球，仅滚转右移再回中"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="新的采集目录，核对 clearance.jpg 后创建 path-reviewed"
    )
    parser.add_argument("--supplemental-placement", action="store_true", help="单列偏柄至 4.5 mm 的已放球试验，使用同样的逐拍回放和运动限制")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    observer = SessionBallObserver(
        json.loads((ROOT / "silhouette-calibration.json").read_text()),
        json.loads((ROOT / "silhouette-session.json").read_text()),
    )
    cfg = json.loads((ROOT.parents[1] / "hardware/my_follower_park.json").read_text())
    bus = SOFollower(
        SOFollowerRobotConfig(
            id=cfg["robot_id"], port=cfg["port_by_id"], use_degrees=True, disable_torque_on_disconnect=False
        )
    ).bus
    streams = {name: Stream(name, device) for name, device in CAMERAS.items()}
    args.out.mkdir(exist_ok=False)
    bus.connect()
    try:
        run(
            bus,
            streams,
            observer,
            args.reference,
            args.out,
            center_step=args.center_step,
            early_brake_probe=args.early_brake_probe,
            predictive=args.predictive_catch,
            roundtrip=args.predictive_roundtrip,
            tip_pulse=args.tip_pulse_roundtrip,
            matched_repeat=args.matched_center_repeat,
            rest_pulse=args.rest_angle_pulse,
            already_placed=args.placed_rest_angle_pulse or args.placed_right_return or args.placed_direct_right,
            right_return=args.right_return or args.placed_right_return,
            direct_right=args.direct_right or args.placed_direct_right,
            supplemental=args.supplemental_placement,
        )
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
