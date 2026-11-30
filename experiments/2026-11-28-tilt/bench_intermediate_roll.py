"""Measure the intermediate positive roll excursion on an empty fan already at the working pose."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from intermediate_roll import CUTOFF, ROOT, excursion
from left_paired_control import limited_goals
from right_handle_pulse import MeasuredCounterRoll
from rest_angle_pulse import MiddleRightPulse, MiddleVisualBrake
from run_left_paired import Sample, read_pair, write_step

from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from hardware.wrist_response import start_camera


def measure_sequence(
    bus, camera, pose, limits, q_ref, pitch_ref, pitch_goal, rows, replay=None, brake_on_goal=None, counter_roll=False
):
    enc = read_pair(bus, "Present_Position")
    goals = read_pair(bus, "Goal_Position")
    if (
        np.max(np.abs(pose - q_ref)) > 0.65
        or abs(np.sum((pose - q_ref)[1:4])) > 0.19
        or enc[0] not in (2089, 2090)
        or abs(enc[1] - pitch_ref) > 1
        or not np.array_equal(goals, [2093, pitch_goal])
    ):
        raise RuntimeError(
            f"空载起点与参考不符，实测 {pose}，双腕读数 {enc}，目标 {goals}"
        )
    anchor = int(enc[1])
    roll_cal = bus.calibration["wrist_roll"]
    pulse = MiddleRightPulse(pitch_goal, np.zeros(2))
    if brake_on_goal is not None:
        pulse.raise_goal = brake_on_goal
    roll_min, roll_max = pulse.brake_goal, pulse.raise_goal
    if counter_roll:
        roll_min = 2076
    if replay is not None:
        roll_min = 2075
        pitch_cal = bus.calibration["wrist_flex"]
        if (
            not pitch_cal.range_min
            <= anchor - 37
            < anchor + 2
            <= pitch_cal.range_max
        ):
            raise ValueError("俯仰指令超出校准范围")
        pulse = MiddleVisualBrake(replay["origin"], anchor, pitch_goal)
    if not roll_cal.range_min <= roll_min < roll_max <= roll_cal.range_max:
        raise ValueError("滚转指令超出校准范围")
    started = time.monotonic()
    deadline = started
    counter = MeasuredCounterRoll(brake_on_goal, 0.) if counter_roll else None
    while True:
        now = time.monotonic()
        elapsed = now - started
        if not camera or now - camera[-1][0] > 0.35:
            raise RuntimeError("侧相机画面中断")
        if now - deadline > 0.10:
            raise RuntimeError("控制周期中断")
        enc = read_pair(bus, "Present_Position")
        current = read_pair(bus, "Goal_Position")
        if (
            not np.array_equal(current, goals)
            or not (2078 if replay is not None else 2080) <= enc[0] <= 2104
            or abs(enc[1] - anchor) > (12 if replay is not None else 1)
        ):
            raise RuntimeError(f"双腕持位或回读异常 {enc}, {current}")
        xy = np.zeros(2)
        stamp = now
        if replay is not None:
            i = max(0, np.searchsorted(replay["receipt"], elapsed, side="right") - 1)
            xy, stamp = replay["xy"][i], replay["frame"][i]
        if counter is None:
            if brake_on_goal is not None and current[0] >= brake_on_goal:
                pulse.deadline = 0.0
            goals = limited_goals(pulse, elapsed, xy, stamp, enc, current)
            phase = pulse.phase
        else:
            roll_target = counter.command(elapsed, enc[0], current[0])
            goals = current + [np.clip(roll_target - current[0], -2, 2), 0]
            phase = counter.phase
        sample = Sample(now, phase, current, enc, camera[-1][0], xy)
        write_step(
            bus,
            sample,
            goals,
            anchor,
            lambda: check_arm(bus, limits),
            direct_roll_max=roll_max,
            direct_roll_min=roll_min,
            countergrade=replay is not None,
        )
        rows.append((elapsed, now, phase, *enc, *current, *goals, stamp, *xy))
        if elapsed >= (4.0 if replay is not None else 3.0):
            break
        # Keep the maximum write rate at 30 Hz even after a delayed read.
        deadline = now + 1 / 30
        time.sleep(max(0.0, deadline - time.monotonic()))


def summarize(t, phase, raw, bracket):
    brake = np.flatnonzero(phase == "brake")
    peak = int(raw.max())
    reversal = np.flatnonzero((np.arange(len(raw)) > np.argmax(raw)) & (raw < peak))
    full = (
        t[0] < 0.04
        and t[-1] >= 3.0
        and np.all(np.diff(t) > 0)
        and np.max(np.diff(t)) <= 0.10
    )
    area = excursion(t, raw) if t[0] < 0.04 and t[-1] >= CUTOFF else None
    delay = (
        float(t[reversal[0]] - t[brake[0]]) if len(brake) and len(reversal) else None
    )
    end = raw[t >= t[-1] - 0.35]
    ok = (
        full
        and area is not None
        and bracket[0] < area < bracket[1]
        and delay is not None
        and delay >= 0
        and phase[-1] == "hold"
        and len(end) >= 4
        and np.ptp(end) == 0
        and end[-1] in (2089, 2090)
    )
    return {
        "start": int(raw[0]),
        "peak": peak,
        "final": int(raw[-1]),
        "positive_count_s": area,
        "reverse_command_s": float(t[brake[0]]) if len(brake) else None,
        "measured_reversal_s": float(t[reversal[0]]) if len(reversal) else None,
        "command_to_reversal_s": delay,
        "complete": bool(full),
        "passed": bool(ok),
    }


def middle_camera_replay():
    with np.load(ROOT / "nov30-middle-real.npz") as z:
        start = z["action_start_host_s"]
        active = ~np.isin(z["phase"], ["baseline", "observe"])
        baseline = z["phase"] == "baseline"
        fresh = np.r_[True, np.diff(z["frame_host_s"]) > 0] & np.isfinite(
            z["xy_mm"]
        ).all(axis=1)
        take = active & fresh
        origin = np.median(z["xy_mm"][baseline & fresh], axis=0)
        return dict(
            origin=origin,
            receipt=np.r_[-1.0, z["host_s"][take] - start],
            frame=np.r_[-1.0, z["frame_host_s"][take] - start],
            xy=np.vstack([origin, z["xy_mm"][take]]),
        )


def run(bus, camera, out, replay=None, brake_on_goal=None, counter_roll=False):
    with np.load(ROOT / "nov30-countergrade-empty.npz") as ref:
        q_ref = ref["start_pose"][0]
        pitch = int(ref["pitch_anchor"])
        hold = int(ref["pitch_hold"])
    known = json.loads((ROOT / "nov30-intermediate-roll.json").read_text())["holdout"]
    bracket = [
        known["nov30-direct-right-real"][0]["observed_count_s"],
        min(
            known[key][0]["observed_count_s"]
            for key in ("nov30-direct-extended-real", "nov30-countergrade-real")
        ),
    ]
    results = []
    for i in range(3):
        rows = []
        q, bias, limits = held_reference(bus)
        fault = None
        try:
            if brake_on_goal is None:
                measure_sequence(bus, camera, q, limits, q_ref, pitch, hold, rows, replay)
            else:
                measure_sequence(bus, camera, q, limits, q_ref, pitch, hold, rows, brake_on_goal=brake_on_goal, counter_roll=counter_roll)
        except BaseException as exc:
            fault = str(exc) or type(exc).__name__
            raise
        finally:
            if rows:
                t, clock, phase, raw, pitch_raw, goal, pg, written, pw, stamp, x, y = (
                    map(np.asarray, zip(*rows, strict=True))
                )
                np.savez_compressed(
                    out / f"sequence-{i + 1}.npz",
                    t=t,
                    host_s=clock,
                    phase=phase,
                    present=raw,
                    pitch_present=pitch_raw,
                    goal=goal,
                    pitch_goal=pg,
                    written=written,
                    pitch_written=pw,
                    input_stamp=stamp,
                    input_xy=np.c_[x, y],
                    start_pose=q,
                    start_hold=q + bias,
                )
                result = summarize(t, phase, raw, bracket)
                if brake_on_goal is not None:
                    reverse = result["measured_reversal_s"]
                    end = t >= t[-1] - 0.35
                    result.update(
                        brake_on_goal=brake_on_goal, counter_roll=counter_roll,
                        min_roll=int(raw.min()),
                        passed=bool(result["complete"] and reverse is not None
                                    and reverse >= 0 and raw.max() > raw[0]
                                    and (not counter_roll or raw.min() <= 2085)
                                    and np.ptp(raw[end]) == 0 and raw[-1] in (2089, 2090)
                                    and np.all(written[end] == 2093) and np.all(pw == hold)),
                    )
                if replay is not None:
                    roll_start = np.flatnonzero(
                        np.char.startswith(phase, "counter-drive")
                    )
                    tip_start = np.flatnonzero(np.char.endswith(phase, "-tip"))
                    tail = t >= t[-1] - 0.35
                    roll_moved = np.flatnonzero(raw <= raw[0] - 3)
                    tip_moved = np.flatnonzero(pitch_raw <= pitch_raw[0] - 3)
                    returned = (
                        np.all(abs(pitch_raw[tail] - pitch) <= 1)
                        and np.ptp(pitch_raw[tail]) == 0
                        and np.all(written[tail] == 2093)
                        and np.all(pw[tail] == hold)
                    )
                    for axis, trigger, moved in (
                        ("roll", roll_start, roll_moved),
                        ("pitch", tip_start, tip_moved),
                    ):
                        result[f"{axis}_trigger_s"] = (
                            float(t[trigger[0]]) if len(trigger) else None
                        )
                        result[f"{axis}_response_s"] = (
                            float(t[moved[0]]) if len(moved) else None
                        )
                        returned = (
                            returned
                            and len(trigger)
                            and len(moved)
                            and moved[0] >= trigger[0]
                        )
                    result.update(
                        roll_min=int(raw.min()),
                        pitch_min=int(pitch_raw.min()),
                        pitch_final=int(pitch_raw[-1]),
                        passed=bool(
                            result["passed"]
                            and returned
                            and t[-1] >= 4
                            and 2078 <= raw.min()
                            and pitch - pitch_raw.min() <= 12
                        ),
                    )
            else:
                result = {"passed": False, "complete": False}
            if fault is not None:
                result.update(passed=False, error=fault)
            results.append(result)
            (out / "result.json").write_text(
                json.dumps(
                    {"observed_bracket": bracket, "runs": results},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if not result["passed"]:
            raise RuntimeError("本次空测未同时复现中间行程和稳定回位")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="新建空载采集目录")
    parser.add_argument(
        "--visual-brake",
        action="store_true",
        help="空扇面回放中间行程的实测球心，触发双腕制动",
    )
    parser.add_argument("--brake-on-goal", type=int, choices=(2101, 2102, 2103, 2104, 2105),
                        help="固定俯仰，从预加载起动，滚转目标到达所选计数时立即反向")
    parser.add_argument("--counter-roll", action="store_true", help="用已实测的 2076 反向目标越过中立位，再恢复持位")
    args = parser.parse_args()
    if args.counter_roll and args.brake_on_goal is None:
        parser.error("--counter-roll requires --brake-on-goal")
    if args.brake_on_goal and args.visual_brake:
        parser.error("提前制动空测需要固定俯仰")
    cfg = json.loads((ROOT.parents[1] / "hardware/my_follower_park.json").read_text())
    bus = SOFollower(
        SOFollowerRobotConfig(
            id=cfg["robot_id"],
            port=cfg["port_by_id"],
            use_degrees=True,
            disable_torque_on_disconnect=False,
        )
    ).bus
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        bus.connect()
        stack.callback(bus.disconnect, False)
        held_reference(bus)
        camera = start_camera(stack, CAMERAS["side"])
        time.sleep(0.8)
        try:
            run(
                bus,
                camera,
                args.output,
                middle_camera_replay() if args.visual_brake else None,
                args.brake_on_goal,
                args.counter_roll,
            )
        finally:
            frames = list(camera)
            if frames:
                stamps, gray = zip(*frames, strict=True)
                np.savez_compressed(args.output / "side.npz", host_s=stamps, gray=gray)


if __name__ == "__main__":
    main()
