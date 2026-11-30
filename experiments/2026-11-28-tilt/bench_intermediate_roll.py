"""Measure the intermediate positive roll excursion on an empty fan already at the working pose."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from intermediate_roll import CUTOFF, ROOT, excursion
from left_paired_control import limited_goals
from rest_angle_pulse import MiddleRightPulse
from run_left_paired import Sample, read_pair, write_step

from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from hardware.wrist_response import start_camera


def measure_sequence(bus, camera, pose, limits, q_ref, pitch_ref, pitch_goal, rows):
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
    roll_cal = bus.calibration["wrist_roll"]
    pulse = MiddleRightPulse(pitch_goal, np.zeros(2))
    if (
        not roll_cal.range_min
        <= pulse.brake_goal
        < pulse.raise_goal
        <= roll_cal.range_max
    ):
        raise ValueError("滚转指令超出校准范围")
    started = time.monotonic()
    deadline = started
    anchor = enc[1]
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
            or not 2080 <= enc[0] <= 2104
            or abs(enc[1] - anchor) > 1
        ):
            raise RuntimeError(f"双腕持位或回读异常 {enc}, {current}")
        xy = np.zeros(2)
        goals = limited_goals(pulse, elapsed, xy, now, enc, current)
        sample = Sample(now, pulse.phase, current, enc, camera[-1][0], xy)
        write_step(
            bus,
            sample,
            goals,
            anchor,
            lambda: check_arm(bus, limits),
            direct_roll_max=pulse.raise_goal,
            direct_roll_min=pulse.brake_goal,
        )
        rows.append((elapsed, now, pulse.phase, *enc, *current, *goals))
        if elapsed >= 3.0:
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


def run(bus, camera, out):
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
            measure_sequence(bus, camera, q, limits, q_ref, pitch, hold, rows)
        except BaseException as exc:
            fault = str(exc) or type(exc).__name__
            raise
        finally:
            if rows:
                t, clock, phase, raw, pitch_raw, goal, pg, written, pw = map(
                    np.asarray, zip(*rows, strict=True)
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
                    start_pose=q,
                    start_hold=q + bias,
                )
                result = summarize(t, phase, raw, bracket)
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
    args = parser.parse_args()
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
            run(bus, camera, args.output)
        finally:
            frames = list(camera)
            if frames:
                stamps, gray = zip(*frames, strict=True)
                np.savez_compressed(args.output / "side.npz", host_s=stamps, gray=gray)


if __name__ == "__main__":
    main()
