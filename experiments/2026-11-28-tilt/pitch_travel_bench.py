"""Measure downward tip travel and return, with optional simultaneous roll on the empty tray."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from continuous_wrist_catch import ROOT
from right_handle_pulse import PitchTravel, RightHandlePulse
from run_left_paired import Sample, read_pair, write_step

from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from hardware.wrist_response import start_camera


def measure(bus, camera, folder, return_floor, latch_counts, correct_return, paired):
    q, bias, limits = held_reference(bus)
    start = read_pair(bus, "Present_Position")
    hold = read_pair(bus, "Goal_Position")
    with np.load(ROOT / "nov30-handle-adjacent-real.npz") as previous:
        delta = q - previous["launch_q_deg"]
    if (
        max(abs(delta)) > 0.65
        or abs(sum(delta[1:4])) > (0.29 if correct_return else 0.19)
        or start[0] not in (2089, 2090)
        or abs(start[1] - 2344) > (2 if correct_return else 1)
        or not np.array_equal(hold, [2093, 2319])
    ):
        raise ValueError(f"空载起始姿态不符 {q} {start} {hold}")
    cal = bus.calibration["wrist_flex"]
    if cal.range_min > 2314 or cal.range_max < 2354:
        raise ValueError("腕俯仰超出校准范围")
    began = time.monotonic()
    expected = hold.copy()
    pitch = PitchTravel(start[1], hold[1], return_floor, latch_counts, correct_return)
    controller = RightHandlePulse([9.0, -3.0], start[1], hold[1]) if paired else None
    rows = []
    return_target = 2344 if correct_return else start[1]
    if paired and (
        bus.calibration["wrist_roll"].range_min > 2082
        or bus.calibration["wrist_roll"].range_max < 2106
    ):
        raise ValueError("腕滚转超出校准范围")
    until = 6.0 if correct_return else 4.0
    try:
        while True:
            now = time.monotonic()
            age = now - began
            if (
                not camera
                or now - camera[-1][0] > 0.35
                or (rows and age - rows[-1][0] > 0.1)
            ):
                raise RuntimeError("侧视或控制周期超时")
            enc = read_pair(bus, "Present_Position")
            goal = read_pair(bus, "Goal_Position")
            if (
                not np.array_equal(goal, expected)
                or (not paired and abs(enc[0] - start[0]) > 2)
                or not 2078 <= enc[0] <= 2104
                or not start[1] - 5 <= enc[1] <= 2357
            ):
                raise RuntimeError(f"本轮目标或编码器超界 {enc} {goal}")
            if controller is None:
                target = np.array([hold[0], pitch.target(age, enc[1])])
            else:
                target = controller.command(age, age, controller.initial, enc, goal)
            nxt = goal + np.clip(target - goal, -2, 2)
            write_step(
                bus,
                Sample(now, "pitch", goal, enc, now, np.zeros(2)),
                nxt,
                start[1],
                lambda: check_arm(bus, limits),
                tip_pulse=True,
                right_handle=paired,
            )
            rows.append((age, *enc, *goal, *nxt))
            expected = nxt
            if age >= until:
                break
            time.sleep(max(0, now + 1 / 30 - time.monotonic()))
    finally:
        if rows:
            data = np.asarray(rows)
            np.savez_compressed(
                folder / "response.npz",
                t=data[:, 0],
                encoder=data[:, 1:3].astype(int),
                goal=data[:, 3:5].astype(int),
                written=data[:, 5:].astype(int),
                start=start,
                hold=hold,
                return_floor=return_floor,
                latch_counts=latch_counts,
                correct_return=correct_return,
                paired=paired,
                launch_q_deg=q,
                launch_hold_goal_deg=q + bias,
            )
    rise = data[:, 2] > 2346
    late = data[:, 0] >= until - 0.6
    result = {
        "start": start.tolist(),
        "peak_pitch": int(max(data[:, 2])),
        "last": enc.tolist(),
        "first_over_2346_s": float(data[rise, 0][0]) if rise.any() else None,
        "returned": bool(
            np.all(abs(data[late, 2] - return_target) <= 1)
            and np.all(abs(data[late, 1] - start[0]) <= 1)
            and np.all(data[late, 5:] == hold)
        ),
    }
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--return-floor", type=int, choices=range(2314, 2320), default=2319
    )
    parser.add_argument("--latch-counts", type=int, choices=(1, 3, 4), default=1)
    parser.add_argument("--correct-return", action="store_true")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.paired and (
        not args.correct_return or args.latch_counts != 3 or args.return_floor != 2314
    ):
        parser.error(
            "paired mode requires the measured 2314 return floor, 3-count latch and corrected return"
        )
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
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
        camera = start_camera(stack, CAMERAS["side"])
        time.sleep(0.8)
        measure(
            bus,
            camera,
            folder,
            args.return_floor,
            args.latch_counts,
            args.correct_return,
            args.paired,
        )
