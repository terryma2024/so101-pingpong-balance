"""Replay the previous release's timestamped handle drift to the pitch wrist on an empty fan."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
from continuous_wrist_catch import HandleDriftPitch, ROOT
from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS
from hardware.run_real import held_reference
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from hardware.wrist_response import start_camera
from run_left_paired import Sample, read_pair, write_step


def run(bus, side, out, paired_roll=False):
    q, bias, limits = held_reference(bus)
    start = read_pair(bus, "Present_Position")
    hold = read_pair(bus, "Goal_Position")
    with np.load(ROOT / "nov30-finish-real.npz") as z:
        level = z["launch_q_deg"]
        mask = ~np.isin(z["phase"], ["observe", "baseline"])
        stamps = z["host_s"][mask] - z["action_start_host_s"]
        exposures = z["frame_host_s"][mask] - z["action_start_host_s"] - 0.04
        center = json.loads((ROOT / "nov30-finish-real.json").read_text())["center_mm"]
        xy = z["xy_mm"][mask] - center
        phases = z["phase"][mask]
        roll_goals = z["goal"][mask]
        last_capture = stamps[np.flatnonzero(phases == "capture")[-1]]
    if (
        max(abs(q - level)) > 0.65
        or abs(sum((q - level)[1:4])) > 0.19
        or start[0] not in (2089, 2090)
        or abs(start[1] - 2344) > 1
        or not np.array_equal(hold, [2093, 2319])
    ):
        raise RuntimeError(f"空扇面起始姿态不符 {q}, {start}, {hold}")
    pitch = HandleDriftPitch(start[1], hold[1])
    began = time.monotonic()
    expected = hold.copy()
    rows = []
    try:
        while True:
            now = time.monotonic()
            t = now - began
            if (
                not side
                or now - side[-1][0] > 0.35
                or (rows and t - rows[-1][0] > 0.10)
            ):
                raise RuntimeError("侧视或控制周期超时")
            check_arm(bus, limits)
            enc = read_pair(bus, "Present_Position")
            goal = read_pair(bus, "Goal_Position")
            if (
                not np.array_equal(expected, goal)
                or not 2078 <= enc[0] <= 2104
                or (not paired_roll and abs(enc[0] - start[0]) > 1)
                or abs(enc[1] - start[1]) > 10
            ):
                raise RuntimeError("回读目标或实测腕位超限")
            i = max(0, np.searchsorted(stamps, t, side="right") - 1)
            target = pitch.target(t, exposures[i], xy[i, 1], phases[i], enc[1], hold[1])
            nxt = goal.copy()
            if paired_roll:
                target_roll = roll_goals[i] if t <= last_capture else hold[0]
                nxt[0] += int(np.clip(target_roll - goal[0], -2, 2))
            nxt[1] += int(np.clip(target - goal[1], -2, 2))
            write_step(
                bus,
                Sample(now, phases[i], goal, enc, now, xy[i]),
                nxt,
                start[1],
                lambda: check_arm(bus, limits),
                direct_roll_min=2076,
                direct_roll_max=2106,
                countergrade=True,
            )
            rows.append((t, *enc, *goal, *nxt))
            expected = nxt
            if t >= 5.4:
                break
            time.sleep(max(0, now + 1 / 30 - time.monotonic()))
    finally:
        if rows:
            data = np.asarray(rows)
            np.savez_compressed(
                out / "response.npz",
                t=data[:, 0],
                encoder=data[:, 1:3].astype(int),
                goal=data[:, 3:5].astype(int),
                written=data[:, 5:7].astype(int),
                start=start,
                hold=hold,
                launch_q_deg=q,
                launch_hold_goal_deg=q + bias,
                paired_roll=paired_roll,
                trigger_s=np.nan if pitch.trigger_s is None else pitch.trigger_s,
            )
    enc = data[:, 2]
    rise = np.flatnonzero(enc >= start[1] + 1)
    late = data[:, 0] >= 4.8
    result = dict(
        trigger_s=pitch.trigger_s,
        first_pitch_count_s=float(data[rise[0], 0]) if len(rise) else None,
        pitch_delta_range_counts=[int(enc.min() - start[1]), int(enc.max() - start[1])],
        final_pitch_count=int(enc[-1]),
        roll_range_counts=[int(data[:, 1].min()), int(data[:, 1].max())],
        paired_roll=paired_roll,
        finish_hold=expected.tolist(),
        passed=bool(
            pitch.trigger_s is not None
            and len(rise)
            and np.all(np.abs(enc[late] - start[1]) <= 1)
            and np.all(data[late, 5:7] == hold)
        ),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--paired-roll", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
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
        run(bus, side, args.output, args.paired_roll)
