"""Compare fixed hold and velocity feedback using real empty-fan wrists and a virtual ball."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import time

import numpy as np

from continuous_hil import held_wrist_start
from hardware.init_tray import check_arm
from hardware.release_trial import CAMERAS
from hardware.temperature import SOFollower, SOFollowerRobotConfig
from hardware.wrist_response import start_camera
from retention_screen import brake_target, contact_fits, launches
from rolling_bias_transfer import ROOT, ball_interval, tray_grade
from run_left_paired import AXES, Sample, read_pair, write_step
from sim.fan_tray import BALL_STOP_RADIUS_MM, edge_radius


def camera_schedule():
    with np.load(ROOT / "nov30-right-return-real.npz") as z:
        active = ~np.isin(z["phase"], ["observe", "baseline"])
        frame = z["frame_host_s"][active]
        delay = z["host_s"][active] - frame + .04
        noise = z["xy_mm"][active] - np.median(z["xy_mm"][active], axis=0)
    return delay, noise, np.r_[True, np.diff(frame) > 0]


def run(bus, side, out, launch, mode, contact_fit, horizon=60.):
    q, bias, limits, start, hold = held_wrist_start(bus)
    for axis, low, high in zip(AXES, [2076, 2314], [2106, 2354], strict=True):
        calibration = bus.calibration[axis]
        if not calibration.range_min <= low < high <= calibration.range_max:
            raise ValueError(f"{axis} 目标超过校准范围")
    contact = contact_fits()[contact_fit]
    pos, speed = map(np.asarray, launches()[launch])
    grade = tray_grade(q)
    delay, noise, fresh = camera_schedule()
    stamps, path = [0.], [pos.copy()]
    samples = []
    guard = fall = None
    started = False
    writes = tick = 0
    previous, expected = start, hold
    result = dict(launch=launch, mode=mode, contact_fit=contact_fit, horizon_s=horizon,
                  start_counts=start.tolist(), hold_counts=hold.tolist(), pose_deg=q.tolist(),
                  hold_goal_deg=(q+bias).tolist(), initial_mm=pos.tolist(), initial_mm_s=speed.tolist(),
                  stop_radius_mm=BALL_STOP_RADIUS_MM)
    with (out / "trace.csv").open("x") as fp:
        table = csv.writer(fp)
        table.writerow("elapsed_s frame_s seen_right_mm seen_tip_mm right_mm tip_mm right_mm_s tip_mm_s roll pitch roll_goal pitch_goal roll_requested pitch_requested".split())
        began = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                elapsed = now - began
                if not side or now - side[-1][0] > .35:
                    raise RuntimeError("侧视中断")
                dt = elapsed - stamps[-1]
                if dt > .10:
                    raise RuntimeError("控制周期超时")
                check_arm(bus, limits)
                enc = read_pair(bus, "Present_Position")
                goal = read_pair(bus, "Goal_Position")
                if not np.array_equal(goal, expected):
                    raise RuntimeError("持位指令已改变")
                if not 2078 <= enc[0] <= 2104 or abs(enc[1]-start[1]) > 12:
                    raise RuntimeError("腕部编码器超限")
                pos, speed = ball_interval(pos, speed, previous, enc, start, grade, contact, dt=dt/4)
                stamps.append(elapsed)
                path.append(pos)
                i = tick % len(delay)
                if fresh[i]:
                    frame = max(0., elapsed - delay[i])
                    if not samples or frame > samples[-1][0]:
                        j = max(0, np.searchsorted(stamps, frame, side="right")-1)
                        k = min(j+1, len(path)-1)
                        alpha = (frame-stamps[j])/max(stamps[k]-stamps[j], 1e-9)
                        seen = path[j] + alpha*(path[k]-path[j]) + noise[i]
                        samples = [s for s in samples if s[0] >= frame-.24]
                        samples.append((frame, seen))
                frame, seen = samples[-1]
                if guard is None and np.linalg.norm(seen) >= BALL_STOP_RADIUS_MM:
                    guard = elapsed
                if np.linalg.norm(pos) > 1000*edge_radius(np.arctan2(pos[1], pos[0]))-10:
                    fall = elapsed
                target = goal
                if (mode == "brake" and guard is None and fall is None and elapsed < horizon
                        and len(samples) >= 3 and frame-samples[0][0] >= .12):
                    desired, started = brake_target(samples, start, enc, goal, started, .37)
                    target = goal + np.clip(desired-goal, -2, 2).astype(int)
                    if np.any(target != goal):
                        write_step(bus, Sample(now, "retention", goal, enc, frame, seen), target,
                                   start[1], lambda: check_arm(bus, limits), retention=True)
                        writes += 1
                table.writerow((elapsed, frame, *seen, *pos, *speed, *enc, *goal, *target))
                previous, expected = enc, target
                if fall is not None or elapsed >= horizon:
                    result["outcome"] = "virtual_fall" if fall is not None else "observation_limit"
                    break
                tick += 1
                time.sleep(max(0, now+1/30-time.monotonic()))
        except BaseException as exc:
            result["outcome"] = str(exc) or type(exc).__name__
            raise
        finally:
            result.update(observed_s=stamps[-1], first_guard_s=guard, virtual_fall_s=fall,
                          command_changes=writes, last_verified_goal=expected.tolist())
            (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--launch", choices=launches(), required=True)
    parser.add_argument("--mode", choices=["fixed", "brake"], required=True)
    parser.add_argument("--contact-fit", choices=contact_fits(), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((ROOT.parents[1]/"hardware/my_follower_park.json").read_text())
    bus = SOFollower(SOFollowerRobotConfig(id=cfg["robot_id"], port=cfg["port_by_id"],
                     use_degrees=True, disable_torque_on_disconnect=False)).bus
    with ExitStack() as stack:
        bus.connect()
        stack.callback(bus.disconnect, False)
        side = start_camera(stack, CAMERAS["side"])
        time.sleep(.8)
        print(run(bus, side, args.output, args.launch, args.mode, args.contact_fit))


if __name__ == "__main__":
    main()
