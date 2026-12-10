"""Measure five loaded servos following small encoder offsets with an empty mounted fan."""
import argparse
from pathlib import Path
import time

import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

from hardware.init_tray import check_arm
from hardware.run_real import JOINTS, held_reference
from hardware.servo_play import LoadedPositionServo


def measure(bus, path):
    home, bias, limits = held_reference(bus)
    hold = home + bias
    servo = LoadedPositionServo.load("hardware/my_follower_loaded_play.json", JOINTS, hold, 2., .18,
                                    home=home, register_limit=5.)
    travel = np.array([(bus.calibration[j].range_max - bus.calibration[j].range_min) * 180 /
                       (bus.model_resolution_table[bus.motors[j].model]-1) for j in JOINTS])
    rows = []
    start = time.monotonic()
    def read(register):
        values = bus.sync_read(register, JOINTS, num_retry=2)
        return np.array([values[j] for j in JOINTS])

    def tick(desired, axis, phase, restore=False):
        stamp = time.monotonic()
        if len(rows) % 10 == 0:
            check_arm(bus, limits)
            if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
                raise RuntimeError("舵机已卸力")
        q = read("Present_Position")
        previous = read("Goal_Position")
        if not np.isfinite([q, previous]).all() or np.max(np.abs(previous-servo.goal)) > .19:
            raise RuntimeError("持位目标回读和上一拍写入不符")
        if restore:
            goal = servo.goal + np.clip(hold-servo.goal, -.18, .18)
        else:
            goal = servo.command(desired, q)
        if (np.any(abs(q-home) > 2.) or np.any(abs(goal-q) > 8.) or
                np.any(abs(goal-hold) > 5.) or np.any(abs(goal) > travel)):
            raise RuntimeError("空扇测量触发行程保护")
        bus.sync_write("Goal_Position", dict(zip(JOINTS, goal, strict=True)))
        servo.goal = goal.copy()
        rows.append((stamp-start, axis, phase, desired.copy(), q, previous, goal))
        time.sleep(max(0., 1/30-(time.monotonic()-stamp)))

    try:
        for axis, joint in enumerate(JOINTS):
            for phase, offset in enumerate((.5, -.5, 1.1, -1.1, 0.)):
                for distance in np.linspace(0. if phase == 0 else previous_offset, offset, 12):
                    desired = home.copy()
                    desired[axis] += distance
                    tick(desired, axis, phase)
                for _ in range(42):
                    tick(desired, axis, phase)
                previous_offset = offset
            print(joint, "五段测量完成", flush=True)
        for _ in range(60):
            tick(home, -1, -1, restore=True)
        print("已恢复初始持位指令", flush=True)
    finally:
        if rows:
            t, axis, phase, desired, q, readback, goals = zip(*rows, strict=True)
            np.savez(path, t=t, axis=axis, phase=phase, desired=desired, q=q, readback=readback,
                     goals=goals, home=home, hold=hold, joint_names=JOINTS)
            print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5122459-if00")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bus = SOFollower(SOFollowerRobotConfig(id="my_follower", port=args.port, use_degrees=True,
                                           disable_torque_on_disconnect=False)).bus
    bus.connect()
    try:
        measure(bus, args.output)
    finally:
        bus.disconnect(False)


if __name__ == "__main__":
    main()
