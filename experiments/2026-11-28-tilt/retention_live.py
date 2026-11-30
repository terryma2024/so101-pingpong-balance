"""Apply the tested wrist brake to a hand-clear real-ball track."""

import csv
import time

import numpy as np

from hardware.init_tray import check_arm
from retention_screen import brake_target
from run_left_paired import AXES, Sample, read_pair, write_step
from sim.fan_tray import BALL_STOP_RADIUS_MM


class LiveBrake:
    def __init__(self, start, hold, output):
        self.start = start.copy()
        self.expected = hold.copy()
        self.started = False
        self.stopped = None
        self.first_stop_host_s = None
        self.last_tick = None
        self.changes = 0
        self.table = csv.writer(output)
        self.table.writerow("host_s wrist_host_s right_mm tip_mm roll pitch roll_goal pitch_goal roll_requested pitch_requested".split())

    def step(self, bus, limits, marker, wrist, side, now):
        if self.stopped is not None:
            return
        if wrist.first_guard is not None:
            self.stopped = f"球心达到 {BALL_STOP_RADIUS_MM:g} mm"
        elif wrist.first_missing is not None or side.first_missing is not None:
            self.stopped = "球心检出中断"
        elif self.last_tick is not None and now-self.last_tick > .10:
            self.stopped = "控制周期超时"
        elif now-marker > .25 and min(wrist.last, side.last) < now-.25:
            self.stopped = "相机帧过期"
        if self.stopped:
            self.first_stop_host_s = now
            return
        if (not wrist.samples or side.last < marker or side.last_seen is None
                or min(wrist.last, side.last) < now-.25):
            return
        self.last_tick = now
        enc = read_pair(bus, "Present_Position")
        goal = read_pair(bus, "Goal_Position")
        if not np.array_equal(goal, self.expected):
            raise RuntimeError("腕部持位指令已改变")
        if not 2078 <= enc[0] <= 2104 or abs(enc[1]-self.start[1]) > 12:
            raise RuntimeError("腕部编码器超限")
        frame, xy = wrist.samples[-1]
        target = goal
        if len(wrist.samples) >= 3 and frame-wrist.samples[0][0] >= .12:
            desired, self.started = brake_target(wrist.samples, self.start, enc, goal, self.started, .37)
            target = goal + np.clip(desired-goal, -2, 2).astype(int)
        if np.any(target != goal):
            def health():
                check_arm(bus, limits)
                if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
                    raise RuntimeError("腕部试验持位中断")
                if time.monotonic()-min(wrist.last, side.last) > .25:
                    raise RuntimeError("发令前相机帧已过期")
            write_step(bus, Sample(now, "retention", goal, enc, frame, xy), target,
                       self.start[1], health, retention=True)
            self.changes += 1
            self.expected = target
        self.table.writerow((now, frame, *xy, *enc, *goal, *target))
