"""Evaluate lateral start and braking with measured SO101 wrist hysteresis in RGB simulation."""

import argparse
import json
from pathlib import Path
from wrist_pair_mujoco import episode, BalanceEnv
import numpy as np
from hardware.wrist_pair import WristPairPredictor, COUNT_DEG, ACCEL_PER_DEG

BLOCK = 5
REPLAN_TICKS = 2


class ShootingRoll(WristPairPredictor):
    """Roll trajectory search at the 30 Hz command cadence; pitch uses existing predictor."""

    def __init__(self, *args):
        super().__init__(*args)
        self.prev_encoder = None
        self.dir = 0
        self.until = 0
        self.ref = None
        self.rng = np.random.default_rng(9841)
        self.prev_plan = None
        self.kick_start = None
        self.launch_encoder = None
        self.finished_kick = False

    def observe(self, pos, fresh, tick, enc):
        if (
            self.prev_encoder is not None
            and abs(enc[0] - self.prev_encoder) > 0.45 * COUNT_DEG
        ):
            self.dir = np.sign(enc[0] - self.prev_encoder)
        self.prev_encoder = enc[0]
        super().observe(pos, fresh, tick, enc)

    def target_deg(self, enc, cmd, setpoint_right_mm=0):
        answer = super().target_deg(enc, cmd, setpoint_right_mm)
        if setpoint_right_mm and not self.finished_kick:
            if self.kick_start is None:
                self.kick_start = self.tick
                self.launch_encoder = enc[0]
            if (
                self.tick - self.kick_start < 0.55
                and abs(enc[0] - self.launch_encoder) < COUNT_DEG
                and abs(self.state[0, 0] - setpoint_right_mm) > 4
            ):
                answer[0] = (
                    np.clip(
                        (self.launch_encoder - self.hold[0]) / COUNT_DEG
                        - np.sign(setpoint_right_mm) * 16,
                        self.low[0],
                        self.high[0],
                    )
                    * COUNT_DEG
                )
                return answer
            self.finished_kick = True
        if self.ref != setpoint_right_mm or self.tick >= self.until:
            self.ref = setpoint_right_mm
            n = 360
            choices = np.array([-20, -16, -13, -9, -5, 0, 5, 9, 13, 16, 20])
            plans = self.rng.choice(choices, size=(n, 7))
            if self.prev_plan is not None:
                plans[:50] = self.prev_plan
                for i in range(1, 50):
                    plans[i, self.rng.integers(0, 7)] = self.rng.choice(choices)
                plans[50:100, :-1] = self.prev_plan[1:]
            goal = cmd[0] / COUNT_DEG
            encoder = plateau = (enc[0] - self.hold[0]) / COUNT_DEG
            direction = self.dir
            level = (self.level[0] - self.hold[0]) / COUNT_DEG
            pos, vel, res = self.state[:, 0]
            cost = np.zeros(n)
            dt = 1 / 30
            pos = pos + vel / 30
            for i in range(7 * BLOCK):
                requested = np.clip(plans[:, i // BLOCK], self.low[0], self.high[0])
                goal = goal + np.clip(
                    requested - goal, -0.18 / COUNT_DEG, 0.18 / COUNT_DEG
                )
                register = np.floor(goal + 1e-9)
                gap = register - plateau
                sign = np.sign(gap)
                fire = abs(gap) + 1e-7 >= np.where(sign == direction, 10, 15)
                next_plateau = np.where(
                    fire, register - np.where(sign > 0, 6, -10), plateau
                )
                direction = np.where(fire, sign, direction)
                accel = -ACCEL_PER_DEG * (encoder - level) * COUNT_DEG + np.clip(
                    res, -35, 35
                )
                pos = pos + dt * vel + 0.5 * dt**2 * accel
                vel = vel + dt * accel
                # One sample delayed, first-order measured joint movement.
                encoder = encoder + 0.66 * (plateau - encoder)
                plateau = next_plateau
                error = pos - setpoint_right_mm
                cost += dt * (
                    error**2 + (0.19 * vel) ** 2 + 0.025 * (encoder - level) ** 2
                )
            cost += 0.55 * (error**2 + (0.4 * vel) ** 2 + 0.20 * (encoder - level) ** 2)
            best = np.argmin(cost)
            self.prev_plan = plans[best].copy()
            self.command = self.prev_plan[0] * COUNT_DEG
            self.until = self.tick + (REPLAN_TICKS - 0.01) / 30
        answer[0] = np.clip(
            self.command, self.low[0] * COUNT_DEG, self.high[0] * COUNT_DEG
        )
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).with_name("real_211746.npz")
    with np.load(source) as z:
        q, hold = z["home_deg"], z["hold_goal_deg"]
        zero = z["physical_zero_cm"] / 100
        camera = z["centroid_homography"], float(z["centroid_w_offset_cm"])
        cadence = np.resize(np.r_[True, np.diff(z["frame_s"]) > 0], 312)
    env = BalanceEnv(
        tray="fan",
        wrist_model="my_follower",
        measured_mount=True,
        session_center=source,
        light_model=False,
        image_hw=(480, 640),
    )
    cases = [
        ("nominal", [0, 0], [0, 0], [0, 0], 1, 0.065),
        ("measured-shift", [-2.1, -0.28], [0, 0], [0, 0], 1, 0.065),
        ("one-count-grade", [1.0, 0], [0, 0], [0.088, -0.088], 2, 0.055),
        ("opposite-grade", [-1.0, 0], [0, 0], [-0.088, 0.088], 2, 0.075),
        ("drifting", [0, 1], [2, -1], [0, 0], 1, 0.06),
    ]
    rows = []
    try:
        for label, start, speed, grade, latency, response in cases:
            for step in (8, -8):
                result = episode(
                    env,
                    (q, hold),
                    zero,
                    q[[4, 3]],
                    start,
                    speed,
                    np.array(grade),
                    True,
                    camera,
                    cadence,
                    latency=latency,
                    response=response,
                    marked_hold=hold,
                    lateral_step_mm=step,
                    roll_onset=True,
                    predictor=ShootingRoll,
                )
                rows.append(
                    dict(
                        case=label,
                        start_mm=start,
                        speed_mm_s=speed,
                        grade_deg=grade,
                        latency_frames=latency,
                        response=response,
                        setpoint_mm=step,
                        **result,
                    )
                )
    finally:
        env.close()
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
