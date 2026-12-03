"""One recorded tip-lift waveform and a causal two-wrist retention policy for MuJoCo."""

from collections import deque

import numpy as np

from sim.retention_env import RetentionEnv
from sim.retention_feedback import INITIAL, Feedback

# Successive 30 Hz targets from nov30-middle-visual-real, including the return to 2315.
LOADED_PULSE = (2313, 2311, 2309, 2307, 2307, 2307, 2309, 2311, 2313, 2315)
# Trigger velocity, position gain, earliest time, radial clearance, velocity lead,
# early velocity mixing, roll gain, roll bias, pitch bias after pulse.
PARAMETERS = (
    "trigger_mm_s",
    "position_per_s",
    "wait_s",
    "clearance_mm",
    "lead_s",
    "early_velocity_fraction",
    "roll_gain_scale",
    "roll_bias_counts",
    "pitch_bias_counts",
)
START = np.array([5.0, 0.3, 0.10, 7.0, 0.32, 0.4, 1.0, 0.0, 0.0])
LOW = np.array([-30.0, -1.0, 0.0, 3.0, 0.22, 0.0, 0.4, -6.0, -5.0])
HIGH = np.array([25.0, 2.0, 0.30, 16.0, 0.52, 1.0, 2.2, 6.0, 6.0])


class PulseEnv(RetentionEnv):
    goal_low = (2076, 2307)

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        if self.goal[1] < RetentionEnv.goal_low[1]:
            self.hold_reason = "launch_window"
            self.stop_time = 0.0
        delay = int((options or {}).get("pitch_delay_ticks", 0))
        if delay not in (0, 1, 2):
            raise ValueError("expected pitch lag of zero, one or two ticks")
        self.pulse_start = None
        self.low_ticks = 0
        self.latched_low = False
        self.pitch_queue = deque([int(self.goal[1])] * delay)
        self.preparation = None
        if options and "empty_level_policy" in options:
            from sim.retention_level import choose_level

            recipe = choose_level(
                self.pose_grade,
                self.start,
                self.goal,
                self.motor,
                options["empty_level_policy"],
            )
            options = dict(options, **recipe)
        if (options or {}).get("step_high_empty_pitch") and self.start[1] >= 2351:
            options = dict(
                options,
                empty_wrist_directions=[0, 0],
                align_high_empty_pitch=False,
                empty_stepped_pitch=True,
            )
        shift_lift = (options or {}).get("align_high_empty_pitch", False)
        if options and (
            "empty_wrist_directions" in options
            or "empty_release_roll" in options
            or "empty_roll_waypoint" in options
            or "empty_release_pitch" in options
            or "empty_pitch_waypoint" in options
            or "empty_pitch_ready_gap" in options
            or options.get("empty_stepped_pitch")
            or "empty_pitch_lift_offset" in options
            or shift_lift
        ):
            from sim.retention_preposition import prepare_release

            empty_delay = options.get("empty_pitch_delay_ticks", delay)
            if not isinstance(empty_delay, (int, np.integer)) or empty_delay not in (
                0,
                1,
                2,
            ):
                raise ValueError("invalid empty pitch lag")
            if empty_delay != delay:
                self.pitch_queue = deque([int(self.goal[1])] * empty_delay)
            self.preparation = prepare_release(
                self,
                options.get(
                    "empty_wrist_directions",
                    (0, -1)
                    if shift_lift or "empty_pitch_lift_offset" in options
                    else (0, 0),
                ),
                LOADED_PULSE,
                options.get("empty_pitch_fit"),
                options.get("empty_pitch_retained", 1.0),
                options.get("empty_release_roll"),
                shift_lift,
                options.get("empty_release_pitch"),
                options.get("empty_stepped_pitch", False),
                options.get("empty_pitch_waypoint"),
                options.get("empty_pitch_ready_gap"),
                options.get("empty_pitch_lift_offset"),
                options.get("empty_roll_waypoint"),
            )
            if empty_delay != delay:
                self.pitch_queue = deque([int(self.goal[1])] * delay)
            info["preparation"] = self.preparation
        return self.obs(), info

    def _pulse_action(self, action, start_pulse):
        action = np.asarray(action, dtype=float).copy()
        pitch = int(self.goal[1])
        if start_pulse and self.hold_reason is None:
            if self.pulse_start is not None or pitch != 2315:
                raise ValueError("pulse requires a fresh release and predecessor 2315")
            self.pulse_start = self.tick
        phase = self.tick - self.pulse_start if self.pulse_start is not None else -1
        if 0 <= phase < len(LOADED_PULSE):
            target = LOADED_PULSE[phase]
        else:
            target = max(2314, pitch + int(np.rint(2 * np.clip(action[1], -1, 1))))
        action[1] = np.clip(target - pitch, -2, 2) / 2
        return action

    def _record_low_target(self):
        if self.goal[1] < 2314:
            self.low_ticks += 1
            self.latched_low |= self.hold_reason is not None

    def step(self, action, *, start_pulse=False):
        result = super().step(self._pulse_action(action, start_pulse))
        self._record_low_target()
        return result

    def _wrist_motion(self, new_goal):
        if self.pitch_queue:
            self.pitch_queue.append(new_goal[1])
            new_goal = np.array([new_goal[0], self.pitch_queue.popleft()])
        return super()._wrist_motion(new_goal)


class PulseController:
    def __init__(self, parameters):
        self.p = np.asarray(parameters, dtype=float)
        if self.p.shape != START.shape or not np.isfinite(self.p).all():
            raise ValueError("invalid pulse policy")
        gains = INITIAL.copy()
        gains[1] *= self.p[6]
        gains[10] = self.p[7]
        self.brake = Feedback(gains)
        self.frames = deque(maxlen=3)
        self.started = None
        self.tick = 0

    def step(self, obs):
        now = self.tick / 30
        pos = obs[:2] * 40
        velocity = obs[2:4] * 80
        stamp = now - obs[8]
        if not self.frames or stamp > self.frames[-1][0] + 1e-5:
            self.frames.append((stamp, pos.copy()))
        if len(self.frames) >= 2:
            old_stamp, old_pos = self.frames[0]
            interval = self.frames[-1][0] - old_stamp
            if interval >= 0.04:
                fast = np.clip((self.frames[-1][1] - old_pos) / interval, -180.0, 180.0)
                velocity = velocity + self.p[5] * (fast - velocity)
        updated = obs.copy()
        updated[2:4] = velocity / 80
        if self.started is not None:
            self.brake.p[11] = self.p[8]
        act = np.array(self.brake.step(updated), dtype=float)
        start = np.rint(obs[10:12] * 3 + [2089, 2344])
        pitch = round(start[1] + obs[7] * 32)
        request = max(2314, pitch + int(np.rint(2 * act[1])))
        if self.started is None:
            # Stage at the recorded predecessor without crossing the original limit.
            # Only the current camera estimate, frame age and encoder command enter this decision.
            approach = np.linalg.norm(pos + velocity * (self.p[4] + max(0.0, obs[8])))
            allowed = max(np.linalg.norm(pos), approach) < 40 - self.p[3]
            trigger = velocity[1] + self.p[1] * pos[1] > self.p[0]
            if pitch == 2315 and now >= self.p[2] and allowed and trigger:
                self.started = self.tick
            elif now < 0.35 or (allowed and trigger):
                request = 2315
        act[1] = np.clip(request - pitch, -2, 2) / 2
        self.tick += 1
        return act


# Release-stage roll commands use the existing actuator range on every tick.
LAUNCH_NAMES = (
    "launch_roll_offset",
    "launch_duration_s",
    "launch_roll_per_mm_s",
    "initial_unknown_clearance_mm",
    "roll_release_offset",
    "release_duration_s",
)
LAUNCH_START = np.r_[START, [10.0, 0.28, 0.16, 10.0, 3.0, 0.21]]
LAUNCH_LOW = np.r_[LOW, [-13.0, 0.06, -0.4, 3.0, -12.0, 0.03]]
LAUNCH_HIGH = np.r_[HIGH, [13.0, 0.55, 0.7, 18.0, 13.0, 0.50]]


class LaunchPulseController(PulseController):
    def __init__(self, parameters):
        v = np.asarray(parameters, dtype=float)
        if v.shape != LAUNCH_START.shape or not np.isfinite(v).all():
            raise ValueError("invalid release-stage policy")
        super().__init__(v[: len(START)].copy())
        self.launch = v[len(START) :]
        self.initial_goal = None

    def step(self, obs):
        tick = self.tick
        now = tick / 30
        age = float(obs[8])
        if self.initial_goal is None:
            self.initial_goal = round(2089 + obs[10] * 3 + obs[6] * 32)
        # Early frames can predate release. Reserve extra radial travel while the
        # velocity fit still includes the pre-release stationary observation.
        margin = self.p[3]
        if now - age < 0.18:
            self.p[3] += self.launch[3]
        action = super().step(obs)
        self.p[3] = margin
        if now < self.launch[1] + self.launch[5]:
            base = self.launch[0] if now < self.launch[1] else self.launch[4]
            normal_v = obs[2] * 80
            target = np.clip(
                self.initial_goal + base + self.launch[2] * normal_v, 2076, 2106
            )
            goal = round(2089 + obs[10] * 3 + obs[6] * 32)
            action[0] = np.clip(np.rint(target) - goal, -2, 2) / 2
        return action


ROBUST_NAMES = (
    "roll_drift_mm",
    "roll_x_gain_per_s",
    "roll_y_cross_gain_per_s",
    "quiet_speed_mm_s",
    "early_release_radius_mm",
)
ROBUST_START = np.r_[LAUNCH_START, [0.0, 0.36, 0.0, 5.0, 10.0]]
ROBUST_LOW = np.r_[LAUNCH_LOW, [-32.0, -1.0, -1.5, 1.0, 4.0]]
ROBUST_HIGH = np.r_[LAUNCH_HIGH, [32.0, 2.0, 1.5, 12.0, 16.0]]


def loaded_pulse_fits(start_pitch, measured_pitch):
    # Measured downward slack is 29 counts. Reserve two counts at each guard.
    return (
        abs(min(LOADED_PULSE) + 29 - start_pitch) + 2 <= 12
        and abs(min(LOADED_PULSE) - measured_pitch) + 2 <= 42
    )


class RobustPulseController(LaunchPulseController):
    def __init__(self, parameters):
        values = np.asarray(parameters, dtype=float)
        if values.shape != ROBUST_START.shape or not np.isfinite(values).all():
            raise ValueError("invalid robust pulse policy")
        super().__init__(values[: len(LAUNCH_START)].copy())
        self.robust = values[len(LAUNCH_START) :]
        self.brake.p[0] = self.robust[3]

    def step(self, obs):
        now = self.tick / 30
        age = float(obs[8])
        pos = obs[:2] * 40
        start_pitch = round(2344 + obs[11] * 3)
        measured_pitch = start_pitch + round(obs[5] * 12)
        count_ok = loaded_pulse_fits(start_pitch, measured_pitch)
        limited = not count_ok or (
            now - age < 0.15 and np.linalg.norm(pos) > self.robust[4]
        )
        margin = self.p[3]
        if limited:
            self.p[3] = 41.0
        # Allow the velocity brake to seek a stationary point away from the centre.
        # The cross-axis term can respond to an offset on the handle-tip transect.
        self.brake.p[10] = self.p[7] + self.brake.p[1] * (
            self.robust[1] * (pos[0] - self.robust[0])
            + self.robust[2] * pos[1]
            - self.brake.p[3] * pos[0]
        )
        action = super().step(obs)
        self.p[3] = margin
        if not count_ok and self.started is None:
            action[1] = 0.0
        return action
