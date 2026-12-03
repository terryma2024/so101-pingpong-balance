"""Camera-triggered single measured pitch waveform on top of the ordinary velocity brake."""

from collections import deque

import numpy as np

from sim.retention_feedback import Feedback
from sim.retention_forecast import fit_velocity
from sim.retention_pulse import LOADED_PULSE
from sim.retention_replan import (
    PositionOpening,
    PreparedReturnGate,
    ReleaseDisplacement,
    VisualReplan,
)
from sim.retention_wrist_response import WristResponse


class LateralStroke:
    """Two ordinary wrist targets after the camera sees an outward lateral roll."""

    def __init__(self, params, decision=None, first_look=False, roll_lead=None):
        values = np.asarray(params, dtype=float)
        if values.shape != (9,) or not np.isfinite(values).all():
            raise ValueError("invalid lateral stroke")
        self.radius, self.speed, self.ratio = values[:3]
        self.stages = values[3:].reshape(2, 3)
        if not (0 < self.radius < 40 and self.speed > 0 and self.ratio > 0):
            raise ValueError("invalid lateral stroke trigger")
        for duration, roll, pitch in self.stages:
            if not (
                duration.is_integer()
                and duration >= 1
                and abs(roll) <= 30
                and 2314 <= pitch <= 2354
            ):
                raise ValueError("invalid lateral stroke target")
        self.decision = decision
        self.first_look = first_look
        self.roll_lead = roll_lead
        if roll_lead is not None and not (
            np.isfinite(roll_lead) and 0 <= roll_lead <= 32
        ):
            raise ValueError("invalid outward roll register lead")
        self.decision_values = None
        self.admitted = decision is None
        self.initial_speed = None
        if decision is not None:
            tick = decision["tick"]
            if not isinstance(tick, int) or tick < 0:
                raise ValueError("invalid lateral decision tick")
            if "feature" in decision and (
                not isinstance(decision["feature"], int)
                or not 0 <= decision["feature"] < 8
                or not np.isfinite(decision["threshold"])
                or not isinstance(decision["above"], bool)
            ):
                raise ValueError("invalid lateral decision threshold")
        self.started = None
        self.direction = 0

    def action(self, tick, obs):
        if obs[9] <= 0 or not 0 <= obs[8] <= 0.20:
            return None
        x, y = obs[:2] * 40
        vx, vy = obs[2:4] * 80
        outward = np.sign(x) * vx
        if self.decision is not None:
            if self.initial_speed is None:
                self.initial_speed = outward
            if tick == self.decision["tick"]:
                self.decision_values = list(
                    map(
                        float,
                        [
                            abs(x),
                            y,
                            outward,
                            vy,
                            outward - self.initial_speed,
                            obs[4] * 12,
                            obs[5] * 12,
                            obs[8],
                        ],
                    )
                )
                self.admitted = True
                if "feature" in self.decision:
                    value = self.decision_values[self.decision["feature"]]
                    self.admitted = (
                        value > self.decision["threshold"]
                    ) == self.decision["above"]
            if not self.admitted:
                return None
        if self.started is None:
            if self.roll_lead is not None:
                lead = np.sign(x) * (np.rint(obs[6] * 32) - np.rint(obs[4] * 12))
                if lead < self.roll_lead:
                    return None
            if self.first_look and tick != 0:
                return None
            position_only = (
                self.first_look and tick == 0 and vx == vy == 0 and abs(x) >= abs(y)
            )
            if abs(x) < self.radius or (
                not position_only and outward < max(self.speed, self.ratio * abs(vy))
            ):
                return None
            self.started = tick
            self.direction = np.sign(x)
        phase = tick - self.started
        for duration, roll, pitch in self.stages:
            if phase < duration:
                start = np.array([2089, 2344]) + np.rint(obs[10:12] * 3)
                goal = start + np.rint(obs[6:8] * 32)
                target = [np.clip(start[0] + self.direction * roll, 2076, 2106), pitch]
                return np.clip(np.asarray(target) - goal, -2, 2) / 2
            phase -= duration
        return None


class RecordedApproach:
    """Track the velocity and cross-track position of a recorded supported rightward roll."""

    def __init__(self, config):
        self.path = np.asarray(config["path"], dtype=float)
        if (
            self.path.ndim != 2
            or self.path.shape[1] != 5
            or len(self.path) < 2
            or not np.isfinite(self.path).all()
            or not np.all(np.diff(self.path[:, 0]) > 0)
        ):
            raise ValueError(
                "expected increasing rightward coordinates and finite approach states"
            )
        params = np.asarray(config["gains"], dtype=float)
        if params.shape != (7,) or not np.isfinite(params).all():
            raise ValueError("expected seven approach feedback parameters")
        (
            self.speed,
            self.lead,
            self.along,
            self.cross,
            self.cross_speed,
            self.roll_bias,
            self.pitch_bias,
        ) = params
        if self.speed <= 0 or not 0 <= self.lead <= 0.6:
            raise ValueError("invalid approach trigger speed or lead time")

    def action(self, obs):
        if obs[9] <= 0 or not 0 <= obs[8] <= 0.20:
            return None
        x, y, vx, vy = obs[:4] * [40, 40, 80, 80]
        if x < self.path[0, 0] or x > self.path[-1, 0] or vx < self.speed:
            return None
        lead = self.lead + obs[8]
        lookup = x + vx * lead
        ref_y, ref_vx, ref_vy, ref_roll = [
            np.interp(lookup, self.path[:, 0], v) for v in self.path[:, 1:].T
        ]
        roll = ref_roll + self.roll_bias + self.along * (vx - ref_vx)
        pitch = (
            2354
            + self.pitch_bias
            + self.cross * (ref_y - y - vy * lead)
            + self.cross_speed * (ref_vy - vy)
        )
        target = np.clip(np.rint([roll, pitch]), [2076, 2314], [2106, 2354])
        start = np.array([2089, 2344]) + np.rint(obs[10:12] * 3)
        return np.clip(target - start - np.rint(obs[6:8] * 32), -2, 2) / 2


class GuardApproach:
    """Choose an ordinary wrist target while an outward roll is still inside the guard."""

    features = (
        "right_mm",
        "tip_mm",
        "right_mm_s",
        "tip_mm_s",
        "roll_error",
        "pitch_error",
        "roll_encoder",
        "pitch_encoder",
        "radial_mm_s",
        "right_fraction",
    )

    def __init__(self, config):
        self.lead = config["lead_s"]
        self.radius = config.get("trigger_mm", 40.0)
        self.duration = config["ticks"]
        self.index = self.features.index(config["feature"])
        self.split = config["threshold"]
        self.branches = config["offsets"]
        if not (
            np.isfinite([self.lead, self.split, self.radius]).all()
            and 0 < self.radius <= 40
            and 0 < self.lead <= 1
            and isinstance(self.duration, int)
            and 1 <= self.duration <= 60
            and len(self.branches) == 2
        ):
            raise ValueError("invalid guard approach settings")
        for pair in self.branches:
            if pair is not None and (
                len(pair) != 2
                or not any(v is not None for v in pair)
                or any(
                    v is not None and (not isinstance(v, int) or abs(v) > 40)
                    for v in pair
                )
            ):
                raise ValueError("invalid ordinary wrist target offsets")
        self.at = None
        self.reading = None
        self.targets = ()

    def report(self):
        return {"approach_tick": self.at, "approach_reading": self.reading}

    def apply(self, tick, obs, action):
        if self.at is None:
            if not (obs[9] > 0 and 0 <= obs[8] <= 0.20):
                return action
            velocity = obs[2:4] * 80
            position = obs[:2] * 40 + obs[8] * velocity
            projected = position + self.lead * velocity
            radius = np.linalg.norm(projected)
            if radius < self.radius or position @ velocity <= 0:
                return action
            enc = np.rint(obs[4:6] * 12)
            goal = np.rint(obs[6:8] * 32)
            self.at = tick
            self.reading = [
                *map(float, position),
                *map(float, velocity),
                *map(float, goal - enc),
                *map(float, enc),
                float(position @ velocity / max(np.linalg.norm(position), 1)),
                float(projected[0] / radius),
            ]
            offsets = self.branches[int(self.reading[self.index] > self.split)]
            if offsets is not None:
                start = np.array([2089, 2344]) + np.rint(obs[10:12] * 3)
                signs = np.sign(projected) * [1, -1]
                bounds = ((2076, 2106), (2314, 2354))
                self.targets = [
                    (
                        j,
                        np.clip(start[j] + enc[j] + signs[j] * v, *bounds[j])
                        - start[j],
                    )
                    for j, v in enumerate(offsets)
                    if v is not None
                ]
        if tick - self.at < self.duration:
            for j, target in self.targets:
                action[j] = np.clip(target - round(obs[6 + j] * 32), -2, 2) / 2
        return action


class EdgePulseFeedback:
    def __init__(self, config):
        self.brake = Feedback(np.array(config["parameters"], dtype=float, copy=True))
        self.enabled = bool(config["enabled"])
        self.pitch_rise_limit = config.get("ordinary_pitch_rise_limit")
        if self.pitch_rise_limit is not None and (
            not isinstance(self.pitch_rise_limit, int)
            or not 0 <= self.pitch_rise_limit <= 12
        ):
            raise ValueError(
                "expected an ordinary pitch rise limit of zero to twelve counts"
            )
        self.trigger, self.lead, self.clearance, self.roll_bias = config["pulse_gate"]
        if (
            not np.isfinite(config["pulse_gate"]).all()
            or self.lead < 0
            or not 0 < self.clearance < 40
        ):
            raise ValueError("invalid pitch pulse gate")
        self.lateral = (
            LateralStroke(
                config["lateral_stroke"],
                config.get("lateral_decision"),
                config.get("lateral_first_look", False),
                config.get("lateral_roll_lead"),
            )
            if "lateral_stroke" in config
            else None
        )
        self.settled_first = (
            LateralStroke(config["settled_first_stroke"], first_look=True)
            if "settled_first_stroke" in config
            else None
        )
        self.approach = (
            RecordedApproach(config["recorded_approach"])
            if "recorded_approach" in config
            else None
        )
        self.guard_approach = (
            GuardApproach(config["guard_approach"])
            if "guard_approach" in config
            else None
        )
        self.wrist_response = (
            WristResponse(config["wrist_response"])
            if "wrist_response" in config
            else None
        )
        self.prepared_return = (
            PreparedReturnGate(config["prepared_return_gate"])
            if "prepared_return_gate" in config
            else None
        )
        self.position_opening = (
            PositionOpening(
                config["position_opening"],
                **config.get("position_opening_settings", {}),
            )
            if "position_opening" in config
            else None
        )
        self.visual_replan = (
            VisualReplan(config["visual_replan"]) if "visual_replan" in config else None
        )
        self.release_displacement = (
            ReleaseDisplacement(config["release_displacement"])
            if "release_displacement" in config
            else None
        )
        self.rightward_response = (
            WristResponse(config["rightward_wrist_response"])
            if "rightward_wrist_response" in config
            else None
        )
        self.prefer_ready_pulse = config.get("prefer_ready_pulse", False)
        if not isinstance(self.prefer_ready_pulse, bool):
            raise TypeError("pulse entry preference must be a boolean")
        self.pulse_entry = False
        self.leftward_entry_brake = config.get("leftward_entry_brake", False)
        if not isinstance(self.leftward_entry_brake, bool):
            raise TypeError("leftward entry preference must be a boolean")
        self.entry_brake = False
        self.pitch_intercept = config.get("pitch_intercept")
        self.entry_pitch = None
        if self.pitch_intercept is not None:
            params = self.pitch_intercept
            if (
                len(params) != 3
                or not np.isfinite(params).all()
                or not 0 < params[0] < 1
                or not 0 <= params[1] < 40
                or not isinstance(params[2], int)
                or not 1 <= params[2] <= 20
            ):
                raise ValueError("invalid pitch interception parameters")
        self.axis_hold = config.get("ordinary_axis_hold")
        self.hold_axis = None
        if self.axis_hold is not None:
            rule = self.axis_hold
            if (
                rule["axis"] not in ("roll", "pitch")
                or not isinstance(rule["ticks"], int)
                or not 1 <= rule["ticks"] <= 30
                or rule["coordinate"] not in ("right", "tip")
                or not np.isfinite([rule["min_mm"], rule["max_mm"]]).all()
                or not isinstance(rule.get("settled_roll_only", False), bool)
                or rule["min_mm"] > rule["max_mm"]
            ):
                raise ValueError("invalid ordinary wrist hold")
        self.return_strokes = None
        if "return_first_strokes" in config:
            choices = config["return_first_strokes"]
            self.return_min_lead = choices.get("min_lead_counts", 3)
            if (
                not isinstance(self.return_min_lead, int)
                or not 1 <= self.return_min_lead <= 32
            ):
                raise ValueError("invalid minimum roll register lead")
            self.return_max_lead = choices.get("max_lead_counts", 32)
            self.return_range = np.asarray(
                choices.get("projected_range_mm", [0, np.inf]), dtype=float
            )
            if (
                not isinstance(self.return_max_lead, int)
                or not self.return_min_lead <= self.return_max_lead <= 32
                or self.return_range.shape != (2,)
                or (
                    "projected_range_mm" in choices
                    and not np.isfinite(self.return_range).all()
                )
                or not 0 <= self.return_range[0] <= self.return_range[1]
            ):
                raise ValueError("invalid first-look return region")
            self.return_split = float(choices["split_mm"])
            if not np.isfinite(self.return_split) or not 0 <= self.return_split <= 60:
                raise ValueError("invalid projected wrist-camera position threshold")
            if len(choices["strokes"]) != 2:
                raise ValueError("expected two first-look return strokes")
            self.return_strokes = [
                LateralStroke(v, first_look=True) if v is not None else None
                for v in choices["strokes"]
            ]
        self.tick = 0
        self.started = None
        self.require_motion_frames = config.get("require_motion_frames", False)
        self.frames = deque(maxlen=6)
        self.frame_tick = 0
        self.roll_projection = config.get("projected_roll")
        self.roll_motion = None
        if self.roll_projection is not None:
            params = np.asarray(self.roll_projection, dtype=float)
            if (
                params.shape != (4,)
                or not np.isfinite(params).all()
                or params[0] < 0
                or not 0 <= params[3] < 40
            ):
                raise ValueError(
                    "invalid projected-roll horizon, gain, bias or activation radius"
                )
            self.roll_projection = params
        self.prepared_bias = config.get("prepared_bias_scale")
        if self.prepared_bias is not None:
            self.prepared_bias = np.asarray(self.prepared_bias, dtype=float)
            if (
                self.prepared_bias.shape != (2,)
                or not np.isfinite(self.prepared_bias).all()
            ):
                raise ValueError("invalid prepared wrist bias")
        self.return_brake = config.get("return_brake")
        if self.return_brake is not None:
            params = np.asarray(self.return_brake, dtype=float)
            if params.shape != (5,) or not np.isfinite(params).all():
                raise ValueError("invalid post-pulse parameters")
            duration, lead, radius, offset, pitch = params
            if (
                duration < 1
                or not duration.is_integer()
                or lead < 0
                or not 0 <= radius < 40
                or abs(offset) > 30
                or not 2314 <= pitch <= 2354
            ):
                raise ValueError(
                    "invalid post-pulse duration, projection or ordinary targets"
                )
            self.return_brake = params
        self.roll_stage = config.get("roll_during_pulse")
        if self.roll_stage is not None:
            offset, duration = self.roll_stage
            if (
                not np.isfinite(offset)
                or not isinstance(duration, int)
                or duration <= 0
            ):
                raise ValueError("invalid roll target or hold duration")

    def observe(self, obs):
        stamp = self.frame_tick / 30 - float(obs[8])
        self.frame_tick += 1
        if stamp >= -1e-7 and (not self.frames or stamp > self.frames[-1][0] + 1e-5):
            self.frames.append((stamp, obs[:2].astype(float) * 40))
            if self.roll_projection is not None:
                self.roll_motion = None
                if len(self.frames) >= 5:
                    (t0, p0), (t1, p1), (t2, p2) = (
                        self.frames[j] for j in (-5, -3, -1)
                    )
                    if min(t1 - t0, t2 - t1) >= 0.06 and t2 - t0 <= 0.50:
                        first = (p1[0] - p0[0]) / (t1 - t0)
                        last = (p2[0] - p1[0]) / (t2 - t1)
                        accel = np.clip(2 * (last - first) / (t2 - t0), -160, 160)
                        self.roll_motion = (last, accel)

    def warm(self, obs):
        self.observe(obs)
        self.brake.step(obs)

    def step(self, obs):
        action = self._feedback_step(obs)
        if self.pitch_rise_limit is not None and self.started is None:
            remaining = self.pitch_rise_limit - round(obs[7] * 32)
            action[1] = min(action[1], np.clip(remaining, -2, 2) / 2)
        return action

    def _feedback_step(self, obs):
        tick = self.tick
        if tick == 0 and self.prefer_ready_pulse:
            self.pulse_entry = self.ready_pulse_entry(obs)
        if tick == 0:
            self.entry_brake = self.pulse_entry or bool(
                self.leftward_entry_brake
                and obs[9] > 0
                and 0 <= obs[8] <= 0.20
                and obs[2] * 80 < -self.brake.p[0]
            )
        if self.entry_brake:
            # Let the original brake stage and recheck the guarded waveform on
            # every tick without an opening stroke or a stationary pitch hold.
            return self._step(obs)
        if (
            tick == 0
            and self.rightward_response is not None
            and obs[9] > 0
            and 0 <= obs[8] <= 0.20
            and obs[2] * 80 > self.rightward_response.entry_speed
        ):
            self.wrist_response = self.rightward_response
        action = self._ordinary_step(obs)
        if self.guard_approach is not None and self.started is None:
            action = self.guard_approach.apply(tick, obs, action)
        if self.wrist_response is not None and self.started is None:
            action = self.wrist_response.apply(tick, obs, action)
        if self.pitch_intercept is not None and self.started is None and tick < 24:
            self.intercept_handleward(tick, obs, action)
        if self.position_opening is not None and self.started is None:
            action = self.position_opening.apply(tick, obs, action)
        if self.visual_replan is not None and self.started is None:
            action = self.visual_replan.apply(tick, obs, action)
        if self.release_displacement is not None and self.started is None:
            action = self.release_displacement.apply(tick, obs, action)
        if self.prepared_return is not None and self.started is None:
            action = self.prepared_return.apply(tick, obs, action)
        return action

    def ready_pulse_entry(self, obs):
        if not self.enabled or obs[9] <= 0 or not 0 <= obs[8] <= 0.20:
            return False
        start = 2344 + round(obs[11] * 3)
        pitch = start + round(obs[5] * 12)
        goal = start + round(obs[7] * 32)
        velocity = obs[2:4] * 80
        position = obs[:2] * 40
        low = min(LOADED_PULSE)
        return bool(
            2314 <= goal <= 2317
            and low + 34 <= pitch <= low + 42
            and abs(low + 29 - start) <= 12
            and velocity[0] > self.brake.p[0]
            and velocity[1] > self.trigger
            and max(
                np.linalg.norm(position),
                np.linalg.norm(position + (obs[8] + self.lead) * velocity),
            )
            < 40 - self.clearance
        )

    def intercept_handleward(self, tick, obs, action):
        if obs[9] <= 0 or not 0 <= obs[8] <= 0.20:
            return
        start = 2344 + round(obs[11] * 3)
        if tick == 0:
            self.entry_pitch = start + round(obs[5] * 12)
        if self.entry_pitch is None or len(self.frames) < 2:
            return
        (t0, p0), (t1, p1) = self.frames[-2], self.frames[-1]
        if not 0.04 <= t1 - t0 <= 0.16 or p1[1] - p0[1] >= -1:
            return
        speed = (p1[1] - p0[1]) / (t1 - t0)
        lead, boundary, travel = self.pitch_intercept
        if speed < -self.brake.p[0] and p1[1] + (lead + obs[8]) * speed < -boundary:
            goal = start + round(obs[7] * 32)
            target = min(self.entry_pitch + travel, 2354)
            if goal < target:
                action[1] = min(target - goal, 2) / 2

    def _ordinary_step(self, obs):
        if self.axis_hold is None:
            return self._step(obs)
        tick = self.tick
        if tick == 0 and obs[9] > 0 and 0 <= obs[8] <= 0.20:
            j = 0 if self.axis_hold["coordinate"] == "right" else 1
            position = self.projected_position(obs)[j]
            if self.axis_hold["min_mm"] <= position <= self.axis_hold["max_mm"] and (
                not self.axis_hold.get("settled_roll_only", False)
                or self.roll_at_rest_target(obs)
            ):
                self.hold_axis = 0 if self.axis_hold["axis"] == "roll" else 1
        action = self._step(obs)
        if (
            self.started is None
            and self.hold_axis is not None
            and tick < self.axis_hold["ticks"]
        ):
            action[self.hold_axis] = 0
        return action

    @staticmethod
    def projected_position(obs):
        return obs[:2] * 40 + (obs[8] + 0.12) * obs[2:4] * 80

    @staticmethod
    def roll_at_rest_target(obs):
        encoder = round(obs[4] * 12)
        tracking = round(obs[6] * 32) - encoder
        return abs(encoder) <= 1 and abs(tracking) <= 5

    def _step(self, obs):
        self.observe(obs)
        if (
            self.tick == 0
            and self.settled_first is not None
            and self.roll_at_rest_target(obs)
        ):
            self.lateral = self.settled_first
            self.approach = None
        if (
            self.tick == 0
            and self.return_strokes is not None
            and obs[9] > 0
            and 0 <= obs[8] <= 0.20
        ):
            # A rightward ball and a roll goal ahead of the encoder identify the observed return.
            x, vx = obs[0] * 40, obs[2] * 80
            lead = round(obs[6] * 32) - round(obs[4] * 12)
            projected = x + obs[8] * vx
            if (
                x > 0
                and vx > 0
                and self.return_min_lead <= lead <= self.return_max_lead
                and self.return_range[0] <= projected <= self.return_range[1]
            ):
                stroke = self.return_strokes[int(projected >= self.return_split)]
                if stroke is not None:
                    self.lateral = stroke
        if self.tick == 0 and self.prepared_bias is not None:
            self.brake.p[10:12] += self.prepared_bias * np.rint(obs[4:6] * 12)
        action = np.array(self.brake.step(obs), dtype=float)
        if (
            self.enabled
            and not self.entry_brake
            and self.started is None
            and self.approach is not None
        ):
            correction = self.approach.action(obs)
            if correction is not None:
                self.tick += 1
                return correction
        if (
            self.enabled
            and not self.entry_brake
            and self.started is None
            and self.lateral is not None
        ):
            stroke = self.lateral.action(self.tick, obs)
            if stroke is not None:
                self.tick += 1
                return stroke
        if self.enabled and self.started is None:
            pos, velocity = obs[:2] * 40, obs[2:4] * 80
            start = round(2344 + obs[11] * 3)
            measured = start + round(obs[5] * 12)
            goal = start + round(obs[7] * 32)
            # Only stage close to the observed predecessor. Recheck camera clearance
            # after staging, including one full waveform and the current camera age.
            end = pos + (max(0.0, obs[8]) + self.lead) * velocity
            radius = max(np.linalg.norm(pos), np.linalg.norm(end))
            if self.require_motion_frames:
                recent = [
                    (s, xy) for s, xy in self.frames if self.frames[-1][0] - s <= 0.24
                ]
                if len(recent) < 3 or recent[-1][0] - recent[0][0] < 0.12:
                    radius = np.inf
                else:
                    times, points = zip(*recent[-3:], strict=True)
                    fast = fit_velocity(np.array(times), np.array(points), 1.0)
                    fast_end = pos + (max(0.0, obs[8]) + self.lead) * fast
                    radius = max(radius, np.linalg.norm(fast_end))
            if (
                2314 <= goal <= 2320
                and velocity[1] > self.trigger
                and radius < 40 - self.clearance
                and abs(min(LOADED_PULSE) + 29 - start) <= 12
                and abs(min(LOADED_PULSE) - measured) <= 42
            ):
                if goal == 2315:
                    self.started = self.tick
                else:
                    action[1] = np.clip(2315 - goal, -2, 2) / 2
        if self.roll_motion is not None and obs[9] > 0 and 0 <= obs[8] <= 0.20:
            horizon, gain, bias, radius = self.roll_projection
            pos = obs[:2] * 40
            if np.linalg.norm(pos) >= radius and np.linalg.norm(obs[2:4]) * 80 >= 5:
                velocity, acceleration = self.roll_motion
                lead = horizon + obs[8]
                projected = pos[0] + lead * velocity + 0.5 * lead**2 * acceleration
                start = 2089 + round(obs[10] * 3)
                target = np.clip(np.rint(start + bias + gain * projected), 2076, 2106)
                action[0] = np.clip(target - (start + round(obs[6] * 32)), -2, 2) / 2
        if self.started is not None:
            self.brake.p[10] = self.roll_bias
            if (
                self.roll_stage is not None
                and self.tick - self.started < self.roll_stage[1]
            ):
                start_roll = 2089 + round(obs[10] * 3)
                goal = start_roll + round(obs[6] * 32)
                target = np.clip(start_roll + self.roll_stage[0], 2076, 2106)
                action[0] = np.clip(target - goal, -2, 2) / 2
            if self.return_brake is not None:
                duration, lead, radius, offset, pitch = self.return_brake
                phase = self.tick - self.started - len(LOADED_PULSE)
                if 0 <= phase < duration and obs[9] > 0 and 0 <= obs[8] <= 0.20:
                    pos, vel = obs[:2] * 40, obs[2:4] * 80
                    projected = pos + (lead + obs[8]) * vel
                    if np.linalg.norm(projected) >= radius and projected @ vel > 0:
                        start = np.array([2089, 2344]) + np.rint(obs[10:12] * 3)
                        goal = start + np.rint(obs[6:8] * 32)
                        roll = np.clip(
                            start[0] + np.sign(projected[0]) * offset, 2076, 2106
                        )
                        action = np.clip([roll - goal[0], pitch - goal[1]], -2, 2) / 2
        self.tick += 1
        return action
