"""Five-axis PPO on the measured SO-101 fan. Distances are metres inside the task."""

import gzip
import json
from collections import deque
from functools import lru_cache

import mujoco
import numpy as np
from sim.handover_observation import tracking_features, update_ball_average
from gymnasium import spaces

from sim.env import BalanceEnv, follower_angles
from sim.fan_tray import BALL_STOP_RADIUS_MM, RETURN_RADIUS_MM
from sim.fan_variations import GRID_X, GRID_Y, MODES, FanVariation
from sim.retention_contact import Contact
from sim.retention_env import DATA, ROOT, calibration
from sim.retention_surface import RELIEF, fan_spec, set_shape, surface_height


@lru_cache
def measured_cases():
    archive = (
        ROOT
        / "experiments/2026-12-02-retention/evaluation/wrist-policy/rolling-paths6/refined/sweep.json.gz"
    )
    with gzip.open(archive) as f:
        models = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    with np.load(DATA / "nov30-height-correction.npz") as z:
        handle, tip, left, right = z["height_handle_tip_left_right_mm"]
        grades = np.degrees(np.arctan2([right - left, tip - handle], z["span_mm"]))
        reference = z["base_deg"]
    poses = {}
    for name, q, hold in (
        ("nov30-paired-hold-real", "launch_q_deg", "launch_hold_goal_deg"),
        ("nov30-finish-real", "launch_q_deg", "launch_hold_goal_deg"),
        ("center-brake-release", "q", "goal"),
        ("nov30-brake-release", "home_deg", "hold_goal_deg"),
    ):
        with np.load(DATA / (name + ".npz")) as z:
            delta = z[q] - reference
            poses[name] = (
                follower_angles(z[q]),
                follower_angles(z[hold]),
                grades + [delta[4], -sum(delta[1:4])],
            )
    return models, poses


class RecoveryTrial:
    def __init__(self):
        self.path = deque(maxlen=31)
        self.pushed = False
        self.exited = False
        self.peak = 0.0
        self.push_start = None
        self.center_samples = 0
        self.longest_center_samples = 0

    def observe(self, xy):
        self.path.append(np.asarray(xy, dtype=float))
        if self.pushed:
            radius = np.linalg.norm(xy)
            self.peak = max(self.peak, radius)
            self.exited |= bool(radius > RETURN_RADIUS_MM / 1000)
            self.center_samples = self.center_samples + 1 if self.exited and radius <= RETURN_RADIUS_MM / 1000 else 0
            self.longest_center_samples = max(self.center_samples, self.longest_center_samples)

    @property
    def longest_center_s(self):
        return max(0, self.longest_center_samples - 1) / 30

    def _settled_within(self, radius):
        if len(self.path) != 31:
            return False
        p = np.asarray(self.path)
        return bool(
            np.all(np.sum(p * p, axis=1) <= radius**2)
            and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 0.002
            and np.linalg.norm(p[-1] - p[-7]) < 0.0004
        )

    @property
    def ready(self):
        return self._settled_within(0.010)

    @property
    def recovered(self):
        return self.exited and self._settled_within(RETURN_RADIUS_MM / 1000)

    def push(self):
        if self.pushed or not self.ready:
            raise ValueError("push requires a settled ball in the centre")
        self.begin_push(self.path[-1])

    def begin_push(self, xy):
        self.push_start = float(np.linalg.norm(xy))
        self.pushed = True
        self.exited = False
        self.peak = 0.0
        self.path.clear()
        self.center_samples = self.longest_center_samples = 0


class FanRecoveryEnv(BalanceEnv):
    """The original five-action interface, with a measured mount, contact and rest-triggered push."""

    @staticmethod
    def _load_model(light, grip_rot_deg, tray, *, measured_mount=False):
        return BalanceEnv._load_model(
            light, grip_rot_deg, tray, measured_mount=True, fan_spec=fan_spec()
        )

    def __init__(
        self,
        *,
        act_hist=3,
        max_latency=4,
        ball_noise=0.12,
        light_model=True,
        max_steps=240,
        action_scale=0.004,
        training=False,
        recorded_camera=False,
        contact_speed="tray",
        variations="none",
        command_span_deg=0.,
        tracking_obs=False,
    ):
        super().__init__(
            tray="fan",
            wrist_model="my_follower",
            measured_mount=True,
            light_model=light_model,
            act_hist=act_hist,
            max_latency=max_latency,
            ball_noise=ball_noise,
            ball_start_speed=0,
            ball_start_radius=0.004,
            max_steps=max_steps,
            action_scale=action_scale,
        )
        if contact_speed not in ("tray", "world"):
            raise ValueError("expected tray-relative or world-frame contact speed")
        self.contact_speed = contact_speed
        self.command_span = np.radians(command_span_deg)
        self.tracking_obs = tracking_obs
        if self.command_span:
            if not self.action_scale <= self.command_span or not np.isfinite(self.command_span):
                raise ValueError("command span must cover at least one action increment")
            self.observation_space = spaces.Box(-np.inf, np.inf, (19 + 5 * act_hist + 7 * tracking_obs,), np.float32)
        self.training = training
        if variations not in MODES:
            raise ValueError(f"invalid variation mode {variations!r}")
        self.variations = variations
        self.variation_rng = np.random.default_rng()
        if recorded_camera and not ball_noise:
            raise ValueError(
                "the recorded camera uses the noisy-position observation path"
            )
        self.recorded_camera = recorded_camera
        self.frame_history = deque(maxlen=15)
        self.curved = np.array(
            [
                i
                for i in range(self.m.ngeom)
                if self.m.geom(i).name.startswith("tray_rim_")
            ]
            + [self.m.geom("tray_relief").id]
        )
        self.contact_ids = np.r_[self.contact_geoms, self.curved, self.ball_geom]
        self.m.geom_condim[self.contact_ids] = 6
        self.models, self.poses = measured_cases()

    @classmethod
    def for_controller(
        cls,
        controller,
        *,
        max_steps,
        light_model=True,
        recorded_camera=False,
        variations=None,
    ):
        settings = controller.train_args
        return cls(
            act_hist=controller.act_hist,
            max_steps=max_steps,
            light_model=light_model,
            action_scale=settings.get("action_scale", 0.04),
            max_latency=settings.get("max_latency", 4),
            ball_noise=settings.get("ball_noise", 0.12),
            recorded_camera=recorded_camera or settings.get("recorded_camera", False),
            command_span_deg=settings.get("command_span_deg", 0.),
            tracking_obs=settings.get("tracking_obs", False),
            variations=settings.get("fan_variations", "none")
            if variations is None
            else variations,
        )

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.variation_rng = np.random.default_rng(
                np.random.SeedSequence([seed, 7459])
            )
        r = self.rng
        opt = options or {}
        self.automatic_push = opt.get("automatic_push", True)
        model = opt.get("model", r.choice([151, 1200]))
        self.contact_model_id = int(model)
        self.pose = opt.get(
            "pose", r.choice(["nov30-paired-hold-real", "center-brake-release"])
        )
        q, hold, grades = self.poses[self.pose]
        self.home_q, self.session_hold = q, hold
        self.encoder_origin = q
        self.ball_average = np.zeros(2)
        self.requested_offset = np.zeros(5)
        self.variation = (
            FanVariation.sample(self.variation_rng, self.variations)
            if self.variations != "none"
            else None
        )
        p = self.models[model]
        self.contact_model = Contact(*p[:4])
        self.m.geom_friction[self.contact_ids, 0] = p[0]
        set_shape(self.m, self.contact_geoms, self.curved, *p[6:9], center_offset=p[9])
        relief = None
        if self.variation and self.variation.surface != "none":
            relief = self.variation.height_grid()
            self.m.hfield_data[:] += relief.ravel() / (2 * RELIEF)
        self._action_delay = int(r.integers(self.max_latency + 1))
        if self.recorded_camera:
            cameras = calibration()[-1]
            self.camera = cameras[r.integers(len(cameras))]
            self.frame_index = int(r.integers(len(self.camera[0])))
            self.next_frame = 0.0
            self.frame_history.clear()
        super().reset(options={"initial_q": q, "hold_target": hold})
        c, n, u, w = self.blade_frame()
        sr, st = np.sin(np.radians(grades + p[4:6]))
        gravity = -self.gravity_strength * (
            sr * u + st * w + np.sqrt(1 - sr * sr - st * st) * n
        )
        xy = np.array(self.ball_in_blade()[:2])
        actual_q = q
        if self.variation:
            gravity = self.variation.tilt_gravity(gravity)
            actual_q = q + np.radians(self.variation.return_deg)
            self.d.qpos[self.q_adr] = actual_q
        self.m.opt.gravity[:] = gravity
        # Fit the static holding effort at the measured pose. All five joints then
        # evolve under MuJoCo's dynamic servos. No joint is prescribed kinematically.
        mujoco.mj_forward(self.m, self.d)
        gain = self.m.actuator_gainprm[self.act_ids, 0]
        self.m.actuator_biasprm[self.act_ids, 0] = (
            self.d.qfrc_bias[self.v_adr]
            - self.d.qfrc_passive[self.v_adr]
            - gain * (hold - actual_q)
        )
        c, n, u, w = self.blade_frame()
        dh = surface_height(*xy, *p[6:9], p[9])
        if relief is not None:
            row_heights = [np.interp(xy[0], GRID_X[0], row) for row in relief]
            dh += np.interp(xy[1], GRID_Y[:, 0], row_heights)
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = (
            c
            + xy[0] * u
            + xy[1] * w
            + n * (self.half_thickness + self.ball_radius + dh)
        )
        self.contact_model.apply(self.m, self.contact_ids, 0)
        mujoco.mj_forward(self.m, self.d)
        self.direction = opt.get("direction", r.uniform(-np.pi, np.pi))
        self.speed = opt.get("speed", r.uniform(0.035, 0.062))
        self.spin = opt.get("spin", r.uniform(0.5, 1.0))
        self.trial = RecoveryTrial()
        self.trial.observe(xy)
        self.push_tick = None
        # A balanced operator may wait after handover before providing the push.
        self.earliest_push = int(self.variation_rng.integers(0, 91)) if self.training and self.command_span else 0
        # Some training episodes begin from an already-held ball. Evaluation
        # always observes the whole settling interval with the active policy.
        if opt.get("start_settled", False) or (self.training and r.random() < 0.65):
            for _ in range(30):
                mujoco.mj_step(self.m, self.d, nstep=self.n_substeps)
                self.trial.observe(self.ball_in_blade()[:2])
        if self.ball_noise or self.recorded_camera:
            self.frame_history.clear()
            self.next_frame = 0.0
            self._fd.reset()
            self._noisy_ball()
        self.encoder_origin = self.d.qpos[self.q_adr].copy()
        return self._obs(), self._info()

    def _noisy_ball(self):
        if not self.recorded_camera:
            return super()._noisy_ball()
        xy = np.asarray(self.ball_in_blade()[:2])
        self.frame_history.append(xy)
        now = self.t / 30
        if now + 1e-10 >= self.next_frame:
            periods, ages, errors_mm = self.camera
            i = self.frame_index % len(periods)
            lag = np.clip(
                (now - self.next_frame + ages[i]) * 30, 0, len(self.frame_history) - 1
            )
            j = int(lag)
            old = self.frame_history[max(-len(self.frame_history), -2 - j)]
            recent = self.frame_history[-1 - j]
            measured = recent + (lag - j) * (old - recent) + errors_mm[i] / 1000
            self.camera_xy = measured / self.position_unit
            if self.ball_noise:
                self.camera_xy = self.camera_xy * self._bn["gain"] + self._bn["bias"]
            self.frame_index += 1
            self.next_frame += periods[i]
        self._ball_obs = self._fd.update(self.camera_xy)

    def _apply_push(self, direction, speed):
        self.push_tick = self.t
        _, n, u, w = self.blade_frame()
        dv = speed * (np.cos(direction) * u + np.sin(direction) * w)
        b = self.ball_vadr
        self.d.qvel[b : b + 3] += dv
        self.d.qvel[b + 3 : b + 6] += (self.spin / self.ball_radius) * (
            self.d.xmat[self.ball_body].reshape(3, 3).T @ np.cross(n, dv)
        )

    def manual_push(self, direction, speed):
        """Start measuring a new recovery from the current moving or resting ball."""
        self.trial.begin_push(self.ball_in_blade()[:2])
        self._apply_push(direction, speed)

    def _set_action_target(self, action):
        if self.tracking_obs:
            self.ball_average = update_ball_average(self.ball_average, self.last_observed_ball)
        trial = self.trial
        if self.automatic_push and not trial.pushed and self.t >= self.earliest_push and trial.ready:
            trial.push()
            self._apply_push(self.direction, self.speed)

        self.previous_xy = trial.path[-1] if trial.path else None
        self.contact_model.apply(self.m, self.contact_ids, self._rolling_speed())
        issued = super()._set_action_target(action)
        if self.command_span:
            self.requested_offset += self.action_scale * issued
        return issued

    def controller_obs(self):
        obs = super().controller_obs()
        if self.tracking_obs:
            self.last_observed_ball = obs[:2].copy()
            measured = self.d.qpos[self.q_adr] - self.encoder_origin
            obs[4:9] = measured / .2
            obs = np.concatenate((obs, tracking_features(self.ball_average, np.degrees(self._q_target-self.session_hold),
                                                         np.degrees(measured))))
        if self.command_span:
            return np.concatenate([obs, self.requested_offset / self.command_span]).astype(np.float32)
        return obs

    def _rolling_speed(self):
        velocity = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
        if self.contact_speed == "world":
            return np.linalg.norm(velocity)
        center, _, u, w = self.blade_frame()
        twist = np.empty(6)
        mujoco.mj_objectVelocity(
            self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.face_site, twist, 0
        )
        rel = self.d.xpos[self.ball_body] - center
        relative = velocity - twist[3:] - np.cross(twist[:3], rel)
        return np.hypot(relative @ u, relative @ w)

    def _step_result(self, action):
        trial = self.trial
        previous = self.previous_xy
        obs, _, terminal, truncated, info = super()._step_result(action)
        xy = np.array([info["ball_u"], info["ball_w"]])
        trial.observe(xy)
        radius = info["dist"]
        delta = 0.0 if previous is None else np.linalg.norm(xy - previous)
        guard = (
            max(radius, np.linalg.norm(obs[:2]) * self.position_unit)
            >= BALL_STOP_RADIUS_MM / 1000
        )
        joint_guard = bool(
            np.any(np.abs(self._q_target - self.session_hold) > np.radians(25))
        )
        terminal = terminal or guard or joint_guard
        rest = trial.recovered
        # Keep the pre-push reward positive: ending early must not let the
        # policy escape an accumulating penalty while waiting for the ball to rest.
        centered = np.exp(-0.5 * (radius / 0.010) ** 2)
        quiet = np.exp(-delta / 0.00025)
        home = np.exp(-np.sum(((self._q_target - self.session_hold) / 0.16) ** 2))
        effort = np.exp(-2 * np.dot(action, action))
        reward = 0.1 + centered * quiet * effort + 0.2 * home
        if trial.pushed:
            reward += 1.0 + 1.5 * centered + 1.5 * centered * quiet + 3.0 * rest
            if previous is not None:
                reward += 80.0 * (np.linalg.norm(previous) - radius)
        if terminal:
            reward -= 15.0
        info.update(
            pushed=trial.pushed,
            exited=trial.exited,
            recovered=rest,
            push_tick=self.push_tick,
            guard=guard,
            joint_guard=joint_guard,
            push_start_mm=None if trial.push_start is None else 1000 * trial.push_start,
            peak_mm=1000 * trial.peak,
            is_success=bool(
                truncated and not terminal and rest and self.t - self.push_tick >= 150
            ),
        )
        return obs, float(reward), bool(terminal), truncated, info
