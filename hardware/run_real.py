"""The controller balancing on the real arm, 30 Hz: wrist image -> detector -> estimator -> FdVel -> controller -> joint targets.

    uv run python -m hardware.run_real          # live: torque ON, the arm moves
    uv run python -m hardware.run_real --dry    # no motor writes, prints what it would do

Sequence: clamp the mounted tray -> hold the current arm pose -> move home -> wait until the ball is on the blade for 5 frames ->
control. If the ball is lost (--lost), the estimate leaves --max-ball or a target leaves --max-dev, it holds still and waits for the ball again.
Joint mapping: sim offset (rad) = radians(real_deg - home_deg); each checkpoint uses its training action scale (0.04 rad for published weights).
Each run is logged to logs/real_<time>.npz.
"""
import argparse
import hashlib
import json
import select
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

from hardware.wrist_pair import WristPairPredictor
from hardware.camera import open_camera
from hardware.grip import squeeze
from hardware.handover_score import CenterDwell
from hardware.init_tray import check_arm
from hardware.pose_guide import JOINTS, TARGET, configure_arm
from hardware.servo_play import LoadedPositionServo
from perception.detector import TrackedOrange, detect
from perception.wrist_sphere import SpherePosition, project_features, sphere_pixels
from perception.velocity import FdVel, ball_state
from perception.estimator import EstRunner, load_est
from sim.fan_tray import BALL_STOP_RADIUS_MM, RETURN_RADIUS_MM
from sim.policies import load_controller, controller_action
from sim.handover_observation import tracking_features, update_ball_average

HZ, ACTION_SCALE = 30, 0.04
LOCAL_VISION = ROOT / "hardware/my_follower_vision.json"


def held_reference(bus):
    """Read the operator-confirmed pose and the commands supporting it, in degrees."""
    if not bus.is_calibrated or any(bus.sync_read("Operating_Mode", num_retry=2).values()):
        raise RuntimeError("请先核对从臂校准及位置模式。")
    if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
        raise RuntimeError("从当前姿态启动需要五轴和夹爪均已持位。")
    limits = bus.sync_read("Max_Temperature_Limit", num_retry=2)
    check_arm(bus, limits)
    present = bus.sync_read("Present_Position", JOINTS, num_retry=2)
    goals = bus.sync_read("Goal_Position", JOINTS, num_retry=2)
    home = np.array([present[j] for j in JOINTS])
    hold = np.array([goals[j] for j in JOINTS])
    if not np.isfinite([home, hold]).all() or np.any(np.abs(hold - home) > 10):
        raise RuntimeError("当前持位指令超出控制器相对实测位置的 10° 行程范围，请检查持位。")
    return home, hold - home, limits


def centroid_position(det, homography):
    """Map the detector's normalized image centroid to tray (u,w) in cm."""
    if det[3]:
        uwz = homography[:, :2] @ det[:2] + homography[:, 2]
        if np.isfinite(uwz).all() and abs(uwz[2]) > 1e-8:
            return uwz[:2] / uwz[2]
    return np.full(2, np.nan)


def load_physical_zero(path, matrix, *, homography=None, tip_offset=None):
    """The operator marks the physical origin first. Median over the preceding second, in cm."""
    with np.load(path, allow_pickle=False) as log:
        if not np.array_equal(log["vision_matrix"], matrix):
            raise ValueError("零点日志和本轮的视觉校正矩阵不同")
        t = log["t"]
        marks = log["marker_times_s"]
        if homography is None:
            coords = log["corrected_uw_cm"]
        else:
            if (not np.array_equal(log["centroid_homography"], homography)
                    or float(log["centroid_w_offset_cm"]) != tip_offset):
                raise ValueError("标记与当前球心映射不同")
            coords = log["centered_centroid_uw_cm"]
        if (t.ndim != 1 or not t.size or coords.shape != (len(t), 2)
                or marks.ndim != 1 or not marks.size or not np.isfinite(t).all()
                or not t[0] <= marks[0] <= t[-1]):
            raise ValueError("需要包含第一个有效 Enter 标记的实物 0 点日志")
        marker = float(marks[0])
        valid = (t > marker - 1) & (t <= marker) & np.isfinite(coords).all(axis=1)
        if valid.sum() < 5:
            raise ValueError("实物 0 点标记前一秒缺少有效位置（至少 5 帧）")
        return np.median(coords[valid], axis=0), marker


class BalanceStep(NamedTuple):
    raw: np.ndarray
    state: np.ndarray
    action: np.ndarray
    send: bool
    stop_reason: str | None


class BalanceLoop:
    """One independent estimator, action history, and target accumulator."""

    def __init__(self, controller, estimator, matrix, initial_target, limits, *, centroid=None):
        self.controller = controller
        self.action_scale = getattr(controller, "train_args", {}).get("action_scale", ACTION_SCALE)
        self.command_span = np.radians(getattr(controller, "train_args", {}).get("command_span_deg", 0.))
        self.tracking_obs = getattr(controller, "train_args", {}).get("tracking_obs", False)
        self.ball_average = np.zeros(2)
        self.estimator = estimator
        self.centroid = centroid
        self.matrix = matrix
        self.limits = limits
        self.target = initial_target.copy()
        self.velocity = FdVel()
        self.history = np.zeros((controller.act_hist, 5), np.float32)
        self.armed = True
        self.seen_run = self.lost = 0

    def step(self, det, joint_state, joint_velocity, *, camera_position_cm=None, register_change_deg=None):
        seen = bool(det[3])
        if camera_position_cm is not None:
            raw = camera_position_cm / 8.
            seen = seen and np.isfinite(raw).all()
        elif self.centroid is None:
            raw = self.estimator.update(det)[:2]
        else:
            homography, offset_cm = self.centroid
            raw = (centroid_position(det, homography) + [0., offset_cm]) / 8
            seen = seen and np.isfinite(raw).all()
        b = ball_state(self.velocity, raw, seen, self.matrix)
        idle = np.zeros(5, np.float32)
        if self.armed:
            on_blade = seen and abs(det[0] - 0.2) < 0.25
            self.seen_run = self.seen_run + 1 if on_blade else 0
            if self.seen_run >= 5:
                self.armed = False
                self.lost = 0
            return BalanceStep(raw, b, idle, False, None)

        self.lost = 0 if seen else self.lost + 1
        distance = np.hypot(*b[:2]) * 8
        if self.lost >= self.limits.lost:
            reason = f"ball not seen for {self.lost} frames"
        elif camera_position_cm is not None and not seen:
            return BalanceStep(raw, b, idle, False, None)
        elif distance >= self.limits.max_ball:
            reason = f"ball estimate {distance:.1f} cm from centre"
        else:
            obs = np.concatenate([b, joint_state, joint_velocity, self.history.ravel()]).astype(np.float32)
            if self.tracking_obs:
                obs = np.concatenate((obs, tracking_features(self.ball_average, register_change_deg,
                                                             np.degrees(joint_state * .2))))
            if self.command_span:
                obs = np.concatenate([obs, self.target / self.command_span]).astype(np.float32)
            action = controller_action(self.controller, obs)
            proposed = self.target + action * self.action_scale
            if not np.any(np.abs(np.degrees(proposed)) > self.limits.max_dev):
                self.target = proposed
                self.history = np.roll(self.history, 1, axis=0)
                self.history[0] = action
                if self.tracking_obs:
                    self.ball_average = update_ball_average(self.ball_average, b[:2])
                return BalanceStep(raw, b, action, True, None)
            reason = f"joint target would exceed {self.limits.max_dev} deg: {np.round(np.degrees(proposed), 1)}"
        self.armed = True
        self.seen_run = 0
        self.history.fill(0)
        self.ball_average.fill(0)
        if self.estimator is not None:
            self.estimator.reset()
        self.velocity.reset()
        return BalanceStep(raw, b, idle, False, reason)


class TiltFeedbackLoop:
    """Absolute roll/elbow offsets from fresh camera centroids at a marked origin."""

    def __init__(self, homography, tip_offset, zero, limits, neutral_offset=None, roll_reference_deg=None,
                 pitch_reference_deg=None, *, pitch_only=False, lateral_step_mm=0.):
        self.homography = homography
        self.offset = np.array([0., tip_offset])
        self.zero = zero
        self.max_ball_cm = min(BALL_STOP_RADIUS_MM / 10, limits.max_ball)
        self.max_angle = np.radians(min(1.8, limits.max_dev))
        self.roll_reference = roll_reference_deg  # (encoder at marked level, hold register at launch)
        self.pitch_reference = pitch_reference_deg
        self.axes = [JOINTS.index("wrist_roll")]
        if self.roll_reference is None:
            self.axes.append(JOINTS.index("elbow_flex"))
        else:
            self.max_angle = min(self.max_angle, np.radians(20*360/4095))
            if self.pitch_reference is not None:
                self.axes.append(JOINTS.index("wrist_flex"))
        if pitch_only and pitch_reference_deg is None:
            raise ValueError("pitch-only control requires a wrist pitch reference")
        if not np.isfinite(lateral_step_mm) or abs(lateral_step_mm) > 8:
            raise ValueError("lateral setpoint must be within 8 mm of center")
        if lateral_step_mm and (pitch_reference_deg is None or pitch_only):
            raise ValueError("lateral setpoint tracking requires both wrists")
        self.lateral_step_mm = lateral_step_mm
        self.setpoint_right_mm = 0.
        self.step_start = None
        self.command_axes = [JOINTS.index("wrist_flex")] if pitch_only else self.axes
        self.neutral = (np.zeros(len(self.axes)) if neutral_offset is None else
                        np.asarray(neutral_offset)[self.axes])
        self.roll_wanted = 0.
        self.pair = (None if pitch_reference_deg is None else WristPairPredictor(
            roll_reference_deg, pitch_reference_deg, np.degrees(self.neutral), np.degrees(self.max_angle)))
        if not np.isfinite(self.neutral).all() or np.any(np.abs(self.neutral) > self.max_angle):
            raise ValueError("当前两轴目标与本轮标记的水平持位目标相差过大，请重新调平并记录中心")
        # d(right, tip elevation) / d(roll, elbow), at the measured working pose.
        self.inverse = np.linalg.inv([[.99999983, -.00000826], [0., -.99986321]])
        self.velocity = np.zeros(2)
        self.previous = self.last_tick = self.last_frame = None
        self.target = np.zeros(len(JOINTS))
        self.armed = True
        self.seen_run = 0

    def step(self, det, frame_time, tick, roll_deg=None, pitch_deg=None):
        raw_cm = centroid_position(det, self.homography) + self.offset
        pos_m = (raw_cm - self.zero) / 100
        valid = np.isfinite(pos_m).all()
        fresh = self.last_frame != frame_time
        if self.pair is not None and valid:
            encoder = np.array([roll_deg, pitch_deg], dtype=float)
            if not np.isfinite(encoder).all():
                raise ValueError("双腕试验需要有效编码器读数")
            self.pair.observe(pos_m * 1000, fresh, tick, encoder)
        if valid and fresh:
            if self.previous is not None:
                dt = tick - self.last_tick
                if dt <= 0:
                    raise ValueError("non-increasing camera poll time")
                self.velocity = .55*self.velocity + .45*(pos_m-self.previous)/dt
            self.previous = pos_m.copy()
            self.last_frame, self.last_tick = frame_time, tick
        state = np.r_[pos_m/.08, self.velocity/.5]
        action = np.zeros(len(JOINTS))
        reason = None
        if self.armed:
            eligible = valid and abs(det[0] - .2) < .25
            self.seen_run = self.seen_run + 1 if eligible else 0
            if self.seen_run >= 5:
                self.armed = False
        elif not valid:
            reason = "ball centroid lost"
        elif np.linalg.norm(pos_m)*100 >= self.max_ball_cm:
            reason = "ball centroid outside position limit"
        else:
            tilt = .7*pos_m + .5*self.velocity
            if self.pair is not None:
                if self.step_start is None:
                    self.step_start = tick
                self.setpoint_right_mm = self.lateral_step_mm if tick - self.step_start < 3. else 0.
                wanted = np.radians(self.pair.target_deg(
                    encoder, np.degrees(self.target[self.axes]), self.setpoint_right_mm))
            elif self.roll_reference is None:
                wanted = np.clip(self.inverse @ tilt, -self.max_angle, self.max_angle)
                wanted = np.clip(self.neutral + wanted, -self.max_angle, self.max_angle)
            else:
                if roll_deg is None or not np.isfinite(roll_deg):
                    raise ValueError("腕滚转试验需要本拍有效编码器读数")
                marked_deg, hold_deg = self.roll_reference
                unit = 360 / 4095
                error = marked_deg + np.degrees(np.clip(tilt[0], -self.max_angle, self.max_angle)) - roll_deg
                if abs(error) > 1.5*unit:
                    # Positive/negative breakaway and sliding residuals in encoder counts,
                    # from the recorded empty-tray microsteps.
                    onset, residual = (10, 6) if error > 0 else (11, 8)
                    goal = roll_deg + np.sign(error)*max(onset*unit, abs(error)+residual*unit)
                    self.roll_wanted = np.radians(goal-hold_deg)
                wanted = np.clip([self.roll_wanted], np.maximum(0., self.neutral)-self.max_angle,
                                 np.minimum(0., self.neutral)+self.max_angle)
            if len(self.command_axes) < len(self.axes):
                wanted = wanted[1:]  # The pair predictor orders its axes as roll, pitch.
            delta = np.clip(wanted - self.target[self.command_axes], -np.radians(.18), np.radians(.18))
            self.target[self.command_axes] += delta
            action[self.command_axes] = delta / ACTION_SCALE
            return BalanceStep(raw_cm/8, state, action, True, None)
        if reason:
            self.armed = True
            self.seen_run = 0
        return BalanceStep(raw_cm/8, state, action, False, reason)


# Sim reference for --tilt-test: ball displacement (du, dw) in cm, 0.4 s after release on a blade held tilted +2 deg by one joint.
# Only the signs are compared. shoulder_pan is not tested: it cannot tilt a level blade (its sign is checked with --jog).
SIM_TILT = {"wrist_flex": (0.0, 1.64), "elbow_flex": (0.0, 1.64), "wrist_roll": (-1.63, 0.0)}


def tilt_test(a, robot, read, latest, est, home, bias, stop, cap, bus):
    """Joint sign check: you hold the ball at the centre, one joint tilts 3 deg, you release, the camera measures where it rolls."""
    import shutil, subprocess
    tts = shutil.which("spd-say") or shutil.which("say")  # Linux / macOS text-to-speech
    say = lambda txt: subprocess.Popen([tts, txt], stderr=subprocess.DEVNULL) if tts else print(f">> {txt.upper()}", flush=True)
    send = lambda deg_off: robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, home + bias + deg_off)})
    rows = []
    trials = [(j, d) for j in SIM_TILT for d in (3, -3)]
    try:
        for k, (jn, deg) in enumerate(trials):
            ji = JOINTS.index(jn); off = np.zeros(5)
            print(f"\ntrial {k + 1}/{len(trials)}: {jn} {deg:+d} deg. Hold the ball at the centre ...", flush=True)
            say(f"Trial {k + 1}. Hold the ball at the centre."); time.sleep(4)
            for s_ in np.linspace(0, 1, 10):
                off[ji] = s_ * deg; send(off); time.sleep(1 / 30)
            time.sleep(0.5)
            say("Release"); print("  RELEASE", flush=True)
            est.reset(); track = []; t0 = time.perf_counter()
            while time.perf_counter() - t0 < 2.0:
                img = cv2.cvtColor(cv2.resize(latest["f"][1], (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                det = detect(img); det[2] /= a.r_corr
                on_blade = det[3] > 0 and abs(det[0] - 0.2) < 0.25  # a ball on the edge-on blade is always near image x = +0.2
                b = est.update(det if on_blade else np.zeros(4, np.float32))
                if on_blade: track.append((time.perf_counter() - t0, b[0] * 8, b[1] * 8))
                time.sleep(1 / 30)
            for s_ in np.linspace(1, 0, 10):
                off[ji] = s_ * deg; send(off); time.sleep(1 / 30)
            say("Catch the ball")
            T = np.array(track) if track else np.zeros((0, 3))
            if len(T) < 6:
                print(f"  not enough ball frames on the blade ({len(T)}): this trial is skipped"); rows.append((jn, deg, np.nan, np.nan)); continue
            # motion = last 3 on-blade frames minus the first 3 after 0.4 s (skips the reaction delay)
            st = T[T[:, 0] > 0.4] if np.sum(T[:, 0] > 0.4) >= 4 else T
            du, dw = st[-3:, 1].mean() - st[:3, 1].mean(), st[-3:, 2].mean() - st[:3, 2].mean()
            print(f"  ball moved du {du:+.1f} dw {dw:+.1f} cm over {st[-1, 0] - st[0, 0]:.1f} s ({len(T)} frames)")
            rows.append((jn, deg, du, dw))
    finally:
        stop[0] = True; time.sleep(0.1); cap.release(); bus.disconnect(False)
    print("\nTILT TEST: real vs sim (the sign of the main axis must match)")
    for jn, deg, du, dw in rows:
        su, sw = np.array(SIM_TILT[jn]) * np.sign(deg)
        ax = 0 if abs(su) > abs(sw) else 1
        r_v, s_v = (du, dw)[ax], (su, sw)[ax]
        verdict = "skipped" if np.isnan(r_v) else ("MATCH" if np.sign(r_v) == np.sign(s_v) and abs(r_v) > 0.5 else ("too small" if abs(r_v) <= 0.5 else "FLIPPED"))
        print(f"  {jn:13s} {deg:+d} deg: real du {du:+5.1f} dw {dw:+5.1f} | sim moves {'u' if ax == 0 else 'w'} {'+' if s_v > 0 else '-'} | {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", default=str(ROOT / "weights/estimator.pt"))
    ap.add_argument("--controller", default=str(ROOT / "weights/controller.pt"))
    ap.add_argument("--centroid-ppo", action="store_true", help="feed the five-axis PPO the measured camera homography relative to this session's marked centre")
    ap.add_argument("--sphere-camera", type=Path, help="session-specific full-resolution ball calibration for centroid PPO")
    ap.add_argument("--mark-push", action="store_true", help="prompt for a gentle push after handover and timestamp Enter in the rollout log")
    ap.add_argument("--servo-play", type=Path, help="five loaded encoder/register envelopes for tracking five-axis PPO targets")
    ap.add_argument("--servo-register-limit", type=float, help="opt in to measured loaded tracking with at most five degrees of register travel")
    ap.add_argument("--tilt-feedback", action="store_true",
                    help="use bounded centroid feedback on wrist roll and elbow on my_follower")
    wrist_mode = ap.add_mutually_exclusive_group()
    wrist_mode.add_argument("--roll-breakaway", action="store_true",
                    help="with --tilt-feedback, test only the lateral axis using the wrist encoder")
    wrist_mode.add_argument("--wrist-pair", action="store_true",
                            help="with --tilt-feedback, control both wrist axes using measured play")
    wrist_mode.add_argument("--pitch-only", action="store_true",
                            help="with --tilt-feedback, use the wrist-pair predictor to command wrist pitch alone")
    ap.add_argument("--lateral-step-mm", type=float, default=0.,
                    help="with --wrist-pair, track a lateral offset for 3 s and then return to center")
    origin = ap.add_mutually_exclusive_group()
    origin.add_argument("--from-current", action="store_true", help="use the currently held, manually leveled tray as this run's home; preserve live hold goals")
    origin.add_argument("--home", default=str(ROOT / "hardware/home.json"), help="your level-paddle home pose (made by hardware.pose_guide)")
    ap.add_argument("--cam", default="/dev/video4"); ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--id", default="my_follower_arm", help="LeRobot calibration id of your arm")
    ap.add_argument("--seconds", type=float, default=0, help="total run time; 0 = until Ctrl+C")
    ap.add_argument("--r-corr", type=float, default=1.1, help="divide the real blob radius by this (the real ball looks ~10%% bigger than in sim)")
    ap.add_argument("--max-dev", type=float, default=25, help="stop if any joint target goes this many degrees from home")
    ap.add_argument("--max-ball", type=float, default=BALL_STOP_RADIUS_MM / 10, help="stop if the ball estimate is this many cm from the centre")
    ap.add_argument("--lost", type=int, default=10, help="hold still after this many frames without the ball")
    ap.add_argument("--kp", type=int, default=32, help="servo P gain (LeRobot default 16: my arm sagged 4-7 deg and ignored small commands)")
    ap.add_argument("--grip-load", type=int, default=70, help="fixed tray clamp target in 0.1%% units (0 = leave gripper untouched)")
    ap.add_argument("--grip-only", action="store_true", help="only clamp the paddle and go home (if a home pose is saved), then exit; torque stays on")
    ap.add_argument("--jog", default=None, help="e.g. wrist_flex:5,elbow_flex:5: move each joint by that many degrees for 3 s and back (visual sign check)")
    ap.add_argument("--tilt-test", action="store_true", help="joint sign check against the sim (see tilt_test)")
    ap.add_argument("--dry", action="store_true", help="no motor writes at all (torque untouched)")
    ap.add_argument("--vision-calibration", type=Path, help="affine calibration JSON for --dry or --from-current, e.g. a five-point validation.json (automatic for --id my_follower)")
    ap.add_argument("--compare-centroid", action="store_true", help="dry only: compare the affine estimate with image-centroid mapping, including the calibrated w offset when available")
    zero_choice = ap.add_mutually_exclusive_group()
    zero_choice.add_argument("--physical-zero", type=Path, metavar="MARKED_LOG.npz",
                             help="use the marked physical origin as control input with --from-current")
    zero_choice.add_argument("--compare-physical-zero", type=Path, metavar="MARKED_LOG.npz",
                    help="dry only: compare with a second controller referenced to the first physical-zero marker")
    ap.add_argument("--observe-after", type=float, default=0, metavar="SECONDS",
                    help="hold the last goal and track the ball after the time limit or first HOLD")
    ap.add_argument("--record", type=float, default=0, help="save the wrist camera (640x480) for this many seconds from the moment the arm is at home, "
                    "to logs/real_<time>.mp4; 0 = off")
    a = ap.parse_args()
    if a.mark_push and not (a.from_current and not a.dry and a.observe_after > 0 and sys.stdin.isatty()):
        ap.error("--mark-push requires a live timed --from-current rollout in an interactive terminal")
    if a.servo_play and not (a.centroid_ppo and a.observe_after > 0):
        ap.error("--servo-play requires a timed centroid PPO rollout")
    if a.servo_register_limit is not None and not (a.servo_play and a.id == "my_follower"
            and 0 < a.max_dev <= 3. and a.max_dev <= a.servo_register_limit <= 5.):
        ap.error("loaded tracking requires --servo-play, my_follower, --max-dev <= 3 and a register limit <= 5")

    predict_pitch = a.wrist_pair or a.pitch_only
    wrist_feedback = a.roll_breakaway or predict_pitch
    if a.lateral_step_mm and (not a.wrist_pair or not a.observe_after or not np.isfinite(a.lateral_step_mm)
                              or abs(a.lateral_step_mm) > 8 or a.seconds <= 3):
        ap.error("--lateral-step-mm requires --wrist-pair, --observe-after, at most 8 mm and more than 3 seconds")
    if wrist_feedback and not a.tilt_feedback:
        ap.error("encoder-based wrist control requires --tilt-feedback")
    if not np.isfinite(a.observe_after) or a.observe_after < 0:
        ap.error("--observe-after must be finite and nonnegative")
    if a.observe_after and not (a.from_current and np.isfinite(a.seconds) and a.seconds > 0):
        ap.error("--observe-after requires --from-current and a finite positive --seconds")
    if a.from_current and (a.jog or a.tilt_test or a.grip_only):
        ap.error("--from-current is for dynamic balance or its --dry preview")
    if a.dry and (a.jog or a.tilt_test):
        ap.error("--jog and --tilt-test move the arm and cannot be combined with --dry")
    if a.vision_calibration and not (a.dry or a.from_current):
        ap.error("--vision-calibration requires --dry or --from-current")
    calibration = a.vision_calibration or (LOCAL_VISION if (a.dry or a.from_current) and a.id == "my_follower" else None)
    if a.centroid_ppo and not (a.from_current and a.physical_zero and calibration and not a.tilt_feedback):
        ap.error("--centroid-ppo requires --from-current, --physical-zero and a vision calibration")
    if a.compare_centroid and not (a.dry and calibration):
        ap.error("--compare-centroid requires --dry and a vision calibration with a centroid homography")
    if a.compare_physical_zero and not (a.dry and calibration):
        ap.error("--compare-physical-zero requires --dry and a vision calibration")
    if a.physical_zero and not (a.from_current and calibration):
        ap.error("--physical-zero requires --from-current and a vision calibration")
    if a.tilt_feedback and not (a.id == "my_follower" and a.from_current and a.physical_zero
                                and a.observe_after > 0 and a.max_dev > 0 and a.max_ball > 0):
        ap.error("--tilt-feedback requires my_follower, --from-current, --physical-zero, "
                 "a timed observation tail and positive travel and ball limits")
    matrix = None
    homography = None
    centroid_w_offset = None
    if calibration:
        try:
            data = json.loads(calibration.read_text())
            matrix = np.array(data["matrix"], dtype=float)
            if data["transform"] != "[u_cm, w_cm, 1] @ matrix" or matrix.shape != (3, 2) or not np.isfinite(matrix).all():
                raise ValueError("expected a finite 3 x 2 affine matrix in centimetres")
            if a.compare_centroid or a.tilt_feedback or a.centroid_ppo:
                homography = np.asarray(data["centroid_homography"], dtype=float)
                if homography.shape != (3, 3) or not np.isfinite(homography).all() or np.linalg.matrix_rank(homography) < 3:
                    raise ValueError("expected a finite full-rank 3 x 3 centroid_homography")
                if "centroid_w_offset_cm" in data:
                    centroid_w_offset = float(data["centroid_w_offset_cm"])
                    if not np.isfinite(centroid_w_offset):
                        raise ValueError("expected a finite centroid_w_offset_cm")
        except (KeyError, OSError, ValueError, TypeError) as exc:
            ap.error(f"invalid vision calibration {calibration}: {exc}")
        print(f"腕部视觉校正：{calibration}", flush=True)
    zero_source = a.physical_zero or a.compare_physical_zero
    if zero_source:
        try:
            if (a.tilt_feedback or a.centroid_ppo) and centroid_w_offset is None:
                raise ValueError("需要本机球心映射的纵向零点")
            if a.tilt_feedback:
                with np.load(zero_source, allow_pickle=False) as marked:
                    if marked["joint_names"].tolist() != list(JOINTS):
                        raise ValueError("中心记录的关节顺序与本机不同")
                    marked_hold_deg = marked["hold_goal_deg"]
                    if marked_hold_deg.shape != (5,) or not np.isfinite(marked_hold_deg).all():
                        raise ValueError("中心记录缺少有效持位目标")
                    if wrist_feedback:
                        marked_home_deg = marked["home_deg"]
                        if marked_home_deg.shape != (5,) or not np.isfinite(marked_home_deg).all():
                            raise ValueError("中心记录缺少有效实测角")
            physical_zero, zero_marker = load_physical_zero(
                zero_source, matrix, homography=homography if a.tilt_feedback or a.centroid_ppo else None,
                tip_offset=centroid_w_offset)
        except (ValueError, OSError, KeyError, EOFError) as exc:
            ap.error(f"invalid physical zero log {zero_source}: {exc}")
        print("实物零点 (u,w) cm", np.round(physical_zero, 3), flush=True)
    if not 0 <= a.grip_load <= 100:
        ap.error("--grip-load must be between 0 and 100")

    sphere_profile = None
    if a.sphere_camera:
        if not a.centroid_ppo:
            ap.error("--sphere-camera requires --centroid-ppo")
        try:
            profile = json.loads(a.sphere_camera.read_text())
            if Path(profile["zero_log"]).resolve() != Path(a.physical_zero).resolve():
                raise ValueError("球轮廓参考必须与本轮配平标记匹配")
            origin = np.asarray(profile["origin"], float)
            metric = np.asarray(profile["mm_per_feature"], float)
            centroid_delta_matrix = np.asarray(profile.get("centroid_delta_matrix", np.eye(2)), float)
            if (origin.shape != (3,) or metric.shape != (3,2)
                    or centroid_delta_matrix.shape != (2,2) or not np.isfinite(centroid_delta_matrix).all()
                    or not np.isfinite(origin).all() or not np.isfinite(metric).all()):
                raise ValueError("invalid sphere calibration")
            sphere_profile = origin, metric
            sphere_position = SpherePosition()
        except (OSError, KeyError, ValueError) as exc:
            ap.error(f"invalid sphere camera profile: {exc}")
    have_home = not a.from_current and Path(a.home).exists()
    if not (have_home or a.grip_only or a.from_current):
        raise SystemExit(f"no home pose at {a.home}: clamp the paddle with `--grip-only`, then run `uv run python -m hardware.pose_guide` (format: hardware/home_example.json)")
    home = np.array([json.load(open(a.home))[f"{j}.pos"] for j in JOINTS] if have_home else TARGET)  # no saved home yet: the sim home
    if not a.tilt_feedback:
        controller = load_controller(a.controller)
        if a.centroid_ppo and not controller.train_args.get("fan_recovery"):
            ap.error("--centroid-ppo requires a five-axis fan recovery checkpoint")
        if controller.train_args.get("tracking_obs") and a.servo_register_limit is None:
            ap.error("this loaded tracking checkpoint requires --servo-register-limit")
        est = None
        if not a.centroid_ppo:
            estimator_model = load_est(a.est)
            est = EstRunner(estimator_model)
    cap = None if a.grip_only and not a.dry else open_camera(a.cam)  # clamping the paddle needs no camera
    latest, stop = {}, [False]

    def grab():
        while not stop[0]:
            ok, f = cap.read()
            if ok: latest["f"] = (time.perf_counter(), f)

    if cap is not None:
        threading.Thread(target=grab, daemon=True).start()
    t_cam = time.perf_counter()
    while cap is not None and "f" not in latest:  # before anything moves
        if time.perf_counter() - t_cam > 5:
            stop[0] = True; time.sleep(0.1); cap.release()
            raise SystemExit(f"no image from camera {a.cam} after 5 s (wrong --cam?). Nothing was moved.")
        time.sleep(0.01)
    robot = SOFollower(SOFollowerRobotConfig(port=a.port, id=a.id, use_degrees=True, disable_torque_on_disconnect=False, max_relative_target=10.0, position_p_coefficient=a.kp))
    bus = robot.bus
    bus.connect()
    def read():
        if a.dry or a.tilt_feedback:
            d = bus.sync_read("Present_Position", JOINTS, num_retry=2)
        else:
            d = bus.sync_read("Present_Position")
        return np.array([d[j] for j in JOINTS])

    def to_home():  # straight line in joint space, 4 s
        q = read()
        print(f"moving to home in 2 s (off by {np.round(q - home, 1)} deg) ...", flush=True); time.sleep(2)
        for s in np.linspace(0, 1, 120):
            robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, q + s * (home - q))}); time.sleep(1 / 30)
        time.sleep(1.0)

    if a.from_current:
        try:
            home, bias, limits = held_reference(bus)
            if a.tilt_feedback:
                neutral = np.radians(marked_hold_deg - (home + bias))
                roll = JOINTS.index("wrist_roll")
                pitch = JOINTS.index("wrist_flex")
                roll_reference = (marked_home_deg[roll], (home+bias)[roll]) if wrist_feedback else None
                pitch_reference = (marked_home_deg[pitch], (home+bias)[pitch]) if predict_pitch else None
                primary = TiltFeedbackLoop(homography, centroid_w_offset, physical_zero, a, neutral,
                                           roll_reference, pitch_reference, pitch_only=a.pitch_only, lateral_step_mm=a.lateral_step_mm)
        except BaseException:
            stop[0] = True
            time.sleep(0.1)
            cap.release()
            bus.disconnect(False)
            raise
        q0 = home.copy()
        print("本轮零位（实测 °）", np.round(home, 3), "持位目标（°）", np.round(home + bias, 3), flush=True)
    else:
        q0 = read()
        far = np.any(np.abs(q0 - home) > 3)
        if a.dry and far:
            print(f"(dry) arm is off home by {np.round(q0 - home, 1)} deg; a live run would first move it home")
        if not a.dry:
            try:
                if a.grip_load:
                    load = squeeze(bus, a.grip_load)
                    print(f"mounted tray held at {load/10:.1f}% indicated load")
                configure_arm(robot)
            except BaseException:
                bus.disconnect(False)
                if cap is not None:
                    stop[0] = True
                    cap.release()
                raise
            q0 = read()
            far = np.any(np.abs(q0 - home) > 3)
            if far and have_home:
                to_home()
            if a.grip_only:
                bus.disconnect(False)
                print("Grip-only sequence complete.")
                return
        bias = np.zeros(5)  # extra command that holds the arm at home against gravity sag
        if not a.dry:
            goal = home.copy() if far else q0.copy()
            for _ in range(60):  # 2 s: adjust the command until the joints sit at home
                q = read()
                goal = home + np.clip(goal - home + 0.25 * (home - q), -12, 12)
                robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, goal)}); time.sleep(1 / 30)
            bias = goal - home
            q0 = read()
            print(f"at home: joints off by {np.round(q0 - home, 1)} deg, holding with sag compensation {np.round(bias, 1)} deg")

    if a.jog:
        try:
            for item in a.jog.split(","):
                jn, deg = item.split(":"); ji = JOINTS.index(jn); deg = float(deg); off = np.zeros(5)
                print(f"JOG {jn} {deg:+.0f} deg: watch the paddle TIP (up or down?)", flush=True); time.sleep(1.5)
                for s_ in np.linspace(0, 1, 30):
                    off[ji] = s_ * deg; robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, home + bias + off)}); time.sleep(1 / 30)
                time.sleep(3)
                for s_ in np.linspace(1, 0, 30):
                    off[ji] = s_ * deg; robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, home + bias + off)}); time.sleep(1 / 30)
                time.sleep(1.5)
        finally:
            stop[0] = True; cap.release(); bus.disconnect(False)
        return
    if a.tilt_test:
        return tilt_test(a, robot, read, latest, est, home, bias, stop, cap, bus)

    initial_target = np.radians(q0 - home)
    servo = None
    if a.servo_play:
        register_step = np.degrees(controller.train_args["action_scale"])
        if a.servo_register_limit is not None:
            register_step = min(.18, register_step)
        servo = LoadedPositionServo.load(a.servo_play, JOINTS, home + bias, a.max_dev, register_step,
                                         home=home, register_limit=a.servo_register_limit)
    if zero_source and not a.tilt_feedback:
        shifted = np.eye(3, 2) if a.centroid_ppo else matrix.copy()
        shifted[2] -= physical_zero
    if not a.tilt_feedback:
        primary = BalanceLoop(controller, est, shifted if a.physical_zero else matrix, initial_target, a,
                              centroid=(homography, centroid_w_offset) if a.centroid_ppo else None)
    comparison = None
    if a.compare_physical_zero:
        comparison = BalanceLoop(controller, EstRunner(estimator_model), shifted, initial_target, a)
    q_prev, t_prev, qd = q0, time.perf_counter(), np.zeros(5)
    why = "time"
    episodes = []  # (seconds balanced, why it stopped)
    state_keys = ("t", "q", "tgt", "det", "est", "act", "mode")
    log = {k: [] for k in state_keys}
    if sphere_profile is not None:
        log["sphere_source"] = []
    if servo:
        log["register_goal_deg"] = []
        if a.servo_register_limit is not None:
            log["register_readback_deg"] = []
    if a.lateral_step_mm:
        log["setpoint_right_mm"] = []
    if matrix is not None:
        log["raw_uw_cm"] = []
        log["corrected_uw_cm"] = []
    if comparison:
        for field in ("physical_zero_uw_cm", "physical_zero_act", "physical_zero_tgt", "physical_zero_mode",
                      "physical_zero_stop_reason", "original_stop_reason"):
            log[field] = []
    if a.physical_zero:
        log["physical_zero_uw_cm"] = []
    if a.observe_after:
        for field in ("post_t", "post_det", "post_q", "post_frame_s", "frame_s"):
            log[field] = []
    control_end = None
    last_command_s = np.nan
    markers = []
    mark_with_enter = (a.compare_centroid or comparison is not None or a.mark_push) and sys.stdin.isatty()
    detector = TrackedOrange() if a.centroid_ppo else detect
    push_prompted = False
    dwell = CenterDwell()
    if a.observe_after:
        log["command_sent"] = []
    last_dwell_report = 0.
    if a.compare_centroid:
        log["centroid_uw_cm"] = []
        if centroid_w_offset is not None:
            log["centered_centroid_uw_cm"] = []
    out = ROOT / "logs"; out.mkdir(exist_ok=True)
    rec = None
    if a.record > 0:
        h, w = latest["f"][1].shape[:2]
        rec_path = out / f"real_{time.strftime('%H%M%S')}.mp4"
        rec = cv2.VideoWriter(str(rec_path), cv2.VideoWriter_fourcc(*"mp4v"), HZ, (w, h))
        print(f"recording the first {a.record:.0f} s to {rec_path}")
    if a.dry:
        print("腕部视觉 · 每秒刷新一次 · 单位 cm · Ctrl+C 保存并退出")
        print("u 向右为正，w 向扇尖为正。")
        if mark_with_enter:
            print("每次到标点、移开手并停稳后按 Enter 记下时刻。")
    else:
        print("ARMED: put the ball on the blade centre (it starts as soon as it sees the ball 5 frames in a row). Runs until Ctrl+C.")
    t_start = t0 = last_print = last_health = time.perf_counter()
    try:
        if a.record > 0 and not rec.isOpened():
            raise RuntimeError(f"cannot open camera recording {rec_path}")
        while True:
            tick = time.perf_counter()
            if control_end is None and a.seconds > 0 and tick - t_start >= a.seconds:
                control_end = t_start + a.seconds
            if control_end is not None and tick - control_end >= a.observe_after:
                break
            if a.from_current and not a.dry and tick - last_health >= 1:
                check_arm(bus, limits)
                if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
                    raise RuntimeError("检测到舵机卸力，停止控制。")
                last_health = tick
            q = read()
            if servo and a.servo_register_limit is not None and control_end is None:
                if not np.isfinite(q).all() or np.any(np.abs(q-home) > a.max_dev):
                    raise RuntimeError("五轴实测角超出本轮接管行程，停止发令")
                current_goals = bus.sync_read("Goal_Position", JOINTS, num_retry=2)
                register = np.array([current_goals[j] for j in JOINTS])
                expected = home + bias if a.dry else servo.goal
                if not np.isfinite(register).all() or np.any(np.abs(register - expected) > .19):
                    raise RuntimeError("五轴持位寄存器回读与上一拍不符，停止发令")
            frame_time, frame = latest["f"]
            if a.observe_after and time.perf_counter() - frame_time > 0.25:
                raise RuntimeError("腕相机超过 250 ms 没有新帧")
            img = cv2.cvtColor(cv2.resize(frame, (128, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            det = detector(img)
            camera_position_cm = None
            if sphere_profile is not None:
                circle = sphere_pixels(frame, det)
                origin, metric = sphere_profile
                circle_mm = (project_features(circle) - origin) @ metric
                centroid_mm = (10. * centroid_position(det, homography)) @ centroid_delta_matrix
                position_mm = sphere_position.update(circle_mm, centroid_mm, det, frame_time)
                camera_position_cm = physical_zero + position_mm / 10.
                if control_end is None:
                    log["sphere_source"].append(sphere_position.source)
                if not np.isfinite(camera_position_cm).all():
                    det[3] = 0.
            det[2] /= a.r_corr
            if rec is not None:
                if tick - t_start < a.record:
                    rec.write(frame)
                else:
                    rec.release(); rec = None
            if control_end is not None:
                log["post_t"].append(tick - t_start)
                log["post_frame_s"].append(frame_time - t_start)
                log["post_det"].append(det)
                log["post_q"].append(q)
                time.sleep(max(0, 1 / HZ - (time.perf_counter() - tick)))
                continue
            dt = tick - t_prev
            qd = 0.7 * qd + 0.3 * np.radians(q - q_prev) / max(dt, 1e-3); q_prev, t_prev = q, tick
            joint_state, joint_velocity = np.radians(q - home) / 0.2, qd * 0.1
            was_armed = primary.armed
            if a.tilt_feedback:
                step = primary.step(det, frame_time, tick, q[roll], q[pitch])
            else:
                register_change = (register-(home+bias) if a.servo_register_limit is not None else None)
                step = primary.step(det, joint_state, joint_velocity, camera_position_cm=camera_position_cm,
                                    register_change_deg=register_change)
            raw, b, act = step.raw, step.state, step.action
            armed, tgt = primary.armed, primary.target
            if matrix is not None:
                raw_cm = raw * 8 if det[3] else np.full(2, np.nan)
                control_cm = b[:2] * 8 if det[3] else np.full(2, np.nan)
                corrected_cm = control_cm + physical_zero if a.physical_zero else control_cm
            if was_armed and not armed:
                t0 = time.perf_counter()
                if not a.dry:
                    print(f"\nCONTROL ON  (ball at u {b[0]*8:+.1f} w {b[1]*8:+.1f} cm)", flush=True)
            if a.mark_push and not push_prompted and not armed and tick - t0 >= 4:
                print(f"\n现在请沿扇面轻拨一次，然后移开手。球先越过 {RETURN_RADIUS_MM:g} mm，重新进圈后计回中时长。", flush=True)
                push_prompted = True
            goals = home + bias + np.degrees(tgt)
            if servo:
                if step.send:
                    goals = servo.command(home + np.degrees(tgt), q)
                log["register_goal_deg"].append(servo.goal.copy())
                if a.servo_register_limit is not None:
                    log["register_readback_deg"].append(register)
            sent = False
            if step.send and not a.dry and (not a.observe_after or time.perf_counter() - t_start < a.seconds):
                axes = primary.command_axes if a.tilt_feedback else range(len(JOINTS))
                robot.send_action({f"{JOINTS[i]}.pos": float(goals[i]) for i in axes})
                last_command_s = time.perf_counter() - t_start
                sent = True
            if step.stop_reason:
                episodes.append((time.perf_counter() - t0, step.stop_reason))
                if a.observe_after:
                    control_end = time.perf_counter()
                    why = step.stop_reason
                    print(f"进入只读观察，触发 HOLD：{why}", flush=True)
                elif not a.dry:
                    print(f"\nHOLD after {episodes[-1][0]:.1f} s: {step.stop_reason}. Arm holds still. Put the ball back on the centre to restart (Ctrl+C to quit).", flush=True)
            if a.mark_push and push_prompted:
                old_exit = dwell.first_exit
                radius_mm = np.linalg.norm(b[:2])*80. if sent and det[3] else np.nan
                dwell.update(frame_time-t_start, radius_mm)
                if old_exit is None and dwell.first_exit is not None:
                    print(f"球已离开 {RETURN_RADIUS_MM:g} mm 中心区，现在由五轴 PPO 自行回中。", flush=True)
                if dwell.first_exit is not None and tick - last_dwell_report >= 5:
                    print(f"本轮只轻推一次，请继续让球自由运动。中心 {RETURN_RADIUS_MM:g} mm 内本段 {dwell.seconds:.1f} 秒，最长 {dwell.longest_seconds:.1f} 秒（需 >10 秒）。留球时长由录像复核。", flush=True)
                    last_dwell_report = tick
            if comparison:
                preview = comparison.step(det, joint_state, joint_velocity)
                zero_cm = preview.state[:2] * 8 if det[3] else np.full(2, np.nan)
                log["physical_zero_uw_cm"].append(zero_cm)
                log["physical_zero_act"].append(preview.action)
                log["physical_zero_tgt"].append(np.degrees(comparison.target))
                log["physical_zero_mode"].append(comparison.armed)
                log["physical_zero_stop_reason"].append(preview.stop_reason or "")
                log["original_stop_reason"].append(step.stop_reason or "")
            if a.observe_after:
                log["frame_s"].append(frame_time - t_start)
                log["command_sent"].append(sent)
            if a.lateral_step_mm:
                log["setpoint_right_mm"].append(primary.setpoint_right_mm)
            for k, v in zip(state_keys, (tick - t_start, q, np.degrees(tgt), det, b, act, armed)): log[k].append(v)
            if matrix is not None:
                log["raw_uw_cm"].append(raw_cm)
                log["corrected_uw_cm"].append(corrected_cm)
            if a.physical_zero:
                log["physical_zero_uw_cm"].append(control_cm)
            if a.compare_centroid:
                centroid_cm = centroid_position(det, homography)
                log["centroid_uw_cm"].append(centroid_cm)
                if centroid_w_offset is not None:
                    centroid_cm = centroid_cm + [0.0, centroid_w_offset]
                    log["centered_centroid_uw_cm"].append(centroid_cm)
            if mark_with_enter and select.select([sys.stdin], [], [], 0)[0]:
                command = sys.stdin.readline()
                if command == "\n" and (not a.mark_push or (push_prompted and not markers)):
                    markers.append(tick - t_start)
                    if a.mark_push:
                        print(f"已标记轻推 {markers[-1]:.2f} s", flush=True)
                elif not command:
                    mark_with_enter = False
            if a.dry and tick - last_print >= 1:
                last_print = tick
                line = "等待球进入画面"
                if det[3]:
                    if a.compare_centroid:
                        label = "球心定零" if centroid_w_offset is not None else "球心映射"
                        line = (f"现有校正 ({corrected_cm[0]:+6.2f},{corrected_cm[1]:+6.2f})"
                                f"   {label} ({centroid_cm[0]:+6.2f},{centroid_cm[1]:+6.2f})")
                    elif matrix is not None:
                        line = (f"校正  u {corrected_cm[0]:+6.2f}  w {corrected_cm[1]:+6.2f}"
                                f"     原始  u {raw_cm[0]:+6.2f}  w {raw_cm[1]:+6.2f}")
                    else:
                        line = f"球位置  u {b[0]*8:+6.2f}  w {b[1]*8:+6.2f}"
                if a.physical_zero and det[3]:
                    line += f"   控制输入（实物定零） ({control_cm[0]:+6.2f},{control_cm[1]:+6.2f})"
                if comparison:
                    if det[3]:
                        line += f"   实物定零 ({zero_cm[0]:+6.2f},{zero_cm[1]:+6.2f})"
                    pitch = JOINTS.index("wrist_flex")
                    line += (f"   腕俯仰目标偏移 原 {np.degrees(tgt[pitch]):+.2f}°"
                             f" / 定零 {np.degrees(comparison.target[pitch]):+.2f}°")
                if mark_with_enter:
                    line += f"   已标记 {len(markers)}"
                if sys.stdout.isatty():
                    print("\r\033[2K" + line, end="", flush=True)
                else:
                    print(line, flush=True)
            elif not a.dry and tick - last_print > (2.0 if armed else 0.5):
                last_print = tick
                position = f"u {b[0]*8:+5.1f} w {b[1]*8:+5.1f} cm"
                print(f"{'ARMED ' if armed else ''}{tick - t0:6.1f}s | ball {'seen' if det[3] else 'LOST'} {position} "
                      f"| target off home {np.round(np.degrees(tgt), 1)} | act {np.round(act, 2)}", flush=True)
            time.sleep(max(0, 1 / HZ - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        why = "Ctrl+C"
    except Exception as e:  # e.g. a motor dropped off the bus: still keep the log and the summary
        why = f"error: {type(e).__name__}: {e}"
    finally:
        stop[0] = True; time.sleep(0.1); cap.release()
        if rec is not None:  # stopped early: keep what was recorded
            rec.release(); print(f"recording saved: {rec_path}")
        try:
            bus.disconnect(False)  # torque stays on: the arm holds the last target
        except Exception as e:
            print(f"could not close the motor bus: {e}")
    if not primary.armed:
        episodes.append(((control_end or time.perf_counter()) - t0, why))
    print(f"\nSTOPPED: {why}." + ("" if a.dry else " Torque is still ON (arm holds; release: uv run python -m hardware.torque_off)."))
    if not a.dry:
        for i, (dur, w) in enumerate(episodes):
            print(f"  attempt {i + 1}: balanced {dur:6.1f} s, ended by: {w}")
    f = out / f"real_{time.strftime('%H%M%S')}{'_dry' if a.dry else ''}.npz"
    metadata = {"vision_matrix": matrix, "vision_calibration": str(calibration)} if matrix is not None else {}
    metadata.update(start_mode="from_current" if a.from_current else "preset",
                    home_deg=home, hold_goal_deg=home + bias, joint_names=JOINTS)
    metadata["stop_radius_mm"] = (min(BALL_STOP_RADIUS_MM, 10 * a.max_ball) if a.tilt_feedback else 10 * a.max_ball)
    if a.observe_after:
        metadata.update(control_end_s=(control_end - t_start if control_end is not None else np.nan),
                        last_command_s=last_command_s)
    if a.physical_zero:
        metadata["control_input"] = "centroid_tilt_feedback" if a.tilt_feedback else "physical_zero"
    if a.centroid_ppo:
        metadata.update(control_input="centroid_five_axis_ppo", centroid_homography=homography,
                        centroid_w_offset_cm=centroid_w_offset, start_host_s=t_start, controller=str(a.controller),
                        controller_sha256=hashlib.sha256(Path(a.controller).read_bytes()).hexdigest())
    if sphere_profile is not None:
        metadata.update(sphere_camera=str(a.sphere_camera), sphere_origin=origin, sphere_mm_per_feature=metric,
                        sphere_centroid_delta_matrix=centroid_delta_matrix)
    if servo:
        metadata.update(servo_play=str(a.servo_play), servo_lower_deg=servo.lower, servo_upper_deg=servo.upper,
                        register_step_deg=servo.step, register_limit_deg=(servo.register_limit or servo.max_dev),
                        encoder_limit_deg=(a.max_dev if servo.register_limit is not None else np.nan))
    if a.tilt_feedback:
        metadata.update(centroid_homography=homography, centroid_w_offset_cm=centroid_w_offset,
                        marked_hold_deg=marked_hold_deg)
    if wrist_feedback:
        metadata.update(control_input="centroid_wrist_pair" if a.wrist_pair else "centroid_roll_breakaway", marked_home_deg=marked_home_deg,
                        start_host_s=t_start)
        if a.lateral_step_mm:
            metadata.update(lateral_step_mm=a.lateral_step_mm, lateral_step_duration_s=3.)
        if a.pitch_only:
            metadata["control_input"] = "centroid_pitch_only"
    if comparison or a.compare_centroid or a.mark_push:
        metadata["marker_times_s"] = np.array(markers, dtype=float)
    if a.mark_push:
        metadata["marker_kind"] = "operator_after_push"
        metadata["return_radius_mm"] = RETURN_RADIUS_MM
        metadata["first_measured_excursion_s"] = dwell.first_exit if dwell.first_exit is not None else np.nan
    if comparison:
        for label, field in (("原控制", "original_stop_reason"), ("实物定零", "physical_zero_stop_reason")):
            first_hold = next(((t, reason) for t, reason in zip(log["t"], log[field]) if reason), None)
            if first_hold:
                print(f"{label} 首次 HOLD 于 {first_hold[0]:.2f} s，{first_hold[1]}")
            else:
                print(f"{label} 本次预演没有触发 HOLD")
    if zero_source:
        metadata.update(physical_zero_cm=physical_zero, physical_zero_reference=str(zero_source),
                        physical_zero_marker_s=zero_marker)
    if a.compare_centroid:
        metadata.update(centroid_homography=homography)
        if centroid_w_offset is not None:
            metadata["centroid_w_offset_cm"] = centroid_w_offset
    if a.dry:
        metadata.update(episode_seconds=np.array([d for d, _ in episodes]),
                        episode_reason=np.array([reason for _, reason in episodes], dtype=str))
    np.savez(f, **{k: np.array(v) for k, v in log.items()}, why=why, **metadata)
    print(f"log: {f}")
    if (a.dry or a.from_current) and why.startswith("error:"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
