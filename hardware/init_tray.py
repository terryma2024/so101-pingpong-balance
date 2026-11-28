"""Clamp the fixed tray and hold its preset pose. On my_follower, --retighten also trims the loaded pose by readback."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

from hardware.grip import squeeze
from hardware.pose_guide import JOINTS, TARGET


# On this follower the published roll opens the jaws sideways. Rotate a quarter turn
# to grip the thickness of the horizontal fan handle. All other joint targets stay nominal.
FAN_INSERTION_ROLL = TARGET[JOINTS.index("wrist_roll")] - 90.0

# Encoder reference from manual tray leveling on my_follower.
BALANCED_POSE = {
    "shoulder_pan": 0.04395604395604396,
    "shoulder_lift": -36.967032967032964,
    "elbow_flex": 15.780219780219781,
    "wrist_flex": 25.494505494505493,
    "wrist_roll": 4.615384615384615,
}
PITCH = "wrist_flex"
PITCH_TOLERANCE = 0.15
LOCAL_POSE_SPEED_DEG_S = 15.0


def pose_tolerance(joint):
    return PITCH_TOLERANCE if joint == PITCH else 0.35


def check_arm(bus, temperature_limits):
    temps = bus.sync_read("Present_Temperature", num_retry=2)
    status = bus.sync_read("Status", num_retry=2)
    for joint, temp in temps.items():
        if status[joint] or temp >= temperature_limits[joint] - 2:
            raise RuntimeError(f"{joint} 状态 {status[joint]}，温度 {temp}°C，保护温度 {temperature_limits[joint]}°C。")


def ramp(bus, target, rate, *, temperature_limits):
    """Interpolate from measured position, including start/stop easing, at a bounded peak speed."""
    joints = list(target)
    start = bus.sync_read("Present_Position", joints, num_retry=2)
    ticks = max(1, math.ceil(max(abs(target[j]-start[j]) for j in joints) * 1.5 / (rate*0.05)))
    for i in range(1, ticks+1):
        if i % 20 == 1:
            check_arm(bus, temperature_limits)
        t = i / ticks
        blend = t*t*(3-2*t)
        goal = {j: start[j] + blend*(target[j]-start[j]) for j in joints}
        actual = bus.sync_read("Present_Position", joints, num_retry=2)
        if any(abs(goal[j]-actual[j]) > 8 for j in joints):
            raise RuntimeError(f"关节跟踪偏差过大。目标 {goal}，实际 {actual}")
        bus.sync_write("Goal_Position", goal)
        time.sleep(0.05)


def trim_pose(bus, reference, limits, *, coarse_goals=None):
    """Correct loaded axes one at a time and verify that all five settle together."""
    axes = ("elbow_flex", "wrist_roll", PITCH)
    starts = bus.sync_read("Goal_Position", JOINTS, num_retry=2)
    steps = dict.fromkeys(axes, 0)
    stable = 0
    last_joint = None
    last_error = 0.0
    for _ in range(80):
        check_arm(bus, limits)
        if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
            raise RuntimeError("微调停止，有舵机已卸力。")
        q = bus.sync_read("Present_Position", JOINTS, num_retry=2)
        goals = bus.sync_read("Goal_Position", JOINTS, num_retry=2)
        errors = {j: reference[j] - q[j] for j in JOINTS}
        for j in JOINTS:
            tracking_limit = 8 if j == "elbow_flex" else 5.5
            if not math.isfinite(errors[j]) or not math.isfinite(goals[j]) or abs(goals[j] - q[j]) > tracking_limit:
                raise RuntimeError(f"{j} 跟踪异常，指令 {goals[j]:.3f}°，实测 {q[j]:.3f}°。")
            if abs(errors[j]) > (5 if j in axes else 0.35):
                raise RuntimeError(f"{j} 实测 {q[j]:.3f}°，参考 {reference[j]:.3f}°，超出微调范围。")
        if last_joint and abs(errors[last_joint]) > abs(last_error) + 0.65:
            raise RuntimeError(f"{last_joint} 微调后偏差增大，实测 {q[last_joint]:.3f}°。")

        joint = next((j for j in axes if abs(errors[j]) > pose_tolerance(j)), None)
        if joint is None:
            last_joint = None
            stable += 1
            if stable == 11:
                print("持位复核通过，五轴实测角（度）", {j: round(q[j], 3) for j in JOINTS}, flush=True)
                return
            time.sleep(0.5)
            continue
        stable = 0
        if steps[joint] >= 15:
            raise RuntimeError(f"{joint} 未稳定，实测 {q[joint]:.3f}°，参考 {reference[joint]:.3f}°。")
        correction = 0.75 * errors[joint]
        # After reversal the previous load-bearing goal may still be on the other
        # side of the encoder. Take up that gap only while the readback is stuck.
        gap = q[joint] - goals[joint]
        if joint == last_joint and errors[joint] == last_error and gap * correction > 0:
            correction += gap
        goal = goals[joint] + max(-0.45, min(0.45, correction))
        cal = bus.calibration[joint]
        resolution = bus.model_resolution_table[bus.motors[joint].model]
        travel = (cal.range_max - cal.range_min) * 180 / (resolution - 1)
        tracking_limit = 8 if joint == "elbow_flex" else 5.5
        outside_trim = abs(goal - starts[joint]) > 5.5 or (
            coarse_goals is not None and abs(goal - coarse_goals[joint]) > 5.5)
        if outside_trim or abs(goal) > travel or abs(goal - q[joint]) > tracking_limit:
            raise RuntimeError(f"{joint} 达到微调行程限制，拟发 {goal:.3f}°，实测 {q[joint]:.3f}°。")
        bus.write("Goal_Position", joint, goal, num_retry=2)
        last_joint, last_error = joint, errors[joint]
        steps[joint] += 1
        print(f"{joint} 微调 {steps[joint]}/15，实测 {q[joint]:.3f}°，参考 {reference[joint]:.3f}°。", flush=True)
        time.sleep(1.0)
    raise RuntimeError("五轴未能连续稳定持位 5 秒。")


def manual_trim(bus):
    import curses
    from hardware.trim_tray import adjust

    curses.wrapper(adjust, bus)
    for register, label in (("Present_Position", "实测角"), ("Goal_Position", "持位目标")):
        values = bus.sync_read(register, JOINTS, num_retry=2)
        print(f"手调结束，五轴{label}（度）", {j: round(values[j], 3) for j in JOINTS}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="my_follower")
    parser.add_argument("--wrist-roll", type=float,
                        metavar="DEGREES", help="override the wrist roll in the selected preset")
    parser.add_argument("--grip-load", type=int, default=70, help="indicated load in 0.1%% units (70 = 7%%)")
    parser.add_argument("--retighten", action="store_true", help="restore grip preload at the preset; on my_follower also trim the elbow and wrists by encoder feedback")
    parser.add_argument("--manual", action="store_true", help="trim the held wrists with arrow keys; combine with --retighten to initialize first")
    args = parser.parse_args()
    if args.manual and not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("方向键微调需要交互终端。")
    if args.manual and not args.retighten and args.wrist_roll is not None:
        parser.error("原位手调使用当前持位角；指定预设滚转角需同时使用 --retighten。")
    if not 0 < args.grip_load <= 100:
        parser.error("夹紧目标须在 (0,100] 范围。")
    if args.wrist_roll is not None and not math.isfinite(args.wrist_roll):
        parser.error("腕部滚转角须为有限的角度值。")
    if args.id == "my_follower":
        saved = json.loads(Path(__file__).with_name("my_follower_tray_goals.json").read_text())
        target = {joint: saved[joint] for joint in JOINTS}
    else:
        target = dict(zip(JOINTS, TARGET, strict=True))
        target["wrist_roll"] = FAN_INSERTION_ROLL
    if args.wrist_roll is not None:
        target["wrist_roll"] = args.wrist_roll
    if not all(math.isfinite(angle) for angle in target.values()):
        parser.error("预设角度须为有限值。")
    reference = None
    if args.id == "my_follower" and args.retighten:
        reference = BALANCED_POSE.copy()
        if args.wrist_roll is not None:
            reference["wrist_roll"] = args.wrist_roll
    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True,
                                              disable_torque_on_disconnect=False))
    bus = robot.bus
    bus.connect()
    cancel_ramp_on_error = False
    try:
        if not bus.is_calibrated or any(bus.sync_read("Operating_Mode", num_retry=2).values()):
            raise RuntimeError("请核对本机从臂校准及位置模式。")
        limits = bus.sync_read("Max_Temperature_Limit", num_retry=2)
        check_arm(bus, limits)
        if args.manual and not args.retighten:
            manual_trim(bus)
            return
        load = squeeze(bus, args.grip_load)
        gap = bus.read("Present_Position", "gripper", num_retry=2)
        print(f"夹爪已持位，开度 {gap:.1f}%，负载 {load/10:.1f}%。", flush=True)
        print("五轴参考角度（度）", target, flush=True)
        for j, deg in target.items():
            c = bus.calibration[j]
            resolution = bus.model_resolution_table[bus.motors[j].model]
            if abs(deg) > (c.range_max-c.range_min)*180/(resolution-1):
                raise RuntimeError(f"{j} 目标超出本机校准范围。")
        present = bus.sync_read("Present_Position", JOINTS, num_retry=2)
        # A small residual on a trimmable axis can be corrected from its existing preload.
        nearby = reference is not None and all(
            abs(present[j] - reference[j]) <= (1.0 if j in ("elbow_flex", "wrist_roll", PITCH) else pose_tolerance(j))
            for j in JOINTS)
        if nearby and all(bus.sync_read("Torque_Enable", JOINTS, num_retry=2).values()):
            print("五轴已在参考姿态附近，沿用持位目标继续复核。", flush=True)
        else:
            bus.sync_write("Goal_Position", present)
            bus.enable_torque(JOINTS, num_retry=2)
            cancel_ramp_on_error = True
            speed = LOCAL_POSE_SPEED_DEG_S if args.id == "my_follower" else 10.0
            ramp(bus, target, speed, temperature_limits=limits)
            time.sleep(0.5)
        q = bus.sync_read("Present_Position", JOINTS, num_retry=2)
        print("五轴实测角度（度）", {j: round(q[j], 3) for j in JOINTS}, flush=True)
        for j in JOINTS:
            measured_target = reference[j] if reference is not None else target[j]
            if not math.isfinite(q[j]) or abs(q[j] - target[j]) > 8 or abs(q[j] - measured_target) > 5:
                raise RuntimeError(f"{j} 粗回位超差，指令 {target[j]:.3f}°，实测 {q[j]:.3f}°，"
                                   f"姿态参考 {measured_target:.3f}°。")
        if args.retighten:
            load = squeeze(bus, args.grip_load)
            print(f"到位后夹爪负载 {load/10:.1f}%。", flush=True)
            if reference is not None and not args.manual:
                # The ramp is complete. Preserve each axis's preload if fine trim stops.
                cancel_ramp_on_error = False
                trim_pose(bus, reference, limits, coarse_goals=target)
        check_arm(bus, limits)
        if not all(bus.sync_read("Torque_Enable", num_retry=2).values()):
            raise RuntimeError("有舵机未保持上力状态。")
        if args.manual:
            cancel_ramp_on_error = False
            print("已完成初步回位，进入方向键手调。", flush=True)
            manual_trim(bus)
        else:
            print("已到达预设姿态，五轴与夹爪保持上力。", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        if cancel_ramp_on_error:
            # Cancel any outstanding target without dropping the arm or opening the jaws.
            bus.sync_write("Goal_Position", bus.sync_read("Present_Position", JOINTS, num_retry=2))
        raise SystemExit(f"初始化停止。{exc} 请支撑托盘和机械臂再卸力。") from exc
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
