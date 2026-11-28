"""Park the local follower and verify its pose before automatic torque release."""
import argparse
import json
import math
import time
from pathlib import Path

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

from hardware.init_tray import LOCAL_POSE_SPEED_DEG_S, check_arm, ramp
from hardware.pose_guide import JOINTS


def park(bus, target):
    power = bus.sync_read("Torque_Enable", JOINTS, num_retry=2)
    if not any(power.values()):
        return
    if not all(power.values()):
        raise RuntimeError("五轴部分卸力，无法执行回位。")
    if not bus.is_calibrated or any(bus.sync_read("Operating_Mode", JOINTS, num_retry=2).values()):
        raise RuntimeError("回位需要本机校准和位置模式。")
    if set(target) != set(JOINTS):
        raise ValueError("卸力位必须包含五个臂关节。")
    for joint, angle in target.items():
        cal = bus.calibration[joint]
        resolution = bus.model_resolution_table[bus.motors[joint].model]
        travel = (cal.range_max - cal.range_min) * 180 / (resolution - 1)
        if not math.isfinite(angle) or abs(angle) > travel:
            raise ValueError(f"{joint} 卸力位超出校准行程。")
    limits = bus.sync_read("Max_Temperature_Limit", num_retry=2)
    check_arm(bus, limits)
    print(f"五轴正在回到卸力位，峰值速度上限为 {LOCAL_POSE_SPEED_DEG_S:g}°/s。", flush=True)
    try:
        ramp(bus, target, LOCAL_POSE_SPEED_DEG_S, temperature_limits=limits)
        # Allow settling, then require three consecutive readbacks within tolerance.
        stable = 0
        for _ in range(15):
            time.sleep(0.2)
            check_arm(bus, limits)
            if not all(bus.sync_read("Torque_Enable", JOINTS, num_retry=2).values()):
                raise RuntimeError("回位过程中有舵机失去力矩。")
            q = bus.sync_read("Present_Position", JOINTS, num_retry=2)
            stable = stable + 1 if all(abs(q[j] - target[j]) <= 2 for j in JOINTS) else 0
            if stable == 3:
                print("卸力位已确认，五轴实测角（度）", {j: round(q[j], 2) for j in JOINTS}, flush=True)
                return
        raise RuntimeError(f"五轴未稳定在卸力位 ±2° 内，实测 {q}。")
    except (Exception, KeyboardInterrupt):
        # Cancel any outstanding ramp target without opening the gripper or dropping the arm.
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position", JOINTS, num_retry=2))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("motors", nargs="*", help="motors to unload (default: all)")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--id", help="LeRobot calibration id")
    ap.add_argument("--immediate", action="store_true", help="release directly once supported, including on a thermal stop")
    args = ap.parse_args()
    motors = args.motors or None
    full_arm = motors is None or set(JOINTS).issubset(motors)
    robot_id = args.id or "my_follower_arm"
    target = None
    if full_arm and not args.immediate:
        saved = json.loads(Path(__file__).with_name("my_follower_park.json").read_text())
        local = Path(args.port).resolve() == Path(saved["port_by_id"]).resolve()
        if local:
            robot_id = args.id or saved["robot_id"]
        if local != (robot_id == saved["robot_id"]):
            ap.error("本机卸力位与指定串口或校准 ID 不匹配。")
        if local:
            target = saved["position_deg"]
    bus = SOFollower(SOFollowerRobotConfig(port=args.port, id=robot_id, use_degrees=True,
                                           disable_torque_on_disconnect=False)).bus
    bus.connect()
    try:
        if motors and not set(motors).issubset(bus.motors):
            ap.error("未知舵机名称。")
        if target is not None:
            park(bus, target)
        if not args.immediate:
            print("2 秒后自动卸力。" if target is not None else "请托稳，2 秒后卸力。", flush=True)
            time.sleep(2)
        bus.disable_torque(motors)
        if any(bus.sync_read("Torque_Enable", motors, num_retry=2).values()):
            raise RuntimeError("读回仍有舵机上力，请检查力矩状态。")
        print("已确认卸力。")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
